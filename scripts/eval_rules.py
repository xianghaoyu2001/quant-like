# -*- coding: utf-8 -*-
"""退出/风控规则的**反事实**评估器（T5 方法论升级）。

## 为什么需要它

T1/T2/T4 的风控结论都基于 `recommendation` 表里 **214 笔推荐**——那是经过
11 层过滤器（已持仓 / 24h 冷却 / 趋势 / 利空 / LLM / 行业配额 / 持仓上限 …）
选择后才产生的样本：

- **样本小**：214 笔买、41 个日期，同一标的常常跨日重复推荐；
- **选择偏差**：被推荐者天然是"模型高分 ∩ 未持仓 ∩ 没被任何过滤器拦下"的交集，
  形态与"每周期买模型 top-K"这一**策略本体**不同；
- **无法评估被拦掉的部分**：止损参数好坏与"哪些票在持仓里"强相关，而推荐样本
  里恰好没有那些被拦掉的票。

本脚本改用 `prediction` 表的**逐日全截面生产预测**（每日 ~3700 主轨 / ~555 科创
标的，42 个决策日）构造"每决策日买 top-K"的反事实组合，在同一批标的上比较
不同退出规则 —— 候选集不再被推荐环节筛选，规则之间是**同日同标的配对**。

## 三条口径纪律（与 aiq/ml/eval_holdout.py 的第 7 节一致）

1. **逐日截面**：`top_k_by_day` 只在单日字典内排序，绝不跨日混池。
2. **重叠窗口不当独立样本**：相邻决策日的 h=20 持有期高度重叠 → **绝对水平**的
   朴素 t 被高估，不作为 p 值；只有**同日配对差**的 t 用于判定。故本脚本不报
   复利净值曲线（会把重叠窗口错当连续收益复合），只报逐期均值 + 配对 t。
3. **买不到的不计入**：入场日一字涨停（open ≥ limit_up）或停牌 → 该标的剔除。

## 用法

    $env:AIQ_CONFIG='E:\\aiq-portable\\config\\config.yaml'
    $env:AIQ_ENV='E:\\aiq-portable\\.env'

    # 主轨：4 个持有期 × 11 个规则变体，两条路径（生产预测 / 214 笔推荐）对照
    python scripts/eval_rules.py --track main --path both

    # 只看一个持有期、指定 K
    python scripts/eval_rules.py --track star --horizons 20 --k 4

    # 按**生产退出语义**评估（收盘判止损/浮盈才启用动态移动止盈/high 峰值）——
    # 回答"实盘参数该不该改"必须加这个开关；默认是理想盘中止损口径。
    python scripts/eval_rules.py --track main --horizons 20 --prod-semantics

    # 落盘 JSON（含逐日收益序列，便于二次分析）
    python scripts/eval_rules.py --track main --json research/eval_rules_main.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 默认规则网格（单因子法：每个变体只动一个旋钮，与同持有期的 baseline 比）
DEFAULT_HORIZONS = (5, 10, 20, 30)
STOP_LOSSES = (0.05, 0.08, 0.12)
TAKE_PROFITS = (0.10, 0.15, 0.25)
TRAILINGS = (0.08, 0.10, 0.15, 0.20)
MA_STOPS = ((20, True), (20, False), (10, True))  # (周期, 是否要求均线走平/向上)

# 生产 `portfolio.rules.exit_reasons` 的退出语义：收盘判止损、仅浮盈时启用
# 动态收紧的移动止盈、峰值用 high。单因子网格默认用理想口径（盘中止损/固定
# 移动止盈）研究"规则有没有信息"；要回答"实盘参数该不该改"必须加这个开关。
PROD_SEMANTICS = {
    "stop_on_close": True,
    "trailing_mode": "dynamic",
    "trailing_profit_only": True,
    "peak_from_high": True,
}


# ---------------------------------------------------------------------------
# 数据加载（全部只读，样本量小：42 日 × ~4000 标的 + 日线）
# ---------------------------------------------------------------------------

def track_of(symbol: str) -> str:
    return "star" if str(symbol)[:3] in ("688", "689") else "main"


def load_predictions(store, track: str, max_days: int | None = None
                     ) -> tuple[dict, dict, dict]:
    """生产预测的逐日截面 → ({day: {symbol: score}}, {day: model_version}, meta)。

    轨归属**按 symbol 板块前缀**判定（不依赖 prediction.profile）：
    该列对 2026-10-22 的 3881 行是 NULL，且旧模型同一 version 会同时写两轨。
    同 (date, symbol) 多模型时，保留"当日该轨行数最多"的那个模型的分数
    ——保证单日截面来自同一个模型（分数可比）。
    """
    rows = store.query(
        "SELECT date, symbol, model_version, score, profile FROM prediction")
    df = pd.DataFrame([dict(r) for r in rows])
    if df.empty:
        return {}, {}, {"n_rows": 0}
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    df["track"] = [track_of(s) for s in df["symbol"]]
    df = df[df["track"] == track]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["score"])
    if df.empty:
        return {}, {}, {"n_rows": 0}
    # 每日选"该轨行数最多"的模型（并列时取 version 字典序，确定性）
    per_day_model = {}
    for d, g in df.groupby("date", sort=True):
        cnt = g.groupby("model_version").size().sort_values(ascending=False)
        top = cnt[cnt == cnt.iloc[0]].index.tolist()
        per_day_model[str(d)] = sorted(top)[0]
    keep = df[[str(d) == m for d, m in zip(df["date"], df["model_version"])]]
    # 兜底：万一 keep 丢了某天，用该天全量
    for d, m in per_day_model.items():
        if d not in set(keep["date"]):
            keep = pd.concat([keep, df[df["date"] == d]], ignore_index=True)
    days = sorted(per_day_model)
    if max_days:
        days = days[-int(max_days):]
        keep = keep[keep["date"].isin(days)]
    scores: dict[str, dict[str, float]] = {}
    for d, g in keep.groupby("date", sort=True):
        dd = g.drop_duplicates(subset=["symbol"], keep="first")
        scores[str(d)] = dict(zip(dd["symbol"], dd["score"].astype(float)))
    models = {d: per_day_model[d] for d in days}
    prof_null = int((df["profile"].isna()).sum()) if "profile" in df else 0
    meta = {"n_rows_total": int(len(df)), "n_days": len(scores),
            "profile_null_rows": prof_null,
            "models": models,
            "days": list(scores)}
    return scores, models, meta


def load_recommendations(store) -> dict:
    """214 笔推荐路径 → ({day: [symbol,...]}, meta)。

    只取 action='buy'；同 (day, symbol) 去重（同一标的跨周期重复推荐只算一次）。
    """
    rows = store.query(
        "SELECT ts, symbol, action, target_qty, ref_price FROM recommendation "
        "WHERE action='buy'")
    picks: dict[str, list[str]] = {}
    n = 0
    for r in rows:
        d = str(r["ts"])[:10]
        sym = str(r["symbol"]).zfill(6)
        n += 1
        lst = picks.setdefault(d, [])
        if sym not in lst:
            lst.append(sym)
    for d in picks:
        picks[d] = sorted(picks[d])
    n_uniq = sum(len(v) for v in picks.values())
    return picks, {"n_rows": n, "n_unique": n_uniq, "n_days": len(picks),
                   "days": sorted(picks)}


def load_bars(store, symbols: list[str], start: str, end: str) -> dict:
    """一次性取窗口日线 → {symbol: {dates, open, high, low, close, limit_up}}。"""
    if not symbols:
        return {}
    ph = ",".join("?" * len(symbols))
    rows = store.query(
        f"SELECT symbol, trade_date, open, high, low, close, limit_up "
        f"FROM daily_bar WHERE symbol IN ({ph}) AND trade_date>=? AND trade_date<=? "
        f"ORDER BY symbol, trade_date", (*symbols, start, end))
    if not rows:
        return {}
    df = pd.DataFrame([dict(r) for r in rows])
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    out = {}
    for s, g in df.groupby("symbol", sort=False):
        g = g.sort_values("trade_date")
        out[s] = {"dates": g["trade_date"].astype(str).to_numpy(),
                  "open": g["open"].to_numpy(dtype="float64"),
                  "high": g["high"].to_numpy(dtype="float64"),
                  "low": g["low"].to_numpy(dtype="float64"),
                  "close": g["close"].to_numpy(dtype="float64"),
                  "limit_up": g["limit_up"].to_numpy(dtype="float64")}
    return out


def _ma_asof(closes: np.ndarray, period: int) -> np.ndarray:
    """滚动均线（与 path 对齐；不足 period 的行给 NaN）。"""
    s = pd.Series(closes, dtype="float64")
    return s.rolling(period, min_periods=period).mean().to_numpy()


def _sigma_h_asof(closes: np.ndarray, pos: int, horizon: int = 20,
                  window: int = 60) -> float | None:
    """决策日（entry 前一日）为止的 σ_h = σ_daily·√h（与生产 holdings_sigma_h 同口径）。

    **只用 entry 之前的 bar**（as-of 纪律）：pos 是入场日索引，取 [:pos]。
    不足 21 根 → None（调用方回退固定百分比止损）。
    """
    hist = np.asarray(closes[:pos], dtype="float64")
    hist = hist[-int(window) - 1:]
    if len(hist) < 21:
        return None
    rets = np.diff(hist) / hist[:-1]
    rets = rets[np.isfinite(rets) & (np.abs(rets) < 1.0)]
    if len(rets) < 20:
        return None
    sd = float(np.std(rets, ddof=1))
    return sd * float(horizon) ** 0.5 if np.isfinite(sd) and sd > 0 else None


def build_paths(picks_by_day: dict, bars: dict, trade_idx: dict,
                all_dates: list[str], hold: int, ma_period: int = 20) -> dict:
    """构造 {(day, symbol): path}（索引 0 = 入场日 = 决策日的下一个交易日）。

    剔除买不到的：入场日无 bar / 停牌（缺行）/ 一字涨停（open ≥ limit_up）。
    """
    paths = {}
    n_skip = {"no_entry": 0, "limit_up": 0, "short": 0, "no_bar": 0}
    for day, syms in picks_by_day.items():
        i = trade_idx.get(day)
        if i is None or i + 1 >= len(all_dates):
            n_skip["no_bar"] += len(syms)
            continue
        entry_date = all_dates[i + 1]
        for sym in syms:
            b = bars.get(sym)
            if not b:
                n_skip["no_bar"] += 1
                continue
            # 等价于能查到 entry_date 的位置（dict 化会更快，但这里样本小）
            pos = np.searchsorted(b["dates"], entry_date)
            if pos >= len(b["dates"]) or b["dates"][pos] != entry_date:
                n_skip["no_entry"] += 1
                continue
            if pos + hold >= len(b["dates"]):
                n_skip["short"] += 1
                continue
            lu = b["limit_up"][pos]
            o = b["open"][pos]
            if np.isfinite(lu) and np.isfinite(o) and o >= lu * 0.999:
                n_skip["limit_up"] += 1
                continue
            sl = slice(pos, pos + hold + 1)
            closes_hist = b["close"][: pos + hold + 1]
            # 同时给出 MA10/MA20：规则网格里不同变体共用一条 path，若只算一个
            # 周期，"MA10 止损"会静默复用 MA20（实测两行结果完全相同）。
            _mas = {p: _ma_asof(closes_hist, p)[sl].tolist() for p in (10, 20)}
            paths[(day, sym)] = {
                "open": b["open"][sl].tolist(),
                "high": b["high"][sl].tolist(),
                "low": b["low"][sl].tolist(),
                "close": b["close"][sl].tolist(),
                "ma": _mas.get(int(ma_period), _mas[20]),
                "ma10": _mas[10],
                "ma20": _mas[20],
                "sigma_h": _sigma_h_asof(b["close"], pos, horizon=hold),
            }
    return paths, n_skip


# ---------------------------------------------------------------------------
# 规则网格
# ---------------------------------------------------------------------------

def build_rule_grid(hold: int, prod: bool = False) -> list[tuple[str, dict]]:
    """单因子网格：baseline（无止损、持到期）+ 每次只动一个旋钮。

    prod=True 时把**生产退出语义**注入每个变体（收盘判止损 / 动态+浮盈才启用
    的移动止盈 / high 峰值）——否则网格测的是理想盘中止损，不能直接指导配置。
    """
    rules = [("baseline(无风控)", {"hold": hold})]
    for sl in STOP_LOSSES:
        rules.append((f"止损 {sl:.0%}", {"hold": hold, "stop_loss": sl}))
    for tp in TAKE_PROFITS:
        rules.append((f"止盈 {tp:.0%}", {"hold": hold, "take_profit": tp}))
    for tr in TRAILINGS:
        rules.append((f"移动止盈 {tr:.0%}", {"hold": hold, "trailing": tr}))
    for period, slope in MA_STOPS:
        rules.append((f"MA{period} 止损{'（要求均线走平/上）' if slope else '（无方向条件）'}",
                      {"hold": hold, "ma_stop": period, "ma_slope_ok": slope}))
    if prod:
        for _name, _rule in rules:
            _rule.update(PROD_SEMANTICS)
    return rules


def evaluate_grid(picks: dict, paths: dict, hold: int, cost_rate: float,
                  min_names: int = 1, prod: bool = False) -> list[dict]:
    from aiq.ml.eval_holdout import compare_variants, rule_panel_report
    grid = build_rule_grid(hold, prod=prod)
    reports = {}
    for name, rule in grid:
        reports[name] = rule_panel_report(picks, paths, rule,
                                          cost_rate=cost_rate, min_names=min_names)
    base_name = grid[0][0]
    out = []
    for name, _rule in grid:
        rep = reports[name]
        row = {"name": name, "report": rep}
        if name != base_name:
            row["vs_base"] = compare_variants(reports[base_name], rep,
                                              name_base=base_name, name_var=name)
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------

def _pct(v, nd=2):
    return "—" if v is None else f"{v * 100:+.{nd}f}%"


def _num(v, nd=2):
    return "—" if v is None else f"{v:.{nd}f}"


def print_path_table(title: str, rows: list[dict], meta: str) -> None:
    print("\n" + "=" * 108)
    print(title)
    print(meta)
    print("=" * 108)
    print(f"{'规则变体':<26}{'逐期均值':>10}{'踩中率':>8}{'Δ vs baseline':>15}"
          f"{'HAC t':>8}{'朴素t':>8}{'判定':>14}{'平均退出日':>9}  退出原因")
    print("-" * 108)
    for r in rows:
        rep = r["report"]
        if "vs_base" in r:
            cmp = r["vs_base"]
            delta = _pct(cmp["delta"])
            t = _num((cmp.get("nw") or {}).get("t_nw"))
            t0 = _num((cmp.get("nw") or {}).get("t_naive"))
            verdict = cmp["verdict"]
        else:
            delta, t, t0, verdict = "—", "—", "—", "(基准)"
        mix = " ".join(f"{k}:{v}" for k, v in list(rep["reason_mix"].items())[:3])
        print(f"{r['name']:<26}{_pct(rep['mean_net']):>10}"
              f"{(rep['hit_rate'] or 0) * 100:>7.0f}%{delta:>15}{t:>8}{t0:>8}"
              f"{verdict:>14}{_num(rep['avg_exit_idx'], 1):>9}  {mix}")
    print(f"（样本：{rows[0]['report']['n_days']} 个决策日 / "
          f"{rows[0]['report']['n_trades']} 笔，买不到剔除 "
          f"{rows[0]['report']['n_skipped']} 笔）")
    print("  判定用 HAC(Newey-West, L=持有期) t——重叠窗口下朴素 t 会高估显著性；"
          "两列差距越大说明重叠越严重。")


def print_cross_validation(prod_rows: list[dict], rec_rows: list[dict]) -> dict:
    """两条路径的"结论"对照（不比绝对收益——候选集不同，只比**变体方向**）。"""
    print("\n" + "=" * 108)
    print("交叉验证：同一规则在两条路径上的**方向**是否一致")
    print("  （绝对收益不可比：两条路径候选集不同；可比的是「相对 baseline 的方向」）")
    print("=" * 108)
    p = {r["name"]: r for r in prod_rows}
    q = {r["name"]: r for r in rec_rows}
    agree = disagree = only_one = 0
    out = {}
    print(f"{'规则变体':<26}{'生产预测路径':>26}{'历史推荐路径':>26}{'一致性':>10}")
    print("-" * 108)
    for name in p:
        vp = (p[name].get("vs_base") or {}).get("verdict", "(基准)")
        vq = (q.get(name, {}).get("vs_base") or {}).get("verdict", "(基准)")
        out[name] = {"prod": vp, "rec": vq}
        if vp == "(基准)":
            tag = "基准"
        elif name not in q or vq == "(基准)":
            tag, only_one = "仅一条有", only_one + 1
        else:
            sp = "BETTER" if "BETTER" in vp else ("WORSE" if "WORSE" in vp else "SAME")
            sq = "BETTER" if "BETTER" in vq else ("WORSE" if "WORSE" in vq else "SAME")
            if sp == sq:
                tag, agree = "一致", agree + 1
            else:
                tag, disagree = "冲突", disagree + 1
        tp = _num(((p[name].get("vs_base") or {}).get("nw") or {}).get("t_nw"))
        tq = _num(((q.get(name, {}).get("vs_base") or {}).get("nw") or {}).get("t_nw"))
        print(f"{name:<26}{vp + ' (t=' + tp + ')':>26}"
              f"{vq + ' (t=' + tq + ')':>26}{tag:>10}")
    print("-" * 108)
    print(f"方向一致 {agree} 条 / 冲突 {disagree} 条 / 仅一条路径可判 {only_one} 条")
    return {"agree": agree, "disagree": disagree, "only_one": only_one, "detail": out}


def print_selection_bias(prod_reports: dict, rec_reports: dict) -> None:
    """量化"推荐选择偏差"：同样持有期、同样 K 的 baseline 毛收益对比。"""
    print("\n" + "=" * 108)
    print("推荐环节的选择偏差（同持有期 baseline，无风控）")
    print("=" * 108)
    print(f"{'持有期':<8}{'生产预测 top-K':>18}{'历史推荐':>16}{'差(推荐-预测)':>16}"
          f"{'预测天数':>10}{'推荐天数':>10}{'预测笔数':>10}{'推荐笔数':>10}")
    print("-" * 108)
    for h in sorted(prod_reports):
        a = prod_reports[h].get("mean_net")
        b = rec_reports.get(h, {}).get("mean_net")
        d = (b - a) if (a is not None and b is not None) else None
        print(f"{h:<8}{_pct(a):>18}{_pct(b):>16}{_pct(d):>16}"
              f"{prod_reports[h].get('n_days', 0):>10}"
              f"{rec_reports.get(h, {}).get('n_days', 0):>10}"
              f"{prod_reports[h].get('n_trades', 0):>10}"
              f"{rec_reports.get(h, {}).get('n_trades', 0):>10}")
    print("注：差值 >0 表示「推荐筛选后更强」，<0 表示推荐环节反而拿到更弱的标的。")


def main() -> int:
    ap = argparse.ArgumentParser(description="退出/风控规则反事实评估（生产预测 vs 历史推荐）")
    ap.add_argument("--track", default="main", choices=["main", "star"])
    ap.add_argument("--path", default="both", choices=["prod", "rec", "both"])
    ap.add_argument("--horizons", default=",".join(str(h) for h in DEFAULT_HORIZONS))
    ap.add_argument("--k", type=int, default=None,
                    help="每日买入选股数（默认取该轨 top_k_recommend）")
    ap.add_argument("--k-grid", default=None,
                    help="仓位集中度对比：逗号分隔的每日持仓数（如 3,5,10）；"
                         "缺省不跑。K 就是仓位方案（单只权重≈1/K）")
    ap.add_argument("--min-names", type=int, default=1)
    ap.add_argument("--prod-semantics", action="store_true",
                    help="按生产 exit_reasons 语义模拟：收盘判止损、移动止盈仅浮盈"
                         "启用且动态收紧、峰值用 high。回答「实盘参数该不该改」必须加")
    ap.add_argument("--max-days", type=int, default=None, help="只用最近 N 个决策日")
    ap.add_argument("--json", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.eval_holdout import (rule_panel_report, top_k_by_day)
    from aiq.profiles import profile_spec

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    bt = cfg["backtest"]
    cost_rate = (2 * float(bt["commission_rate"]) + float(bt["stamp_tax_rate"])
                 + 2 * float(bt["slippage"]))
    spec = profile_spec(cfg, args.track)
    k = int(args.k or (spec.get("signals") or {}).get(
        "top_k_recommend", cfg["signals"].get("top_k_recommend", 5)))
    horizons = [int(x) for x in str(args.horizons).split(",") if str(x).strip()]

    t0 = time.time()
    print("=" * 108)
    print("退出/风控规则反事实评估（scripts/eval_rules.py）")
    print("=" * 108)
    print(f"轨 {args.track}（{spec.get('label')}）  K={k}  成本 {cost_rate:.5f}（往返）  "
          f"持有期 {horizons}  最小当日标的数 {args.min_names}"
          + ("  退出语义=**生产**（收盘止损/动态浮盈移动止盈/high 峰值）"
             if args.prod_semantics else "  退出语义=理想反事实（盘中止损/固定移动止盈）"))

    pred_scores, pred_models, pred_meta = load_predictions(
        store, args.track, max_days=args.max_days)
    rec_picks, rec_meta = load_recommendations(store)
    if not pred_scores:
        print("prediction 表无该轨数据"); return 1
    print(f"\n生产预测：{pred_meta['n_days']} 个决策日，{pred_meta['n_rows_total']} 行"
          f"（profile 为 NULL 的行 {pred_meta['profile_null_rows']}，"
          f"轨归属按 symbol 前缀判定）")
    print(f"214 笔推荐：{rec_meta['n_rows']} 条 buy / 去重 {rec_meta['n_unique']} 笔 / "
          f"{rec_meta['n_days']} 个日期")
    common_days = sorted(set(pred_meta["days"]) & set(rec_meta["days"]))
    print(f"两路径共有日期 {len(common_days)} 个：{common_days[0] if common_days else '-'} ~ "
          f"{common_days[-1] if common_days else '-'}")

    all_dates = [r["trade_date"] for r in store.query(
        "SELECT DISTINCT trade_date FROM daily_bar ORDER BY trade_date")]
    trade_idx = {d: i for i, d in enumerate(all_dates)}
    last = all_dates[-1]
    # 需要的最远前向日线：最后一个决策日 + max(h) + 均线回看
    need_start = (pd.Timestamp(min(pred_meta["days"])) - pd.Timedelta(days=90)
                  ).strftime("%Y-%m-%d")

    picks_prod = top_k_by_day(pred_scores, k)
    # K 网格会买比默认 K 更多的标的：日线必须按**最大 K** 的并集预取，
    # 否则 K>k 的档位会把缺日线的标的静默剔除，把"集中度对比"污染成
    # "少买几只"（实测 K=10 只成交 232/330 笔）。
    ks = [int(x) for x in str(args.k_grid).split(",")
          if str(x).strip()] if args.k_grid else []
    k_load = max([k] + ks)
    picks_load = top_k_by_day(pred_scores, k_load) if k_load > k else picks_prod
    symbols = sorted({s for v in picks_load.values() for s in v}
                     | {s for v in rec_picks.values() for s in v})
    bars = load_bars(store, symbols, need_start, last)
    print(f"日线：{len(bars)} 只（{need_start} ~ {last}），候选标的 {len(symbols)} 只"
          + (f"（含 K 网格最大 K={k_load} 的并集）" if k_load > k else ""))

    def _fwd_days(d: str) -> int:
        i = trade_idx.get(d)
        return (len(all_dates) - 1 - i) if i is not None else -1

    prod_reports: dict[int, dict] = {}
    rec_reports: dict[int, dict] = {}
    detail: dict = {"prod": {}, "rec": {}, "meta": {}}
    for h in horizons:
        ok_days = [d for d in pred_meta["days"] if _fwd_days(d) >= h + 1]
        if not ok_days:
            print(f"\n[持有 {h} 日] 无足够前向日线，跳过"); continue
        pk = {d: picks_prod[d] for d in ok_days}
        paths, skips = build_paths(pk, bars, trade_idx, all_dates, h)
        rows = evaluate_grid(pk, paths, h, cost_rate, args.min_names,
                             prod=args.prod_semantics)
        prod_reports[h] = rows[0]["report"]
        detail["prod"][h] = rows

        # 推荐路径：同一天集合、同样 K 上限（推荐本身 ≤5/day）
        rk = {d: rec_picks.get(d, [])[:k] for d in ok_days if rec_picks.get(d)}
        rpaths, rskips = build_paths(rk, bars, trade_idx, all_dates, h)
        rrows = evaluate_grid(rk, rpaths, h, cost_rate, args.min_names,
                              prod=args.prod_semantics)
        rec_reports[h] = rrows[0]["report"]
        detail["rec"][h] = rrows

        if not args.quiet:
            top_model = pd.Series([pred_models[d] for d in ok_days]).value_counts()
            print_path_table(
                f"持有 {h} 个交易日 · 生产预测路径（top-{k}）",
                rows,
                f"决策日 {len(ok_days)} 个（{ok_days[0]} ~ {ok_days[-1]}）  "
                f"模型构成: " + ", ".join(f"{m}×{c}" for m, c in top_model.head(3).items())
                + f"  剔除: " + ", ".join(f"{k2}={v}" for k2, v in skips.items() if v))
            print_path_table(
                f"持有 {h} 个交易日 · 历史推荐路径",
                rrows,
                f"决策日 {rrows[0]['report']['n_days']} 个  "
                f"剔除: " + ", ".join(f"{k2}={v}" for k2, v in rskips.items() if v))

    if not prod_reports:
        print("没有任何持有期可评估"); return 1

    # 交叉验证（用主持有期：20 日，其次取最长可用）
    main_h = 20 if 20 in prod_reports else max(prod_reports)
    cross = print_cross_validation(detail["prod"][main_h], detail["rec"][main_h]) \
        if main_h in rec_reports else {"agree": 0, "disagree": 0, "only_one": 0,
                                       "detail": {}}

    # 持有期对比（同一天集合，取最长可用 h 的日期集）
    print("\n" + "=" * 108)
    print("持有期对比（生产预测路径，baseline 无风控；同一天集合才可比）")
    print("=" * 108)
    hmax = max(prod_reports)
    common = [d for d in pred_meta["days"] if _fwd_days(d) >= hmax + 1]
    print(f"共同日期 {len(common)} 个（要求前向 ≥ {hmax + 1} 日）")
    print(f"{'持有期':<8}{'逐期均值':>12}{'踩中率':>8}{'HAC t vs 最短':>16}{'判定':>16}")
    print("-" * 108)
    base_h = None
    base_rep = None
    for h in sorted(horizons):
        if h not in prod_reports:
            continue
        pk = {d: picks_prod[d] for d in common}
        paths, _ = build_paths(pk, bars, trade_idx, all_dates, h)
        rep = rule_panel_report(pk, paths, {"hold": h}, cost_rate=cost_rate,
                                min_names=args.min_names)
        if base_rep is None:
            base_h, base_rep = h, rep
            t, vd = "—", f"(基准 h={base_h})"
        else:
            from aiq.ml.eval_holdout import compare_variants
            c = compare_variants(base_rep, rep)
            # 重叠窗口：用 HAC t（L=该持有期），不用会高估显著性的朴素 t
            t = _num((c.get("nw") or {}).get("t_nw"))
            vd = c["verdict"]
        print(f"{h:<8}{_pct(rep['mean_net']):>12}{(rep['hit_rate'] or 0) * 100:>7.0f}%"
              f"{t:>16}{vd:>16}")

    # ---- 仓位方案（集中度）：同一批日期上比较不同 K ----
    if args.k_grid:
        print("\n" + "=" * 108)
        print("仓位方案对比（每日持仓数 K ≈ 单只权重 1/K；baseline 无风控，"
              f"持有 {main_h} 日）")
        print("=" * 108)
        okd = [d for d in pred_meta["days"] if _fwd_days(d) >= main_h + 1]
        print(f"共同日期 {len(okd)} 个")
        print(f"{'K':<6}{'单只权重':>10}{'逐期均值':>12}{'踩中率':>8}"
              f"{'HAC t vs K=最小':>18}{'判定':>16}{'笔数':>8}")
        print("-" * 108)
        base_k_rep = None
        from aiq.ml.eval_holdout import compare_variants
        for kk in sorted(ks):
            pk = top_k_by_day({d: pred_scores[d] for d in okd}, kk)
            paths, _ = build_paths(pk, bars, trade_idx, all_dates, main_h)
            rep = rule_panel_report(pk, paths, {"hold": main_h},
                                    cost_rate=cost_rate, min_names=args.min_names)
            if base_k_rep is None:
                base_k_rep, t, vd = rep, "—", "(基准)"
            else:
                c = compare_variants(base_k_rep, rep)
                t = _num((c.get("nw") or {}).get("t_nw"))
                vd = c["verdict"]
            print(f"{kk:<6}{1.0 / kk:>9.0%}{_pct(rep['mean_net']):>12}"
                  f"{(rep['hit_rate'] or 0) * 100:>7.0f}%{t:>18}{vd:>16}"
                  f"{rep['n_trades']:>8}")
        print("注：K 越大单只权重越小、分散越高；mean_net 是**每期组合**收益，"
              "不同 K 之间可直接比（同为等权组合）。")

    print_selection_bias(prod_reports, rec_reports)

    # ---- 结论 ----
    print("\n" + "=" * 108)
    print("结论：以哪条路径为准，为什么")
    print("=" * 108)
    n_pd = detail["prod"][main_h][0]["report"]["n_days"]
    n_pd_t = detail["prod"][main_h][0]["report"]["n_trades"]
    n_rd = (detail["rec"].get(main_h) or [{}])[0].get("report", {}).get("n_days", 0)
    n_rd_t = (detail["rec"].get(main_h) or [{}])[0].get("report", {}).get("n_trades", 0)
    print(f"""1. 生产预测路径为准（本框架的主口径）。理由：
   - 候选集不受推荐环节的 11 层过滤，衡量的是"策略本体"而非"幸存者"；
   - 样本量：{n_pd} 个决策日 / {n_pd_t} 笔（K={k}） vs 推荐路径 {n_rd} 个日期 / {n_rd_t} 笔；
   - 规则比较是**同日同标的配对**，差异只来自退出时点，混杂最小。
2. 推荐路径的价值只剩两条：① 检验"生产实际下发的标的"是否与反事实一致
   （选择偏差有多大，见上表）；② 复现历史口径的数字。
3. 两条路径若冲突，一律以生产预测路径为准；推荐路径的冲突本身就是一个信号：
   说明推荐环节（持仓上限/冷却/趋势/行业配额）改变了标的池，使风控结论不可迁移。""")

    if args.json:
        def _clean(rows):
            return [{"name": r["name"],
                     "mean_net": r["report"]["mean_net"],
                     "hit_rate": r["report"]["hit_rate"],
                     "n_days": r["report"]["n_days"],
                     "n_trades": r["report"]["n_trades"],
                     "n_skipped": r["report"]["n_skipped"],
                     "reason_mix": r["report"]["reason_mix"],
                     "avg_exit_idx": r["report"]["avg_exit_idx"],
                     "daily_net": r["report"]["daily_net"],
                     "vs_base": ({"verdict": r["vs_base"]["verdict"],
                                  "delta": r["vs_base"]["delta"],
                                  "t": (r["vs_base"]["paired"] or {}).get("t"),
                                  "n": (r["vs_base"]["paired"] or {}).get("n")}
                                 if "vs_base" in r else None)}
                    for r in rows]
        out = {"track": args.track, "k": k, "cost_rate": cost_rate,
               "horizons": horizons,
               "prediction_meta": {k2: v for k2, v in pred_meta.items()
                                   if k2 != "models"},
               "recommendation_meta": rec_meta,
               "common_days": common_days,
               "prod": {str(h): _clean(detail["prod"][h]) for h in detail["prod"]},
               "rec": {str(h): _clean(detail["rec"][h]) for h in detail["rec"]},
               "cross_validation": cross}
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                              default=str), encoding="utf-8")
        print(f"\n结果已写入 {args.json}")
    print(f"\n总耗时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
