# -*- coding: utf-8 -*-
"""统一模型评估入口（S2 收敛，2026-10-27）。

本轮把重复的评估实现收敛成**一个入口 + 一套口径**：
  - 成本：cost_rate_from_cfg(cfg)（= 2*commission + stamp_tax + 2*slippage，生产口径）；
    历史脚本 eval_mh_weighted 沿用的单边常量保留为 LEGACY_SINGLE_SIDE_COST（行为锁定）。
  - HAC/配对：newey_west_t（aiq.ml.eval_holdout 单一实现）+ _paired（逐日配对，HAC t 主口径）。
    eval_single_model 历史上的 HAC 标准误实现保留为 hac_se_legacy（输出口径不变）。
  - 逐日 IC / top-K alpha / 中位基准 / 可交易性过滤 / 缺列 fail-closed 护栏：本模块单一实现。
  - 子命令：single（单模型 IC 评估）/ windows（分段窗口 A/B 稳健性）。

历史脚本 eval_single_model.py / eval_windows.py 保留为薄兼容层（def main(): from eval_model import …），
保证历史命令行与 tests/test_eval_audit_fixes.py 的 importlib 引用（cost_rate_from_cfg/_daily_alpha/_paired）
不断链。后续子命令（oos/quality/knobs/meta/mh）按同样方式逐批迁入。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aiq.ml.eval_holdout import HAC_LAG, newey_west_t  # noqa: E402

# 历史单边成本常量：eval_mh_weighted 曾用 COST=0.0016 并扣 2*COST=0.0032。
# 保留为显式常量供旧脚本/旧结果复现（新代码一律用 cost_rate_from_cfg）。
LEGACY_SINGLE_SIDE_COST = 0.0016


# ---------------------------------------------------------------------------
# 口径单一实现
# ---------------------------------------------------------------------------

def cost_rate_from_cfg(cfg: dict) -> float:
    """一次完整买卖往返成本（与 eval_ab / eval_holdout.apply_cost 同源）。

    cost_rate = 2*commission + stamp_tax + 2*slippage ≈ 0.0030（生产口径）。
    2026-10-27 审计 A3：旧脚本曾各自硬编码 0.0016 / 0.0032；现在统一从这里取。
    """
    bt = cfg.get("backtest") or {}
    return float(2 * float(bt.get("commission_rate", 0.00025))
                 + float(bt.get("stamp_tax_rate", 0.0005))
                 + 2 * float(bt.get("slippage", 0.001)))


def hac_se_legacy(x, lag: int = HAC_LAG, min_n: int = 10) -> float | None:
    """历史 eval_single_model 的 HAC 标准误实现（输出口径锁定，勿改）。

    与 aiq.ml.eval_holdout.newey_west_t 的差别：L=min(lag, n-1)（不做 //2 截断）、
    方差用 1/n。新代码用 newey_west_t；本函数只为历史数字可复现保留。
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < min_n:
        return None
    e = x - x.mean()
    s = float(e @ e) / n
    for L in range(1, min(lag, n - 1) + 1):
        w = 1.0 - L / (lag + 1.0)
        s += 2.0 * w * float(e[L:] @ e[:-L]) / n
    if s <= 0:
        return None
    return float(np.sqrt(s / n))


def hac_t(values, lag: int = HAC_LAG) -> float | None:
    """均值 / newey_west_t 标准误（统一 HAC t；不可用时 None）。"""
    r = newey_west_t(values, lag)
    return r.get("t_nw")


def paired_diff(a: dict, b: dict, *, hac: bool = True) -> dict:
    """逐日配对差（按日期对齐）：{mean, t, n, t_naive, t_hac}。

    a/b: {date: value}（可用 _series_map 把 pd.Series 转过去）。
    hac=True（默认）：t 用 newey_west_t(lag=20)（重叠持有期必须修正）；
    hac=False：保留旧脚本的朴素 t（行为锁定用）。
    """
    common = sorted(set(a) & set(b))
    diff = np.array([float(a[d]) - float(b[d]) for d in common], dtype=float)
    n = len(diff)
    out = {"n": n, "mean": float(diff.mean()) if n else float("nan"),
           "t": None, "t_naive": None, "t_hac": None}
    if n < 3:
        return out
    sd = float(diff.std(ddof=1))
    out["t_naive"] = float(diff.mean() / (sd / np.sqrt(n))) if sd > 0 else 0.0
    out["t_hac"] = hac_t(diff, HAC_LAG)
    out["t"] = (out["t_hac"] if (hac and out["t_hac"] is not None)
                else out["t_naive"])
    return out


def series_map(s: pd.Series) -> dict:
    """pd.Series(date index) → {YYYY-MM-DD: float}（配对对齐用）。"""
    return {str(d)[:10]: float(v) for d, v in s.items()}


def _daily_alpha(pred: np.ndarray, frame: pd.DataFrame, target: str, k: int,
                 cost: float) -> pd.Series:
    """逐日 top-K vs 当日全截面**中位数**的 alpha（扣一次往返成本）。

    2026-10-27 审计 A3：基准从"均值"改为"中位数"——均值被少数暴涨股主导，
    与 eval_holdout.topk_alpha / 生产口径不一致。
    """
    d = pd.DataFrame({"date": frame["date"].to_numpy(),
                      "p": np.asarray(pred, dtype=float),
                      "y": pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float)})
    out = {}
    for dt, g in d.groupby("date"):
        g = g[np.isfinite(g["p"]) & np.isfinite(g["y"])]
        if len(g) < k * 3:
            continue
        top = g.nlargest(k, "p")["y"].mean()
        out[dt] = float(top) - float(np.median(g["y"])) - float(cost)
    return pd.Series(out).sort_index()


def _paired(a: pd.Series, b: pd.Series) -> tuple[float, float, int]:
    """a − b 的配对均值/HAC t/天数（按日期对齐）。

    2026-10-27 修复（审计 A4 / task-12 D4）：旧实现用**朴素 t**（std/√n），
    20 日重叠持有期下高估 1.8~3.8 倍——把噪声判成 ACCEPT。现统一用
    eval_holdout.newey_west_t（Newey-West lag=20，与 A/B 判定同一实现）；
    HAC 不可用（样本过少/零方差）时回退朴素 t，语义保持一致。
    """
    idx = a.index.intersection(b.index)
    if len(idx) < 5:
        return float("nan"), float("nan"), len(idx)
    diff = (a.loc[idx] - b.loc[idx]).to_numpy(dtype=float)
    nw = newey_west_t(diff, 20)
    t = nw.get("t_nw")
    if t is None:
        sd = diff.std(ddof=1)
        t = float(diff.mean() / (sd / np.sqrt(len(diff)))) if sd else 0.0
    return float(diff.mean()), float(t), int(len(diff))


def _entry_side_frame(bars: pd.DataFrame) -> pd.DataFrame:
    """单只股票日线 → "决策日 → 次日(入场日)开盘/涨停价" 映射。

    ret_fwd 口径 = close_{t+1+h}/open_{t+1}-1（T 收盘出信号、T+1 开盘入场），
    所以决策日 t 的入场 bar 是 t 的下一根 bar；买不到 = 入场日一字涨停。
    """
    b = bars.sort_values("trade_date").reset_index(drop=True)
    nxt = b.shift(-1)
    out = pd.DataFrame({
        "date": b["trade_date"].astype(str).str[:10],
        "entry_open": nxt.get("open"),
        "entry_high": nxt.get("high"),
        "entry_low": nxt.get("low"),
        "entry_close": nxt.get("close"),
        "entry_limit_up": nxt.get("limit_up"),
        "prev_close": b.get("close"),
    })
    return out


def apply_tradability_filter(lab: pd.DataFrame, bars_track: dict,
                             verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """剔除"信号日次日一字涨停、实盘买不到"的样本（审计 A8 / task-12 D6）。

    口径与 broker.py 可买判定一致：入场日 open >= limit_up - 1e-3 → 不可买入。
    limit_up 缺失/全 NaN 时回退 close/prev_close 涨幅近似（主板 10%、科创/创业 20%），
    并打印 WARNING —— 该过滤此时只能挡"开盘即涨停且全天一字"的近似集合。
    返回 (过滤后 lab, stats)；stats 进评估输出，便于核对样本量。
    """
    frames = []
    for s, b in (bars_track or {}).items():
        if b is None or len(b) == 0 or "open" not in b.columns:
            continue
        fr = _entry_side_frame(b)
        fr["symbol"] = str(s)
        frames.append(fr)
    if not frames:
        return lab, {"n_rows_before": int(len(lab)), "n_blocked": 0,
                     "blocked_share": 0.0, "source": "no_bars",
                     "limit_up_missing": True}
    ent = pd.concat(frames, ignore_index=True)
    have_lu = bool(ent["entry_limit_up"].notna().any())
    if not have_lu and verbose:
        print("  ⚠ 面板日线缺 limit_up（或全 NaN）→ 买不到过滤回退 close/prev_close "
              "涨幅近似（一字涨停判定为近似口径）", flush=True)
    m = lab.merge(ent, on=["symbol", "date"], how="left")
    prev = pd.to_numeric(m["prev_close"], errors="coerce")
    eo = pd.to_numeric(m["entry_open"], errors="coerce")
    lu = pd.to_numeric(m["entry_limit_up"], errors="coerce")
    ec = pd.to_numeric(m["entry_close"], errors="coerce")
    eh = pd.to_numeric(m["entry_high"], errors="coerce")
    el = pd.to_numeric(m["entry_low"], errors="coerce")
    blocked = np.isfinite(eo) & np.isfinite(lu) & (eo >= lu - 1e-3)
    # 无涨停价时回退：一字（high==low）且 开盘/收盘 接近板限涨幅
    _sic = m["symbol"].astype(str).str[:3]
    _lim = pd.Series(np.where(_sic.str.startswith(("688", "689", "300", "301")),
                              0.195, 0.098), index=m.index)
    with np.errstate(all="ignore"):
        _one = (eh == el) & np.isfinite(eh)
        _chg = ec / prev - 1.0
        _fallback = (~np.isfinite(lu)) & _one & (_chg >= _lim - 0.005) & (eo >= ec * 0.999)
    blocked = blocked.to_numpy() | _fallback.to_numpy()
    out = lab.loc[~blocked].copy()
    stats = {"n_rows_before": int(len(lab)), "n_blocked": int(blocked.sum()),
             "blocked_share": (float(blocked.mean()) if len(lab) else 0.0),
             "source": "limit_up" if have_lu else "fallback_close_pct",
             "limit_up_missing": (not have_lu)}
    if verbose:
        print(f"  买不到过滤（次日一字涨停）：剔除 {stats['n_blocked']:,} 行 / "
              f"{stats['n_rows_before']:,}（{stats['blocked_share']:.3%}），"
              f"口径={stats['source']}", flush=True)
    return out, stats


def guard_missing_cols(art_cols, present: list[str], error: str | None = None) -> dict:
    """缺列护栏（fail-closed）：列集不可读 → lower_bound=True，禁止胜负判定。

    2026-10-27 审计 A7 / task-12 D7：旧实现读不到列集时 n_missing=0/lower_bound=False
    → 护栏放行（fail-open）。现在"无法证明口径完整"一律判下界。
    """
    from aiq.ml.eval_holdout import check_missing_cols
    if art_cols:
        return check_missing_cols(art_cols, present)
    return {"n_model_cols": None, "n_missing": None, "missing": [],
            "lower_bound": True,
            "message": "⚠ 无法读取模型列集（fail-closed）→ 无法证明口径完整，禁止胜负判定",
            "error": error}


# ---------------------------------------------------------------------------
# 子命令：single（单模型真实 IC；自 eval_single_model.py 迁入，行为不变）
# ---------------------------------------------------------------------------

def eval_single_main(argv: list[str] | None = None) -> int:
    """单模型在固定窗口上的真实 IC 评估（原 scripts/eval_single_model.py）。

    训练脚本记录的 ic_test 依赖训练当时数据；数据修复后必须重算。这里复用
    eval_ab.build_panel（同一面板），对固定窗口逐日算 rank IC + mean/ICIR/HAC t。
    """
    ap = argparse.ArgumentParser(prog="eval_model.py single")
    ap.add_argument("--ver", required=True, help="model_version")
    ap.add_argument("--track", default="main")
    ap.add_argument("--days", type=int, default=162)
    ap.add_argument("--profile", default="main")
    ap.add_argument("--out", default="")
    ap.add_argument("--rebuild", action="store_true",
                    help="重建评估面板（数据内容变了必须加；面板缓存键只含日期范围+版本，"
                         "不含数据内容，与特征缓存是同一类漏）")
    a = ap.parse_args(argv)

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from eval_ab import build_panel

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

    print(f"模型 {a.ver}  窗口 {a.days} 日  track={a.track}")
    print("构建评估面板（会复用特征缓存）...")
    panel = build_panel(cfg, store, a.track, days=a.days, verbose=True,
                        rebuild=a.rebuild)
    frame: pd.DataFrame = panel["frame"]
    target = panel.get("target") or "ret_fwd_ind_neutral"
    eval_dates = panel.get("eval_dates") or []
    print(f"  面板 {len(frame):,} 行 / {frame['date'].nunique()} 日 / 目标 {target}")

    from aiq.ml.registry import resolve_model_path
    row = store.query_one(
        "SELECT model_version, path FROM model_registry WHERE model_version=?",
        (a.ver,))
    if not row:
        print(f"✗ 注册表里没有 {a.ver}")
        return 1
    mp = Path(str(resolve_model_path(row["path"], Path(cfg["paths"]["data_dir"]))))
    if not mp.exists():
        alt = Path(cfg["paths"]["data_dir"]) / "models" / Path(
            str(row["path"]).replace("\\", "/")).name
        if alt.exists():
            mp = alt
    art = joblib.load(mp)
    cols = list(art.get("cols") or [])
    print(f"  模型文件 {mp.name}  {len(cols)} 列")

    from aiq.ml.lgb_model import predict as _predict

    # 逐日预测（predict 内部做填充+缩放+多 seed 平均）
    dates = sorted(frame["date"].astype(str).str[:10].unique())
    per_day = []
    for i, d in enumerate(dates, 1):
        sub = frame[frame["date"].astype(str).str[:10] == d]
        if len(sub) < 30:
            continue
        try:
            sc = np.asarray(_predict(str(mp), sub), dtype=float)
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ {d} 预测失败: {type(e).__name__}: {str(e)[:80]}")
            continue
        y = pd.to_numeric(sub[target], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(sc) & np.isfinite(y)
        if ok.sum() < 20:
            continue
        ic = pd.Series(sc[ok]).rank().corr(pd.Series(y[ok]).rank())
        if np.isfinite(ic):
            per_day.append((d, float(ic), int(ok.sum())))
        if i % 40 == 0:
            print(f"  [{i}/{len(dates)}] {d}  累计 {len(per_day)} 日")

    if not per_day:
        print("✗ 没有有效交易日")
        return 1
    ics = np.array([x[1] for x in per_day], dtype=float)
    mean_ic = float(ics.mean())
    std_ic = float(ics.std(ddof=1)) if len(ics) > 1 else 0.0
    icir = mean_ic / std_ic if std_ic > 0 else float("nan")
    se = hac_se_legacy(ics)
    hac_t_v = (mean_ic / se) if se else float("nan")

    print("\n" + "=" * 62)
    print(f"结果：{a.ver}")
    print("=" * 62)
    print(f"  有效交易日   {len(per_day)}（{per_day[0][0]} ~ {per_day[-1][0]}）")
    print(f"  mean rank IC {mean_ic:+.6f}")
    print(f"  std          {std_ic:.6f}")
    print(f"  ICIR         {icir:+.4f}")
    print(f"  HAC t        {hac_t_v:+.2f}   （lag=20，|t|>2 才算显著非零）")

    if a.out:
        Path(a.out).write_text(json.dumps({
            "model_version": a.ver, "target": target,
            "days_requested": a.days, "days_used": len(per_day),
            "window": [per_day[0][0], per_day[-1][0]],
            "mean_ic": round(mean_ic, 8), "std_ic": round(std_ic, 8),
            "icir": round(icir, 6) if np.isfinite(icir) else None,
            "hac_t": round(hac_t_v, 4) if np.isfinite(hac_t_v) else None,
            "daily_ic": [[d, round(v, 6), n] for d, v, n in per_day],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {a.out}")
    return 0


# ---------------------------------------------------------------------------
# 子命令：windows（分段样本外稳健性；自 eval_windows.py 迁入，行为不变）
# ---------------------------------------------------------------------------

def eval_windows_main(argv: list[str] | None = None) -> int:
    """分段样本外验证：一个改动是"真的有效"还是"某段行情碰巧有利"？

    把评估面板按日历切成 N 段**连续**区间，每段独立做逐日配对检验，要求：
    全部 N 段同向为正 且 全样本 |t| >= 2.5 → ACCEPT（可采纳）。
    只在一两段为正、或某段显著为负 → REJECT/INCONSISTENT（测试窗偏斜）。
    """
    ap = argparse.ArgumentParser(prog="eval_model.py windows")
    ap.add_argument("--track", required=True, choices=["star", "main"])
    ap.add_argument("--models", required=True, help="候选,基线（逗号分隔）")
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--panel", default=None)
    ap.add_argument("--extra-factors", default=None,
                    help="逗号分隔的 extra_factors 名（如 margin_bal_ratio,margin_net）；"
                         "评估含后置因子的模型时必须传，否则该模型的列会缺失")
    a = ap.parse_args(argv)
    k = a.k if a.k is not None else (4 if a.track == "star" else 5)
    cand, base = [m.strip() for m in a.models.split(",")][:2]

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.lgb_model import predict as lgb_predict
    from aiq.ml.registry import resolve_model_path

    cfg = load_config()
    cost = cost_rate_from_cfg(cfg)   # D3：从 config.backtest 推导（≈0.0030）
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])
    panel = Path(a.panel) if a.panel else sorted(
        (data_dir / "cache").glob(f"eval_panel_{a.track}_100d*.pkl"))[-1]
    frame = joblib.load(panel)["frame"]
    target = "ret_fwd" if "ret_fwd" in frame.columns else [
        c for c in frame.columns if c.startswith("ret_fwd")][0]

    # P（2026-10-24）：**评估面板不含 extra_factors**——eval_ab.py 的面板构建
    # 只走 compute_features（基础管道），不走 add_extra_factors。所以任何
    # 后置因子（cap_rep / float_ratio / margin_* 等）在面板里都缺失，
    # 用它预测这类模型会被"缺列→填充值"打折，判定直接失效。
    # 这里显式补上，让本脚本能公平评估后置因子模型。
    if a.extra_factors:
        from aiq.features.extra_factors import add_extra_factors
        names = [x.strip() for x in a.extra_factors.split(",") if x.strip()]
        cfg["ml"]["extra_factors"] = names
        before = set(frame.columns)
        frame = add_extra_factors(frame, cfg, store)
        added = sorted(set(frame.columns) - before)
        print(f"补算后置因子 {names} → 新增 {len(added)} 列: {added}")

    preds = {}
    for mv in (cand, base):
        row = store.query_one("SELECT path FROM model_registry WHERE model_version=?", (mv,))
        if row is None:
            print(f"未注册模型: {mv}")
            return 2
        preds[mv] = np.asarray(lgb_predict(resolve_model_path(row["path"], data_dir), frame),
                               dtype=float)
    alphas = {mv: _daily_alpha(p, frame, target, k, cost) for mv, p in preds.items()}

    dates = alphas[cand].index.union(alphas[base].index)
    n = len(dates)
    print(f"面板 {panel.name}  目标={target}  top-K={k}  成本={cost:.5f}（config.backtest）  "
          f"基准=当日中位数  共 {n} 个交易日")
    print(f"候选={cand}\n基线={base}\n")
    print(f"{'区间':28s} {'天数':>5s} {'Δalpha':>10s} {'t(HAC20)':>9s} {'方向':>6s}")
    seg_t: list[float] = []
    for i, chunk in enumerate(np.array_split(np.asarray(dates, dtype=object), a.windows), 1):
        seg = chunk.tolist()
        d, t, m = _paired(alphas[cand].reindex(seg).dropna(),
                          alphas[base].reindex(seg).dropna())
        seg_t.append(t)
        print(f"段{i} {str(seg[0])[:10]}~{str(seg[-1])[:10]:12s} {m:>5d} {d:+10.4f} {t:+7.2f} "
              f"{'+' if d > 0 else '-':>6s}")
    d_all, t_all, m_all = _paired(alphas[cand], alphas[base])
    print(f"{'全样本':28s} {m_all:>5d} {d_all:+10.4f} {t_all:+7.2f}")
    pos = sum(1 for x in seg_t if x > 0)
    print(f"\n分段同向为正: {pos}/{len(seg_t)}")
    if pos == len(seg_t) and abs(t_all) >= 2.5 and d_all > 0:
        print("判定 = **ACCEPT**（全部分段同向为正 且 全样本显著）")
    elif pos == 0 and abs(t_all) >= 2.5 and d_all < 0:
        print("判定 = **REJECT**（全部分段同向为负 且 全样本显著）")
    elif pos == len(seg_t) and d_all > 0:
        print("判定 = TENTATIVE（分段一致为正，但全样本未达显著）")
    else:
        print("判定 = **INCONSISTENT**（分段方向不一致 → 全样本结果不可信，"
              "很可能是测试窗偏斜）")
    return 0


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------

_SUBCOMMANDS = {"single": eval_single_main, "windows": eval_windows_main}


def main(argv: list[str] | None = None) -> int:
    """统一入口：python scripts/eval_model.py [single|windows] <各自参数>。

    无子命令时默认 single（兼容旧命令行习惯）。
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in _SUBCOMMANDS:
        sub = args.pop(0)
    else:
        sub = "single"
    return _SUBCOMMANDS[sub](args)


if __name__ == "__main__":
    raise SystemExit(main())
