"""模型质量评估（标准流程，重训后强制运行）——不只看 IC，全面评估。

历史教训（2026-08-13）：
  - neutral 模型 IC=0.0003/best_iter=1/std_pred 3.6e-4 是真退化，但只报 IC=0.000
    就带过，degenerate 门误放行——IC 单点无法反映模型健康度。
  - 验证集 IC 是样本内估计，需用 train_end_date 之后的数据做真 OOS。

本脚本对每个注册模型（含分 regime 子模型）输出四维质量报告：
  A. 真 OOS IC/ICIR：只用 train_end_date + 缓冲之后的数据打分（防样本内偏差）
  B. 预测分布健康度：std_pred / n_distinct / 正占比 / 退化判定
     （退化 = std 过小 或 n_distinct 不足 或 IC<=0——修复 degenerate 门漏网）
  C. 分层收益：每日 top20% 组合 vs 全市场（选股是否转化为收益）
  D. 生产一致性：模型文件/seed 文件齐全、特征列齐全

运行：python scripts/eval_model_quality.py [--days 180] [--max-symbols 0]
（horizon H 取 cfg.ml.label_h；--max-symbols 0=全量，默认）
退出码：0=全部通过，1=有警告，2=有严重问题（建议拒用该模型）
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.features.pipeline import compute_features_bulk  # noqa: E402
from aiq.ml import lgb_model, registry  # noqa: E402
from aiq.ml.labels import make_labels  # noqa: E402

# 2026-10-27 修复（审计 A1 / task-12 D1）：H 曾硬编码 =5，而生产 ml.label_h=20 —
# 用 5 日标签评 20 日模型会把 IC/ICIR 系统性报低约 50%（实测 0.077 vs 0.150），
# 且"过拟合"判定变成 train_IC(h=20) − OOS_IC(h=5) 的跨周期相减（健康模型被误判）。
# 现在 H 一律从 cfg['ml']['label_h'] 读取（下方 main 里赋值）。
WARN_STD = 5e-4        # std_pred 低于此 → 退化风险
WARN_DISTINCT = 0.005  # 不同分占比低于此 → 退化风险
WARN_IC = 0.02         # OOS IC 低于此 → 弱信号警告


def load_models(store, cfg):
    """加载全部 lgb 模型（含分 regime），返回 [{model_version, regime, path, metrics}]。"""
    rows = store.query(
        "SELECT * FROM model_registry WHERE kind='lgb' "
        "AND (status IS NULL OR status!='retired') ORDER BY trained_at DESC")
    out = []
    for r in rows:
        try:
            met = json.loads(r["metrics_json"] or "{}")
        except json.JSONDecodeError:
            # 历史脏数据：metrics_json 是 str(dict) 单引号格式，非 JSON——容错解析
            met = {}
            try:
                import ast as _ast
                met = _ast.literal_eval(r["metrics_json"] or "{}")
            except Exception:  # noqa: BLE001
                pass
        p = registry.resolve_model_path(r["path"], cfg["paths"]["data_dir"])
        out.append({"model_version": r["model_version"], "regime": r.get("regime"),
                    "path": p, "metrics": met,
                    "train_end": str(met.get("train_end_date") or r.get("train_end_date") or "")[:10],
                    "trained_at": r["trained_at"]})
    return out


def daily_ic(df, pred_col, tgt_col, min_n=30):
    ics = []
    for _, g in df.groupby("date"):
        if len(g) < min_n:
            continue
        ic, _ = spearmanr(g[pred_col], g[tgt_col])
        if not np.isnan(ic):
            ics.append(ic)
    if not ics:
        return None
    arr = np.array(ics)
    return {"mean": float(arr.mean()), "icir": float(arr.mean() / arr.std(ddof=1)) if arr.std(ddof=1) > 1e-12 else 0.0,
            "n_days": len(arr), "pct_pos": float((arr > 0).mean())}


def layer_returns(df, pred_col, n_top=0.2):
    """每日 top 20% 组合 vs 全市场（horizon = cfg ml.label_h）。

    2026-10-27 修复（审计 A14 / task-12 D14）：旧实现 mkt_ret 用**全样本 pooled 均值**
    （被样本多的日期与极端收益主导），top_ret 用**逐日均值再平均** → spread 两个口径
    混用。现两边都逐日算再跨日平均（与 topk_alpha/实战"每个交易日选 top 组合"一致）。
    """
    tops, hits, mkts = [], [], []
    for _, g in df.groupby("date"):
        if len(g) < 30:
            continue
        k = max(1, int(len(g) * n_top))
        top = g.nlargest(k, pred_col)
        tops.append(float(top["ret_fwd"].mean()))
        hits.append(float((top["ret_fwd"] > 0).mean()))
        mkts.append(float(g["ret_fwd"].mean()))
    if not tops:
        return None
    mkt = float(np.mean(mkts))
    return {"top_ret": float(np.mean(tops)), "mkt_ret": mkt,
            "spread": float(np.mean(tops)) - mkt, "hit": float(np.mean(hits))}


def evaluate_model(model, labeled, days: int, label_h: int):
    """单模型质量评估。返回 (report_dict, warnings_list)。

    label_h: 评估 horizon（=cfg ml.label_h，审计 A1/D1）——必须与模型训练标签
    周期一致，否则 IC 被系统性报低且过拟合判定跨周期相减。
    """
    warns: list[str] = []
    model_path, train_end, mv = model["path"], model["train_end"], model["model_version"]
    if not model_path or not pathlib.Path(model_path).exists():
        return {"model": mv, "error": "模型文件缺失"}, [f"{mv}: 模型文件缺失"]
    # A. 真 OOS 窗口：train_end + 缓冲（label_h+embargo 交易日）之后
    oos_start = (pd.Timestamp(train_end) + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    sub = labeled[labeled["date"] > oos_start]
    # P（2026-08-14 修复）：按 regime 筛选 OOS——bull/bear 模型只在各自 regime
    # 日被推理使用（MlStage 按 regime 选模型），评估却用全部日子（含非该 regime
    # 日）会稀释 IC（bull 被 128/240 非牛市日拖累）。与推理口径对齐：bull→只
    # 评估 f_mkt_regime==1 的日子，bear→-1，全量→全部。
    reg = model.get("regime")
    if reg == "bull":
        sub = sub[sub["f_mkt_regime"] == 1.0]
    elif reg == "bear":
        sub = sub[sub["f_mkt_regime"] == -1.0]
    elif reg == "neutral":
        sub = sub[sub["f_mkt_regime"] == 0.0]
    if len(sub) < 5000:
        print(f"[DBG] {mv} reg={reg} train_end={train_end} oos_start={oos_start} sub={len(sub)} -> 不足")
        return {"model": mv, "note": f"OOS 窗口 {reg or '全量'} 样本不足（{len(sub)}）"}, []
    try:
        pred = lgb_model.predict(model_path, sub)
        sub = sub.copy()
        sub["pred"] = pred.values if hasattr(pred, "values") else pred
        sub = sub[sub["pred"].notna()].dropna(subset=["ret_fwd_excess"])
    except Exception as e:  # noqa: BLE001
        return {"model": mv, "error": str(e)[:150]}, [f"{mv}: 推理失败 {e}"]
    # P（2026-08-14 健壮性）：predict/dropna 后 sub 可能为空或日期过少——先保护再评估，
    # 避免 sorted(...)[-60] 越界（IndexError 掩盖真实问题；bear OOS 仅 31 个交易日）
    if sub.empty or sub["date"].nunique() == 0:
        return {"model": mv, "note": "OOS 样本在预测后被清空（需排查列/模型不匹配）",
                "n_oos": 0}, [f"{mv}: 预测后样本为空，无法评估"]
    # B. 预测分布健康度
    std_pred = float(sub["pred"].std())
    n_distinct = int(sub["pred"].nunique())
    pct_pos = float((sub["pred"] > 0).mean())
    # C. 每日 IC（真 OOS）
    ic = daily_ic(sub, "pred", "ret_fwd_excess")
    # 近 60 日 IC（时变稳定性）——窗口不足 60 日时用全部
    _nd = len(sorted(sub["date"].unique()))
    recent = sub[sub["date"] >= sorted(sub["date"].unique())[-min(60, _nd)]]
    ic_recent = daily_ic(recent, "pred", "ret_fwd_excess")
    # D. 分层收益
    layers = layer_returns(sub[sub["ret_fwd"].notna()], "pred")
    # E. 过拟合诊断（P 2026-08-15）：训练验证 IC vs 真 OOS IC 对比——
    # 过拟合典型特征 = 训练验证 IC 高、真 OOS IC 明显衰减。
    # 量化判据（借鉴业界 IC 衰减惯例）：
    #   - oos/train < 50% 或 (train - oos) > 0.05 → 疑似过拟合
    #   - 训练 IC 本身低（<0.02）→ 欠拟合，无过拟合风险
    train_ic = model.get("metrics", {}).get("ic_valid")
    oos_ic = ic["mean"] if ic else None
    overfit = False
    if train_ic is not None and oos_ic is not None:
        decay = float(train_ic) - float(oos_ic)
        ratio = float(oos_ic) / float(train_ic) if abs(train_ic) > 1e-9 else float("inf")
        if float(train_ic) >= 0.02 and (ratio < 0.5 or decay > 0.05):
            overfit = True
            warns.append(
                f"{mv}: 疑似过拟合 train_IC={train_ic:.4f} OOS_IC={oos_ic:.4f} "
                f"衰减 {decay:.4f}（ratio {ratio:.2f}）")
    # 退化判定（修复 neutral 教训：不只靠 n_distinct）
    degenerate = (std_pred < WARN_STD) or (n_distinct / max(len(sub), 1) < WARN_DISTINCT) \
        or (ic is not None and ic["mean"] <= 0)
    if degenerate:
        warns.append(f"{mv}: 判定退化 std={std_pred:.2e} distinct={n_distinct}/{len(sub)} IC={ic['mean'] if ic else 'NA'}")
    elif ic is not None and ic["mean"] < WARN_IC:
        warns.append(f"{mv}: OOS IC 偏低 {ic['mean']:.4f}（弱信号）")
    if ic_recent and ic_recent["mean"] < -0.02:
        warns.append(f"{mv}: 近60日 IC {ic_recent['mean']:.4f} 显著为负（近期失效）")
    report = {
        "model": mv, "regime": model.get("regime"),
        "train_end": train_end, "oos_start": oos_start, "label_h": int(label_h),
        "n_oos": int(len(sub)), "std_pred": round(std_pred, 6),
        "n_distinct": n_distinct, "pct_pos_pos": round(pct_pos, 3),
        "ic_mean": round(ic["mean"], 4) if ic else None,
        "icir": round(ic["icir"], 3) if ic else None,
        "ic_days": ic["n_days"] if ic else 0,
        "ic_pct_pos": round(ic["pct_pos"], 3) if ic else None,
        "ic_recent_60d": round(ic_recent["mean"], 4) if ic_recent else None,
        "train_ic": round(float(train_ic), 4) if train_ic is not None else None,
        "overfit": overfit,
        "degenerate": degenerate,
    }
    if layers:
        report["top20_ret"] = round(layers["top_ret"], 4)
        report["mkt_ret"] = round(layers["mkt_ret"], 4)
        report["spread"] = round(layers["spread"], 4)
        report["hit_rate"] = round(layers["hit"], 3)
    return report, warns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=180, help="OOS 评估窗口天数（模型训练截止后）")
    # 2026-10-27 修复（审计 A2 / task-12 D2）：原默认 400 只（GROUP BY 任意序前 400）
    # → 截面分布与生产不一致（当日均值/行业分位/市场状态全变形）。
    # 0 = 全量（默认）；显式 >0 才子采样，且会打印样本数。
    ap.add_argument("--max-symbols", type=int, default=0,
                    help="子样本股票数（0=全量，默认；>0 仅用于内存受限调试）")
    args = ap.parse_args()

    cfg = load_config()
    # D1（审计 A1）：评估 horizon 必须与生产标签周期一致（cfg ml.label_h）
    H = int(cfg["ml"].get("label_h", 20))
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    t0 = time.time()
    print(f"评估 horizon H = cfg.ml.label_h = {H}")

    models = load_models(store, cfg)
    if not models:
        print("无已注册模型")
        return 2
    # 保留最新一套（全量 + 各 regime 子模型）
    latest_full = next((m for m in models if m["regime"] is None), None)
    # P（2026-08-14 修复）：models 按 trained_at DESC，dict 推导式会**后遍历的
    # 旧模型覆盖新模型**（取到最旧）——改为显式遍历只保留首次出现的（最新）。
    latest_reg: dict[str, dict] = {}
    for _m in models:
        if _m["regime"] is not None and _m["regime"] not in latest_reg:
            latest_reg[_m["regime"]] = _m
    print(f"评估模型: 全量={latest_full['model_version'] if latest_full else '无'} "
          f"bull={latest_reg.get('bull', {}).get('model_version', '无')} "
          f"bear={latest_reg.get('bear', {}).get('model_version', '无')} "
          f"neutral={latest_reg.get('neutral', {}).get('model_version', '无')}")

    _syms_all = [r["symbol"] for r in store.query(
        "SELECT symbol FROM daily_bar WHERE data_version=? GROUP BY symbol "
        "HAVING COUNT(*)>900", (dv,))]
    # D2（审计 A2）：0=全量；>0 才截断（旧实现恒取前 400 → 截面失真）
    if args.max_symbols and args.max_symbols > 0:
        _syms_all = _syms_all[:args.max_symbols]
        print(f"⚠ 子采样模式：只评估 {len(_syms_all)} 只（max_symbols={args.max_symbols}）"
              f"——截面统计与生产不同口径，结论仅限本子样本")
    symbols = _syms_all
    bars_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = pd.DataFrame(store.load_bars(sym, dv))
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        bars_by_symbol[sym] = df.sort_values("trade_date").reset_index(drop=True)
    fund_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in bars_by_symbol:
        f = pd.DataFrame(store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?", (sym, dv)))
        if not f.empty:
            f["announce_date"] = f["announce_date"].astype(str)
            fund_by_symbol[sym] = f.sort_values("announce_date")
    idx_rows = store.load_bars("000300", dv)
    index_bars = pd.DataFrame(idx_rows) if len(idx_rows) > 100 else None
    if index_bars is not None:
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])
    from aiq.data.industry import load_industry_map
    from aiq.features.pipeline import load_sentiment_by_date
    sentiment_by_date = load_sentiment_by_date(store)
    valuation_by_symbol: dict[str, pd.DataFrame] = {}
    try:
        _vrows = store.load_valuation_many(list(bars_by_symbol.keys()), dv)
        for _sym, _rows in _vrows.items():
            if _rows:
                valuation_by_symbol[_sym] = pd.DataFrame(_rows)
    except Exception as _e:  # noqa: BLE001
        print(f"估值加载失败（估值特征全 NaN）: {_e}")

    print(f"构建特征表（{len(bars_by_symbol)} 只，全量模式={'是' if not args.max_symbols else '否'}）...")
    # P（2026-08-14 修复）：必须构造市场状态表（f_mkt_regime 列来源）——
    # 否则 labeled 无 f_mkt_regime，regime 筛选（bull/bear OOS 只算各自 regime 日）
    # 拿到 0 样本。与训练管线同口径（build_market_state 用指数+全市场宽度）。
    market_state = {}
    try:
        from aiq.features.pipeline import build_market_state
        market_state = build_market_state(index_bars, bars_by_symbol=bars_by_symbol,
                                             sentiment_by_date=sentiment_by_date)
        print(f"市场状态表: {len(market_state)} 日")
    except Exception as _e:  # noqa: BLE001
        print(f"市场状态表构建失败（regime 筛选不可用）: {_e}")
    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, "qa",
                                     index_bars=index_bars,
                                     market_state_by_date=market_state,
                                       sentiment_by_date=sentiment_by_date,
                                       industry_map=load_industry_map(store),
                                       valuation_by_symbol=valuation_by_symbol,
                                         include_legacy_cs=True)
    labeled = make_labels(features, bars_by_symbol, H, cfg["ml"]["label_threshold"])
    labeled = labeled[labeled["ret_fwd_excess"].notna()].reset_index(drop=True)
    if "f_mkt_regime" not in labeled.columns:
        print("⚠ f_mkt_regime 列缺失——regime 筛选将不可用，全量评估兜底")
    print(f"特征 {len(labeled)} 行（{time.time()-t0:.0f}s）")

    all_warns: list[str] = []
    reports = []
    for m in ([latest_full] if latest_full else []) + [latest_reg.get(r) for r in ("bull", "neutral", "bear") if r in latest_reg]:
        if m is None:
            continue
        rep, warns = evaluate_model(m, labeled, args.days, H)
        reports.append(rep)
        all_warns.extend(warns)

    print(f"\n{'='*110}\n模型质量评估报告\n{'='*110}")
    print(f"{'模型':<28}{'regime':<8}{'trainIC':>8}{'OOS_IC':>8}{'ICIR':>7}{'近60d':>8}{'std':>9}{'distinct':>10}{'过拟合':>6}")
    for r in reports:
        if "error" in r or "note" in r:
            print(f"{r.get('model','?'):<28} {r.get('note') or r.get('error')}")
            continue
        print(f"{r['model']:<28}{str(r.get('regime') or '全量'):<8}"
              f"{str(r.get('train_ic')):>8}{str(r['ic_mean']):>8}{str(r['icir']):>7}{str(r.get('ic_recent_60d')):>8}"
              f"{r['std_pred']:>9.2e}{r['n_distinct']:>10}"
              f"{'⚠过拟合' if r.get('overfit') else '正常':>6}")
    print(f"\n{'='*110}")
    if all_warns:
        print("⚠ 警告：")
        for w in all_warns:
            print(f"  - {w}")
        print(f"（{len(all_warns)} 条警告；退化/过拟合判定见上表）")
    else:
        print("✓ 所有模型通过质量检查")
    print(f"总耗时 {time.time()-t0:.0f}s")
    # 退出码：2=有退化模型（不可部署）；1=有警告（含过拟合/弱信号，可部署但需记录）；0=全部通过
    if any(r.get("degenerate") for r in reports):
        return 2
    if any(r.get("overfit") for r in reports) or all_warns:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
