# -*- coding: utf-8 -*-
"""方向八：从模型预测失败中挖因子（2026-10-27）。

## 为什么这个方向最优先

GPT 给的 8 个方向里，方向一/二需要分钟数据（我们没有），方向三/四/五/七需要
先猜"哪个因子可能有信息"。**方向八不需要猜** —— 它直接问：

    模型在哪里系统性地犯错？

如果模型的残差与某个变量相关，说明**该变量含模型未利用的信息** —— 这就是
可以立刻验证的候选因子，而且**天然有增量保证**（因为模型当前没用它）。

## 方法（严格避免二次过拟合）

1. 在 **OOS 窗口**（2026-01-20 ~ 2026-09-17）上，用**现有模型**逐日预测。
   模型训练截止 2025-11-20，所以这段是真正的样本外。
2. 残差 = 实际行业中性收益 − 预测分数（都转成当日横截面 rank 再相减，
   避免分数尺度问题）。
3. 对每个候选变量 X：
   * **残差 IC** = corr(rank(X), rank(residual))。显著非零 → 模型没把 X 用够。
   * **十分位残差曲线** = 按 X 分 10 组，看组均残差是否单调/有序。
     * 单调 → 模型欠拟合一个单调关系（可以直接加特征或做变换）
     * U 形/倒 U → 模型欠拟合一个非线性关系（树模型本该能学到，说明分裂不够）
   * **条件残差** = 在 X 的每个分位内，再按市场状态 bucket 看残差 → 方向六
4. 所有检验都用 **HAC(lag=20)** 算 t，因为逐日标签 h=20 高度重叠。

## 关键纪律

* **只用 OOS 残差**。在有监督训练集上找残差模式 = 找模型自己的过拟合噪声。
* **多重检验**。会对几十个候选做检验，用 Benjamini-Hochberg FDR 控制。
* 结论只用于**生成假设**，不直接当作因子有效性证据 —— 需再用 `factor_lab.py`
  在独立框架里验证增量。

## 用法

    python scripts/residual_mining.py --out residual_mining.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def _hac_se(x: np.ndarray, lag: int = 20) -> float | None:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return None
    e = x - x.mean()
    s = float(e @ e) / n
    for L in range(1, min(lag, n - 1) + 1):
        w = 1.0 - L / (lag + 1.0)
        s += 2.0 * w * float(e[L:] @ e[:-L]) / n
    return float(np.sqrt(s / n)) if s > 0 else None


def _tstat(x: np.ndarray) -> tuple[float, float | None]:
    """返回 (mean, HAC t)。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return float("nan"), None
    se = _hac_se(x)
    return float(x.mean()), (float(x.mean() / se) if se else None)


def _bh_fdr(pvals: list[float], alpha: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg FDR 控制，返回哪些通过。"""
    n = len(pvals)
    if n == 0:
        return []
    order = np.argsort(pvals)
    passed = [False] * n
    kmax = -1
    for rank, idx in enumerate(order, 1):
        if pvals[idx] <= alpha * rank / n:
            kmax = rank
    for rank, idx in enumerate(order, 1):
        if rank <= kmax:
            passed[idx] = True
    return passed


def _norm_sf(t: float) -> float:
    """标准正态双侧 p 值（不引 scipy）。"""
    if not np.isfinite(t):
        return 1.0
    from math import erfc, sqrt
    return float(erfc(abs(t) / sqrt(2.0)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-ver", default="")
    ap.add_argument("--days", type=int, default=162)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.industry import load_industry_map
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.lgb_model import predict as model_predict
    from aiq.ml.registry import resolve_model_path
    from eval_ab import build_panel

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])
    ind_map = load_industry_map(store)

    mv = a.model_ver
    if not mv:
        r = store.query_one(
            "SELECT model_version FROM model_registry WHERE kind='lgb' "
            "AND profile='main' AND regime IS NULL "
            "AND (status IS NULL OR status!='retired') "
            "ORDER BY trained_at DESC LIMIT 1")
        mv = (r or {}).get("model_version", "")
    row = store.query_one(
        "SELECT path FROM model_registry WHERE model_version=?", (mv,))
    mp = Path(str(resolve_model_path((row or {}).get("path", ""), data_dir)))
    if not mp.exists():
        mp = data_dir / "models" / Path(str((row or {}).get("path", "")).replace("\\", "/")).name
    print(f"模型 {mv}  {mp.name}")

    print("构建 OOS 面板...", flush=True)
    panel = build_panel(cfg, store, "main", days=a.days, verbose=False)
    fr = panel["frame"]
    tgt = panel.get("target") or "ret_fwd_ind_neutral"
    fr["date"] = fr["date"].astype(str).str[:10]
    print(f"  面板 {len(fr):,} 行 / {fr['date'].nunique()} 日", flush=True)

    # 逐日预测 + 横截面 rank
    recs = []
    dates = sorted(fr["date"].unique())
    for i, d in enumerate(dates, 1):
        sub = fr[fr["date"] == d].copy()
        if len(sub) < 100:
            continue
        try:
            sub["pred"] = model_predict(str(mp), sub)
        except Exception as e:  # noqa: BLE001
            if i <= 2:
                print(f"  ✗ {d}: {type(e).__name__}: {str(e)[:70]}", flush=True)
            continue
        y = pd.to_numeric(sub[tgt], errors="coerce")
        ok = sub["pred"].notna() & y.notna()
        if ok.sum() < 100:
            continue
        s = sub[ok].copy()
        yy = y[ok]
        # 转 rank 再相减 → 残差是"该股实际排名 - 模型给的排名"
        s["y_rank"] = yy.rank(pct=True)
        s["p_rank"] = s["pred"].rank(pct=True)
        s["resid"] = s["y_rank"] - s["p_rank"]
        s["ind"] = s["symbol"].map(ind_map)
        recs.append(s[["date", "symbol", "ind", "y_rank", "p_rank", "resid", tgt]])
        if i % 40 == 0:
            print(f"  [{i}/{len(dates)}] 累计 {len(recs)} 日", flush=True)
    if not recs:
        print("✗ 无有效日")
        return 1
    R = pd.concat(recs, ignore_index=True)
    print(f"\n残差样本 {len(R):,} 行 / {R['date'].nunique()} 日", flush=True)
    print(f"  残差均值 {R['resid'].mean():+.6f}   std {R['resid'].std():.6f}")

    # ---------- 候选变量（只用在面板里已存在的列，无需重算因子） ----------
    cands = [c for c in fr.columns
             if c.startswith(("f_ret_", "f_vol", "f_amt", "f_turnover", "f_market_cap",
                              "f_volatility", "f_range_pos", "f_gap", "f_clv",
                              "f_ind_", "f_mkt_", "f_main_net", "f_lhb", "f_pe_",
                              "f_pb_", "f_roe", "f_amihud", "f_momentum", "f_dist_",
                              "f_boll", "f_rsi", "f_macd", "f_stoch", "f_skew", "f_kurt",
                              "f_downside", "f_logvol", "f_atr", "f_obv", "f_volume_",
                              "f_volprice", "f_limit", "f_rsv", "f_breakout",
                              "f_rel_ret", "f_is_", "f_log_accel"))]
    cands = [c for c in dict.fromkeys(cands) if c in fr.columns]
    print(f"\n候选变量 {len(cands)} 个", flush=True)

    # 把候选列并进残差表
    key = ["date", "symbol"]
    R = R.merge(fr[key + cands].drop_duplicates(subset=key), on=key, how="left")

    # ---------- 检验 1：残差 IC（逐日） ----------
    results = []
    for c in cands:
        ics, dq = [], []
        for d, sub in R.groupby("date"):
            x = pd.to_numeric(sub[c], errors="coerce")
            r = sub["resid"]
            ok = x.notna() & r.notna()
            if ok.sum() < 80:
                continue
            v = x[ok].rank().corr(r[ok].rank())
            if np.isfinite(v):
                ics.append(float(v))
        if len(ics) < 20:
            continue
        m, t = _tstat(np.array(ics))
        results.append({"var": c, "n_days": len(ics),
                        "resid_ic": round(m, 6) if np.isfinite(m) else None,
                        "hac_t": round(t, 3) if t is not None else None,
                        "p": _norm_sf(t) if t is not None else 1.0})
    # FDR
    ps = [r["p"] for r in results]
    passed = _bh_fdr(ps, 0.05) if ps else []
    for r, ok in zip(results, passed):
        r["fdr_pass"] = bool(ok)
    results.sort(key=lambda x: -abs(x.get("resid_ic") or 0))

    print(f"\n{'变量':<24}{'残差IC':>10}{'HAC t':>8}{'FDR':>6}  天数")
    print("-" * 62)
    for r in results[:25]:
        flag = "✓" if r["fdr_pass"] else ""
        print(f"{r['var']:<24}{r['resid_ic']:>+10.5f}{r['hac_t']:>8.2f}{flag:>6}  {r['n_days']}")

    # ---------- 检验 2：十分位残差曲线（看模型欠拟合什么形状） ----------
    print("\n=== 十分位残差曲线（Top 3 候选）===")
    curves = {}
    for r in results[:3]:
        c = r["var"]
        vals = []
        for d, sub in R.groupby("date"):
            x = pd.to_numeric(sub[c], errors="coerce")
            ok = x.notna() & sub["resid"].notna()
            if ok.sum() < 300:
                continue
            try:
                q = pd.qcut(x[ok].rank(method="first"), 10, labels=False)
            except ValueError:
                continue
            for k in range(10):
                m = (q == k)
                if m.sum():
                    vals.append((k, float(sub.loc[ok, "resid"][m].mean())))
        if vals:
            df = pd.DataFrame(vals, columns=["decile", "resid_mean"])
            cur = df.groupby("decile")["resid_mean"].mean().round(4)
            curves[c] = {int(k): float(v) for k, v in cur.items()}
            shape = " ".join(f"{v:+.3f}" for v in cur.values)
            trend = cur.iloc[-1] - cur.iloc[0]
            print(f"  {c}:")
            print(f"    D1..D10: {shape}")
            print(f"    D10-D1 = {trend:+.4f}  （>0 = 高值组实际表现好于模型预期）")

    # ---------- 检验 3：残差 × 市场状态（方向六） ----------
    print("\n=== 残差 × 市场状态（方向六）===")
    if "f_mkt_regime" in R.columns:
        for g, sub in R.groupby("f_mkt_regime"):
            m, t = _tstat(sub["resid"].to_numpy())
            print(f"  regime={g}: 残差均值 {m:+.6f}  HAC t {t if t else float('nan'):+.2f}  n={len(sub):,}")
    # 残差 × 市值分组
    if "f_market_cap_log" in R.columns:
        print("\n=== 残差 × 市值五分位 ===")
        R["_mcq"] = pd.qcut(R["f_market_cap_log"].rank(method="first"), 5, labels=False)
        for k, sub in R.groupby("_mcq"):
            m, t = _tstat(sub["resid"].to_numpy())
            print(f"  Q{int(k)+1}: 残差均值 {m:+.6f}  t {t if t else float('nan'):+.2f}  n={len(sub):,}")

    out = {"model_version": mv, "n_days": int(R["date"].nunique()),
           "n_rows": int(len(R)), "resid_mean": float(R["resid"].mean()),
           "resid_std": float(R["resid"].std()),
           "var_scan": results, "decile_curves": curves}
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                          default=str), encoding="utf-8")
        print(f"\n已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
