# -*- coding: utf-8 -*-
"""多周期**加权**集成评估：等权集成已实测失效（稀释），加权是否有救？

## 背景

2026-10-24 实测（star 轨）：
    成员自身目标 IC：h5=0.031、h10=0.059、h20=0.078
    等权集成 combo_ic = 0.0704  <  h20 单独 0.0779   → **等权稀释**

解析式给出方向：等权平均两预测的 IC ≈ (a+b)/√(2(1+ρ))；成员强度差 2.5 倍时，
弱成员带来的方差下降 < 它带来的偏差。**但加权组合没试过**——如果把 80~90% 的
权重给最强的 h20，理论上可以在不损失主模型的前提下小幅降方差。

## 本脚本做什么（纯离线，不训练、不写模型注册表）

在同一个评估面板上：
  1. 加载 h5/h10/h20 三个成员（按 rank 标准化后加权，避免不同 horizon 的
     分数尺度不一致）；
  2. 对一组权重组合，逐日算 rank-IC 与**净 top-K alpha**（扣成本）；
  3. 与"只用 h20"（权重 0/0/1）做**逐日配对 t 检验**——这是唯一可信的判定口径。

## 用法

    python scripts/eval_mh_weighted.py --track star --k 4
    python scripts/eval_mh_weighted.py --track main --k 5
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml.lgb_model import predict as lgb_predict  # noqa: E402
from aiq.ml.registry import resolve_model_path  # noqa: E402

COST = 0.0016          # 单边成本（佣金+印花+滑点，与 eval_ab.py 一致）


def _rank_norm(s: pd.Series) -> pd.Series:
    """横截面 rank → [0,1]，让不同 horizon 的分数尺度可比。"""
    r = s.rank(method="average")
    n = len(r)
    return (r - 0.5) / max(n, 1)


def daily_ic(pred: np.ndarray, frame: pd.DataFrame, target: str) -> tuple[float, float, int, np.ndarray]:
    d = frame[["date"]].copy()
    d["p"] = np.asarray(pred, dtype=float)
    d["y"] = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float)
    ics = []
    for _, g in d.groupby("date"):
        g = g[np.isfinite(g["p"]) & np.isfinite(g["y"])]
        if len(g) < 20 or g["p"].nunique() < 3:
            continue
        ic, _ = spearmanr(g["p"], g["y"])
        if np.isfinite(ic):
            ics.append(ic)
    a = np.asarray(ics, dtype=float)
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a)), len(a), a


def daily_topk_alpha(pred: np.ndarray, frame: pd.DataFrame, target: str,
                     k: int) -> tuple[float, np.ndarray]:
    d = frame[["date"]].copy()
    d["p"] = np.asarray(pred, dtype=float)
    d["y"] = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float)
    alphas = []
    for _, g in d.groupby("date"):
        g = g[np.isfinite(g["p"]) & np.isfinite(g["y"])]
        if len(g) < k * 3:
            continue
        top = g.nlargest(k, "p")["y"].mean()
        alphas.append(float(top) - float(g["y"].mean()) - 2 * COST)
    return float(np.mean(alphas)), np.asarray(alphas, dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="star", choices=["star", "main"])
    ap.add_argument("--k", type=int, default=None, help="top-K（缺省 star=4 main=5）")
    ap.add_argument("--panel", default=None)
    args = ap.parse_args()
    k = args.k if args.k is not None else (4 if args.track == "star" else 5)

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])

    # 面板：优先用现成的 eval 面板
    if args.panel:
        panel_path = Path(args.panel)
    else:
        cands = sorted((data_dir / "cache").glob(f"eval_panel_{args.track}_100d*.pkl"))
        if not cands:
            print(f"找不到 {args.track} 的评估面板")
            return 2
        panel_path = cands[-1]
    frame = joblib.load(panel_path)["frame"]
    target = "ret_fwd" if "ret_fwd" in frame.columns else [
        c for c in frame.columns if c.startswith("ret_fwd")][0]
    print(f"面板 {panel_path.name}  {len(frame):,} 行  {frame['date'].nunique()} 天  目标={target}")

    # 三个 horizon 成员
    members: dict[int, str] = {}
    for r in store.query(
            "SELECT model_version FROM model_registry WHERE kind='lgb' AND profile=? "
            "AND model_version LIKE '%\\_h%' ESCAPE '\\' ORDER BY trained_at", (args.track,)):
        mv = r["model_version"]
        for h in (5, 10, 20):
            if mv.endswith(f"_h{h}"):
                members[h] = mv
    if len(members) < 3:
        print(f"多周期成员不全（找到 {members}）——需先跑 --multi-horizon")
        return 2
    print("成员:", members)

    preds: dict[int, np.ndarray] = {}
    for h, mv in members.items():
        row = store.query_one("SELECT path FROM model_registry WHERE model_version=?", (mv,))
        preds[h] = np.asarray(lgb_predict(resolve_model_path(row["path"], data_dir), frame),
                              dtype=float)
        m, se, n, _ = daily_ic(preds[h], frame, target)
        print(f"  h{h:<3} 单独 IC={m:+.4f} (se {se:.4f})")

    # 按日 rank 标准化后再加权（不同 horizon 的分数尺度不同）。
    # 注意：preds 是**位置数组**，frame.index 可能是非连续标签（concat 拼接），
    # 所以先用 frame.index 建 Series 再 groupby.transform —— 不能用 p[g.index]。
    rk = pd.DataFrame({
        h: pd.Series(p, index=frame.index)
             .groupby(frame["date"]).transform(_rank_norm)
        for h, p in preds.items()})

    weights = [(0.0, 0.0, 1.0), (0.0, 0.1, 0.9), (0.0, 0.2, 0.8),
               (0.1, 0.1, 0.8), (0.1, 0.2, 0.7), (0.2, 0.2, 0.6),
               (1 / 3, 1 / 3, 1 / 3)]
    base_alpha = None
    base_daily = None
    print(f"\n{'w(h5,h10,h20)':22s} {'IC':>9s} {'ICIR':>7s} {'净top{k}alpha':>12s} {'Δalpha':>9s} {'t':>7s}")
    rows = []
    for w in weights:
        comb = (rk[5] * w[0] + rk[10] * w[1] + rk[20] * w[2]).to_numpy(dtype=float)
        ic, se, n, ics = daily_ic(comb, frame, target)
        icir = ic / (ics.std(ddof=1) if ics.std(ddof=1) else np.nan)
        alpha, daily = daily_topk_alpha(comb, frame, target, k)
        if base_daily is None:
            base_daily = daily
            base_alpha = alpha
            dalpha = t = 0.0
            tag = "  ← 基线(h20 only)"
        else:
            m = min(len(daily), len(base_daily))
            diff = daily[-m:] - base_daily[-m:]
            dalpha = float(diff.mean())
            t = float(dalpha / (diff.std(ddof=1) / np.sqrt(m))) if diff.std(ddof=1) else 0.0
            tag = "  ← 优于基线" if t > 2.5 else ("  ← 劣于基线" if t < -2.5 else "")
        print(f"{str(w):22s} {ic:+9.4f} {icir:+7.3f} {alpha:+12.4f} {dalpha:+9.4f} {t:+7.2f}{tag}")
        rows.append((w, ic, icir, alpha, dalpha, t))
    print("\n判定口径：Δalpha 的逐日配对 t；|t|<2.5 视为无差异（Bonferroni 量级）")
    best = max(rows[1:], key=lambda r: r[5], default=None)
    if best and best[5] > 2.5:
        print(f"**加权集成可行**：权重 {best[0]}，Δalpha={best[4]:+.4f}，t={best[5]:+.2f}")
    else:
        print("**加权集成无效**：没有任何权重显著优于 h20 单独（与等权结论一致）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
