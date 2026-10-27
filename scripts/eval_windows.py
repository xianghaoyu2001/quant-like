# -*- coding: utf-8 -*-
"""**分段样本外验证**：一个改动是"真的有效"还是"某段行情碰巧有利"？

## 为什么需要它

本项目所有模型比较都基于同一个 100 天测试窗。风险在于：这 100 天可能恰好对
某个改动有利。若一个改动只在 1/3 的区间有效，那它大概率是过拟合测试窗。

本脚本把评估面板按日历切成 N 段**连续**区间（默认 3 段 ≈ 各 33 天），在每段上
独立做逐日配对检验，要求：

    全部 N 段同向为正  且  全样本 |t| ≥ 2.5
    → 才判定 ACCEPT（可采纳）

只在一两段为正、或某段显著为负 → REJECT（视为测试窗偏斜）。

## 用法

    python scripts/eval_windows.py --track main \
        --models lgb_20261024_090122_main,lgb_20261024_021548_main --windows 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml.lgb_model import predict as lgb_predict  # noqa: E402
from aiq.ml.registry import resolve_model_path  # noqa: E402

def cost_rate_from_cfg(cfg: dict) -> float:
    """一次完整买卖往返成本（与 eval_ab / eval_holdout.apply_cost 同源）。

    2026-10-27 修复（审计 A3 / task-12 D3）：旧实现硬编码 COST=0.0016，
    且按 2*COST 扣（0.0032）；生产口径 cost_rate = 2*commission + stamp_tax
    + 2*slippage ≈ 0.0030（见 aiq/config_schema.py BacktestConfig 与
    eval_ab.build_panel）。现在统一从 config.backtest 推导、每期只扣一次。
    """
    bt = cfg.get("backtest") or {}
    return float(2 * float(bt.get("commission_rate", 0.00025))
                 + float(bt.get("stamp_tax_rate", 0.0005))
                 + 2 * float(bt.get("slippage", 0.001)))


def _daily_alpha(pred: np.ndarray, frame: pd.DataFrame, target: str, k: int,
                 cost: float) -> pd.Series:
    """逐日 top-K vs 当日全截面**中位数**的 alpha（扣一次往返成本）。

    2026-10-27 修复（审计 A3）：基准从"均值"改为"中位数"——均值被少数暴涨股
    主导，与 eval_holdout.topk_alpha / 生产口径不一致。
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
    from aiq.ml.eval_holdout import newey_west_t
    nw = newey_west_t(diff, 20)
    t = nw.get("t_nw")
    if t is None:
        sd = diff.std(ddof=1)
        t = float(diff.mean() / (sd / np.sqrt(len(diff)))) if sd else 0.0
    return float(diff.mean()), float(t), int(len(diff))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True, choices=["star", "main"])
    ap.add_argument("--models", required=True, help="候选,基线（逗号分隔）")
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--panel", default=None)
    ap.add_argument("--extra-factors", default=None,
                    help="逗号分隔的 extra_factors 名（如 margin_bal_ratio,margin_net）；"
                         "评估含后置因子的模型时必须传，否则该模型的列会缺失")
    a = ap.parse_args()
    k = a.k if a.k is not None else (4 if a.track == "star" else 5)
    cand, base = [m.strip() for m in a.models.split(",")][:2]

    cfg = load_config()
    cost = cost_rate_from_cfg(cfg)   # D3：从 config.backtest 推导（≈0.0030）
    data_dir = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(data_dir / cfg["paths"]["db_file"])
    panel = Path(a.panel) if a.panel else sorted(
        (data_dir / "cache").glob(f"eval_panel_{a.track}_100d*.pkl"))[-1]
    frame = joblib.load(panel)["frame"]
    target = "ret_fwd" if "ret_fwd" in frame.columns else [
        c for c in frame.columns if c.startswith("ret_fwd")][0]

    # P（2026-10-24）：**评估面板不含 `extra_factors`**——`eval_ab.py` 的面板构建
    # 只走 `compute_features`（基础管道），不走 `add_extra_factors`。所以任何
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


if __name__ == "__main__":
    raise SystemExit(main())
