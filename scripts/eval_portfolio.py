# -*- coding: utf-8 -*-
"""统一组合评估入口（S2 收敛，2026-10-27）。

旧评估脚本只报"相对中位数的 alpha"且把成本从 alpha 里扣，而基准（中位数）不付
成本 → 报出的"年化"不是可交易 P&L（审计 A16 / task-12 D9）。本模块把**可交易多头
组合**口径收敛为单一实现：
  - top-K 等权；
  - 按持有期 h 调仓（非重叠抽样）；
  - 每期扣一次往返成本（cost_rate 来自 config.backtest，由 eval_model.cost_rate_from_cfg 提供）；
  - 输出净值/累计/年化/年化波动/夏普/最大回撤，供 eval_ab 与独立 CLI 共用。

历史脚本 eval_ab.py 保留 long_net_portfolio 名称（本模块 import + re-export），
保证 tests/test_eval_audit_fixes.py 的 importlib 引用不断链。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aiq.ml.eval_holdout import topk_alpha  # noqa: E402

MIN_N = 30                      # 逐日截面最小样本数（与 eval_ab.MIN_N 同口径）


def long_net_portfolio(panel: dict, pred, k: int, turnover: float = 1.0) -> dict | None:
    """按持有期 h 调仓的**多头净收益**净值/年化/夏普/MDD（审计 A16 / task-12 D9）。

    旧实现只报"相对中位数的 alpha"且把成本从 alpha 里扣，而基准（中位数）不付
    成本 → 报出的"年化"不是可交易 P&L。本函数直接在**原始收益**上构造可交易组合：
      每个决策日取 Top-K 等权、持有 h 日、每期扣一次往返成本（turnover 折算），
      按 h 抽样成非重叠期间复合净值。
    返回 {n_periods, h, total_ret, ann_ret, ann_vol, sharpe, mdd, cost_rate, turnover}。
    """
    frame = panel["frame"]
    h = int(panel.get("h") or 1)
    cr = float(panel.get("cost_rate") or 0.0)
    tk = topk_alpha(pred, frame[panel["raw_target"]].to_numpy(),
                    frame["date"].to_numpy(), k=int(k), min_n=MIN_N)
    ser = list(tk.get("topk_series") or [])
    if len(ser) < max(3, h):
        return None
    step = max(1, h)                              # 按 h 调仓 → 非重叠期间
    sel = ser[::step]
    net = np.array([float(v) - cr * float(turnover) for _d, v in sel], dtype=float)
    eq = np.cumprod(1.0 + net)
    n = len(net)
    per_year = 252.0 / step
    total = float(eq[-1] - 1.0)
    ann = float(eq[-1] ** (per_year / n) - 1.0) if (n and eq[-1] > 0) else None
    vol = float(np.std(net, ddof=1) * np.sqrt(per_year)) if n > 1 else None
    mdd = float((eq / np.maximum.accumulate(eq) - 1.0).min())
    return {"n_periods": int(n), "h": step, "total_ret": round(total, 4),
            "ann_ret": (round(ann, 4) if ann is not None else None),
            "ann_vol": (round(vol, 4) if vol else None),
            "sharpe": (round(ann / vol, 3) if (vol and ann is not None) else None),
            "mdd": round(mdd, 4), "cost_rate": cr, "turnover": float(turnover)}


def _load_panel(args) -> dict:
    """取评估面板：--panel 指定 pkl，否则用 eval_ab.build_panel 构建/复用缓存。"""
    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    if args.panel:
        return pd.read_pickle(Path(args.panel))
    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    from eval_ab import build_panel
    return build_panel(cfg, store, args.track, days=args.days, verbose=True)


def main(argv: list[str] | None = None) -> int:
    """组合评估 CLI：给定模型，输出可交易多头组合的净值/年化/夏普/MDD。

    用法::

        python scripts/eval_portfolio.py --track main --days 162 \
            --models lgb_20261027_133140_main
    """
    ap = argparse.ArgumentParser(prog="eval_portfolio.py",
                                 description="Top-K 可交易多头组合评估")
    ap.add_argument("--track", default="main", choices=["star", "main"])
    ap.add_argument("--models", required=True,
                    help="逗号分隔：路径 / models 下文件名 / registry model_version")
    ap.add_argument("--days", type=int, default=100, help="评估窗口决策日数")
    ap.add_argument("--panel", default=None, help="直接指定面板 pkl（跳过构建）")
    ap.add_argument("--k", type=int, default=None, help="Top-K（默认取面板配置）")
    ap.add_argument("--turnover", type=float, default=1.0,
                    help="每期换手比例（默认 1.0=全部换手，成本最保守）")
    ap.add_argument("--json", default=None, help="结果写入 JSON")
    a = ap.parse_args(argv)

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    specs = [s.strip() for s in a.models.split(",") if s.strip()]
    if not specs:
        raise SystemExit("--models 为空")
    panel = _load_panel(a)
    frame = panel["frame"]
    h = int(panel.get("h") or 1)
    k = int(a.k if a.k is not None else (panel.get("top_k") or 5))
    cfg = load_config()
    dd = Path(cfg["paths"]["data_dir"])
    store = SqliteStore(dd / cfg["paths"]["db_file"])
    from aiq.ml.lgb_model import predict as lgb_predict
    from eval_ab import resolve_model

    print(f"面板 {len(frame):,} 行 / {frame['date'].nunique()} 日 / h={h} / k={k} / "
          f"成本 {panel['cost_rate']:.5f} / 换手 {a.turnover:.2f}")
    print(f"{'模型':<44}{'期数':>5s}{'累计':>9s}{'年化':>9s}{'波动':>9s}{'夏普':>7s}{'MDD':>9s}")
    reports = []
    for spec in specs:
        r = resolve_model(spec, dd / "models", store)
        pred = lgb_predict(r["path"], frame)
        ln = long_net_portfolio(panel, pred, k, a.turnover)
        if ln is None:
            print(f"{r['version'][:42]:<44} 期数不足，跳过")
            continue
        def _pct(v):
            return "—" if v is None else f"{v:+.1%}"
        print(f"{r['version'][:42]:<44}{ln['n_periods']:>5d}{_pct(ln['total_ret']):>9s}"
              f"{_pct(ln['ann_ret']):>9s}{_pct(ln['ann_vol']):>9s}"
              f"{(ln['sharpe'] if ln['sharpe'] is not None else float('nan')):>7.2f}"
              f"{_pct(ln['mdd']):>9s}")
        reports.append({"model": r["version"], "long_net": ln})
    if a.json:
        Path(a.json).write_text(json.dumps({"track": a.track, "k": k, "h": h,
                                            "cost_rate": panel["cost_rate"],
                                            "reports": reports},
                                           ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        print(f"\n已写入 {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
