"""信号聚合权重校准（P1-9/P1-2.7）。

用 signal 历史 + 已实现收益计算各分量 IC 并推导权重；实现已移入
aiq.signals.calibrate（调度器月度自动任务共用同一实现）。

运行：python scripts/calibrate_weights.py [--days 90] [--apply]
--apply 时带护栏写入 app_state，聚合层自动采用（无需改 config）。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.signals.calibrate import (COMPONENTS, auto_calibrate,  # noqa: E402
                                   calibrate, clamp_weights)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--apply", action="store_true",
                        help="带护栏写入 app_state（聚合层自动采用）")
    args = parser.parse_args()
    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    if args.apply:
        res = auto_calibrate(store, cfg, days=args.days, apply=True)
    else:
        res = calibrate(store, cfg, days=args.days, label_h=int(cfg["ml"]["label_h"]))
    if res is None:
        print("信号/行情样本不足，无法校准")
        return 1
    print(f"样本: {res['n_signals']} 条信号 / {res['n_days']} 个信号日")
    print(f"{'分量':<10}{'平均IC':>10}{'建议权重':>10}{'护栏后':>10}{'当前':>10}")
    cur = {"ml_score": 0.45, "news_score": 0.30, "agent_sig": 0.25}
    clamped = res.get("weights_clamped") or clamp_weights(res["weights"])
    for c in COMPONENTS:
        print(f"{c:<10}{res['ic'][c]:>10.3f}"
              f"{res['weights'].get(c, 0):>10.3f}"
              f"{clamped.get(c, 0):>10.3f}{cur[c]:>10.3f}")
    if args.apply and res.get("weights_clamped"):
        print("已写入 app_state（聚合层自动采用）")
    elif res["weights"]:
        print("建议 config.yaml -> signals: {w_ml, w_news, w_agent}（或加 --apply 自动应用）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
