# -*- coding: utf-8 -*-
"""列出服务器实验网格的结果（一行一个变体）。在服务器上跑。

    python3 scripts/server_show_results.py [--dir ~/aiq-run/results]
"""
from __future__ import annotations

import argparse
import glob
import json
import os


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.expanduser("~/aiq-run/results"))
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.dir, "*.json")))
    if not files:
        print("（无结果）")
        return 0
    hdr = f"{'track':6s}{'variant':12s}{'ic_test':>9s}{'icir':>8s}{'auc_fit':>8s}" \
          f"{'days':>6s}{'feat':>6s}{'best_iter':>20s}{'min':>7s}"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for f in files:
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"  解析失败 {os.path.basename(f)}: {e}")
            continue
        m = d.get("metrics") or {}
        if d.get("error"):
            print(f"{str(d.get('track')):6s}{str(d.get('name')):12s}  ERROR {str(d['error'])[:80]}")
            continue
        ic = m.get("ic_test")
        if ic is None:
            continue
        bi = m.get("best_iteration_by_seed")
        rows.append((d.get("track"), d.get("name"), ic, m.get("icir_test"),
                     m.get("auc_fit"), m.get("test_days"), m.get("n_features"),
                     str(bi) if bi else "-", (d.get("seconds") or 0) / 60))
    for r in sorted(rows, key=lambda x: (str(x[0]), str(x[1]))):
        print(f"{str(r[0]):6s}{str(r[1]):12s}{r[2]:>9.4f}{(r[3] or 0):>8.3f}"
              f"{(r[4] or 0):>8.3f}{str(r[5]):>6s}{str(r[6]):>6s}{r[7]:>20s}{r[8]:>7.1f}")
    print(f"\n共 {len(rows)} 个有效结果 / {len(files)} 个文件")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
