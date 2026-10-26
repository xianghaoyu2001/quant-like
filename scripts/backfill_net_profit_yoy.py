# -*- coding: utf-8 -*-
"""回填 fundamental.net_profit_yoy / gross_margin（2026-10-26）。

## 问题（Codex 模型评估 P0-1）

现役主板模型含 `f_net_profit_yoy`（训练 scaler 均值 ≈10.43、标准差 ≈351，
模型实际对它做过分裂），但生产 `fundamental.net_profit_yoy` **427,640 行全为空**
→ 推理时该特征恒 NaN → 被填充成训练均值，模型拿常数当输入。
"程序正常完成"掩盖了"模型失去一项输入信息"。

`growth` 表有 239,911 行净利润同比（同样 0 行的 gross_margin 也有值），
且 `growth.pub_date` **是抓取时间**（例如 stat_date=2022-03-31 却 pub_date=2026-10-20），
不能直接当真实披露日用。

## 本脚本的口径

- 只填 `fundamental` 中**已存在且为 NULL** 的行（不新增行、不改已有值）；
- 匹配键：`(symbol, growth.stat_date) == (symbol, fundamental.report_date)`；
- **as-of 由 `fundamental.announce_date` 承担**（该列是真实披露日，已验证：
  2026-09-30 报告期 → announce_date=2026-11-30），因此不引入 `growth.pub_date`
  的时间污染；
- 同一 (symbol, report_date) 在 growth 有多行时取**均值**（重复来源的稳健合并），
  并记录冲突行数。

## 用法

    python scripts/backfill_net_profit_yoy.py            # dry-run（默认）
    python scripts/backfill_net_profit_yoy.py --apply    # 真正写库
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_MAP = (("net_profit_yoy", "net_profit_yoy"), ("gross_margin", "gross_margin"))
_QUARTERS = ("03-31", "06-30", "09-30", "12-31")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真正写库（默认 dry-run）")
    ap.add_argument("--dv", default="v1")
    a = ap.parse_args()

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])
    db = data_dir / cfg["paths"]["db_file"]
    store = SqliteStore(db)

    print(f"数据库：{db}")
    print(f"data_version：{a.dv}\n")

    # ---------- 现状 ----------
    for col, _ in _MAP:
        r = store.query_one(
            f"SELECT COUNT(*) n, COUNT({col}) k FROM fundamental WHERE data_version=?",
            (a.dv,))
        print(f"  回填前 {col:<18} {r['k']:>8}/{r['n']:<8} "
              f"({r['k'] / max(r['n'], 1) * 100:5.1f}%)")

    # ---------- 生成回填映射 ----------
    rows = store.query(
        "SELECT symbol, stat_date, AVG(net_profit_yoy) AS npy, "
        "       AVG(gross_margin) AS gm, COUNT(*) AS c "
        "FROM growth GROUP BY symbol, stat_date")
    lut: dict[tuple[str, str], tuple[float | None, float | None, int]] = {}
    for r in rows:
        npy = r["npy"]
        gm = r["gm"]
        lut[(str(r["symbol"]).zfill(6), str(r["stat_date"])[:10])] = (
            None if npy is None or not np.isfinite(npy) else float(npy),
            None if gm is None or not np.isfinite(gm) else float(gm),
            int(r["c"] or 1))
    n_conflict = sum(1 for v in lut.values() if v[2] > 1)
    print(f"\n  growth 唯一 (symbol, stat_date) 组合：{len(lut):,}"
          f"（其中多行冲突 {n_conflict:,} 个，取均值）")

    # ---------- 计算可回填量 ----------
    fund = store.query(
        "SELECT symbol, report_date, net_profit_yoy, gross_margin "
        "FROM fundamental WHERE data_version=?", (a.dv,))
    upd_npy: list[tuple[float, str, str]] = []
    upd_gm: list[tuple[float, str, str]] = []
    n_q = n_q_null = 0
    for r in fund:
        sym = str(r["symbol"]).zfill(6)
        rd = str(r["report_date"])[:10]
        if rd[5:10] not in _QUARTERS:
            continue
        n_q += 1
        if r["net_profit_yoy"] is not None and r["gross_margin"] is not None:
            continue
        n_q_null += 1
        hit = lut.get((sym, rd))
        if hit is None:
            continue
        npy, gm, _ = hit
        if r["net_profit_yoy"] is None and npy is not None:
            upd_npy.append((npy, sym, rd))
        if r["gross_margin"] is None and gm is not None:
            upd_gm.append((gm, sym, rd))

    print(f"\n  季末行 {n_q:,}（其中至少一列为空 {n_q_null:,}）")
    print(f"  可回填 net_profit_yoy：{len(upd_npy):,} 行"
          f"（占季末行 {len(upd_npy) / max(n_q, 1) * 100:.1f}%，"
          f"占空值行 {len(upd_npy) / max(n_q_null, 1) * 100:.1f}%）")
    print(f"  可回填 gross_margin  ：{len(upd_gm):,} 行")
    if upd_npy:
        v = np.array([x[0] for x in upd_npy], dtype=float)
        print(f"  net_profit_yoy 分布：n={len(v):,} mean={v.mean():.3f} "
              f"std={v.std():.2f} p1={np.percentile(v, 1):.1f} "
              f"p99={np.percentile(v, 99):.1f}")

    if not a.apply:
        print("\n[dry-run] 未写库。确认无误后加 --apply。")
        return 0

    # ---------- 备份 + 写库 ----------
    bak = db.with_suffix(db.suffix + ".bak_npy")
    shutil.copy2(db, bak)
    print(f"\n已备份：{bak}（{bak.stat().st_size / 1048576:.0f} MB）")

    conn = store.conn if hasattr(store, "conn") else None
    if conn is None:
        import sqlite3
        conn = sqlite3.connect(db)
    cur = conn.cursor()
    cur.execute("BEGIN")
    try:
        cur.executemany(
            "UPDATE fundamental SET net_profit_yoy=? "
            "WHERE symbol=? AND report_date=? AND data_version=? "
            "AND net_profit_yoy IS NULL",
            [(v, s, d, a.dv) for v, s, d in upd_npy])
        n1 = cur.rowcount
        cur.executemany(
            "UPDATE fundamental SET gross_margin=? "
            "WHERE symbol=? AND report_date=? AND data_version=? "
            "AND gross_margin IS NULL",
            [(v, s, d, a.dv) for v, s, d in upd_gm])
        n2 = cur.rowcount
        conn.commit()
        print(f"  已更新 net_profit_yoy {n1:,} 行 / gross_margin {n2:,} 行")
    except Exception as e:  # noqa: BLE001
        conn.rollback()
        print(f"  写库失败已回滚：{e}")
        return 1

    # ---------- 复核 ----------
    print("\n=== 回填后 ===")
    for col, _ in _MAP:
        r = store.query_one(
            f"SELECT COUNT(*) n, COUNT({col}) k FROM fundamental WHERE data_version=?",
            (a.dv,))
        print(f"  {col:<18} {r['k']:>8}/{r['n']:<8} "
              f"({r['k'] / max(r['n'], 1) * 100:5.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
