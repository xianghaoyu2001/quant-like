# -*- coding: utf-8 -*-
"""Preflight: data-version and config integrity (read-only)."""
from __future__ import annotations
import argparse, os, sqlite3, sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.environ.get("AIQ_CONFIG", str(ROOT / "config" / "config.yaml")))
    ap.add_argument("--db", default="")
    a = ap.parse_args()
    cfg_path = Path(a.config)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    from aiq.config_schema import validate_config
    try:
        _cfg, warns = validate_config(raw)
    except Exception as e:
        print(f"[FAIL] config validate: {e}")
        return 1
    unknown = [w for w in warns if "未知配置项" in w]
    print(f"config: {cfg_path}")
    print(f"unknown keys: {len(unknown)}")
    for w in unknown:
        print("  -", w)
    dv = (raw.get("paths") or {}).get("data_version")
    print(f"paths.data_version: {dv!r}  (effective: {dv or 'default v1'})")

    db = a.db or str(Path((raw.get("paths") or {}).get("data_dir", "")) / (raw.get("paths") or {}).get("db_file", "aiq.db"))
    if not Path(db).exists():
        print(f"[FAIL] db not found: {db}")
        return 1
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    print(f"db: {db}")
    rows = con.execute("select data_version, count(*), min(trade_date), max(trade_date) from daily_bar group by data_version order by data_version").fetchall()
    for r in rows:
        print(f"  daily_bar {r[0]}: {r[1]:,} rows, {r[2]} ~ {r[3]}")
    cross = con.execute("select count(*) from (select symbol, trade_date from daily_bar group by symbol, trade_date having count(*)>1)").fetchone()[0]
    print(f"cross-version duplicate (symbol,date) groups: {cross:,}")
    within_bad = False
    for (v,) in con.execute("select distinct data_version from daily_bar").fetchall():
        d = con.execute("select count(*) from (select symbol,trade_date from daily_bar where data_version=? group by symbol,trade_date having count(*)>1)", (v,)).fetchone()[0]
        print(f"  within-version duplicates [{v}]: {d:,}")
        within_bad = within_bad or d > 0
    # Survivorship gate: a research DB where every symbol survives to the last
    # date is not a valid investable universe.
    last = con.execute("select max(trade_date) from daily_bar where data_version='v1'").fetchone()[0]
    ended = con.execute("select count(*) from (select symbol, max(trade_date) mx from daily_bar where data_version='v1' group by symbol having mx < ?)", (last,)).fetchone()[0]
    total = con.execute("select count(distinct symbol) from daily_bar where data_version='v1'").fetchone()[0]
    print(f"survivorship: {ended}/{total} symbols ended before {last}")
    try:
        delisted_meta = con.execute("select count(*) from instrument where status != 'active' or delist_date is not null").fetchone()[0]
    except sqlite3.OperationalError:
        delisted_meta = 0
    print(f"instrument delisted metadata rows: {delisted_meta}")
    survivor_bad = delisted_meta == 0 and total > 0
    if survivor_bad:
        print("  [FAIL] instrument has no delisted rows; daily_bar is likely survivor-only; backtest alpha is biased")
    con.close()
    # v1/v2 coexistence is intentional; only missing explicit version and
    # within-version duplicates are fatal.
    bad = bool(unknown) or not dv or within_bad or survivor_bad
    print("[FAIL]" if bad else "[PASS]")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
