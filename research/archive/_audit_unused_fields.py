# -*- coding: utf-8 -*-
"""审计：库里已有但**没有**进入特征/模型的字段（第一性原理：先榨干已有数据）。

对比三张表的列 vs 特征管线实际使用的列，列出"有数据但未入模"的候选因子。
只读。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

# 特征管线源码里出现过的列名（粗筛）
src = (Path(__file__).resolve().parent.parent / "aiq" / "features" / "pipeline.py").read_text(
    encoding="utf-8")

INTEREST = {
    "fundamental": ["roe", "revenue_yoy", "net_margin", "gross_margin", "eps",
                    "bps", "debt_ratio", "operating_cashflow", "total_revenue",
                    "net_profit", "asset_turnover", "current_ratio", "report_date",
                    "announce_date"],
    "daily_valuation": ["pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate", "market_cap",
                        "dividend_yield", "total_share", "float_share", "free_share"],
    "lhb_record": ["net_buy", "buy_amount", "sell_amount", "reason", "seat_type"],
    "fund_flow_daily": ["main_net", "super_large_net", "large_net", "medium_net",
                        "small_net", "turnover_rate", "amount", "source"],
    "daily_bar": ["limit_up", "limit_down", "suspended", "amount", "volume", "source"],
}

print("=" * 96)
print("库里已有字段 → 是否被特征管线使用 / 实际数据覆盖")
print("=" * 96)
for table, cols in INTEREST.items():
    try:
        have = {r["name"] for r in store.query(f'PRAGMA table_info("{table}")')}
    except Exception as e:  # noqa: BLE001
        print(f"\n[{table}] 读取失败: {e}")
        continue
    if not have:
        continue
    print(f"\n[{table}] 实际列: {sorted(have)}")
    for c in cols:
        if c not in have:
            continue
        used = (f'"{c}"' in src) or (f"'{c}'" in src) or (f"[{c}]" in src) or (c in src)
        # 数据覆盖
        try:
            r = store.query_one(
                f'SELECT COUNT(*) n, SUM(CASE WHEN "{c}" IS NOT NULL THEN 1 ELSE 0 END) nn '
                f'FROM {table}')
            cov = (r["nn"] or 0) / r["n"] * 100 if r["n"] else 0.0
            n = r["n"]
        except Exception as e:  # noqa: BLE001
            cov, n = -1, 0
        flag = "✅入模" if used else "❌未用"
        print(f"   {c:22s} 覆盖 {cov:6.1f}%  n={n:>9,}  {flag}")

print("\n" + "=" * 96)
print("特征管线实际产出的估值/基本面相关列")
print("=" * 96)
for key in ("pe", "pb", "ps", "roe", "revenue", "market_cap", "div", "turnover",
            "margin", "eps", "debt"):
    hits = sorted({ln.strip()[:100] for ln in src.splitlines() if key in ln.lower()})
    if hits:
        print(f"\n-- 关键字 '{key}' 命中 {len(hits)} 行（前 3）")
        for h in hits[:3]:
            print("   ", h)
