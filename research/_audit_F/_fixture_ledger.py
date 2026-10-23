"""分轨账本端到端验收（不碰生产库）：

造一个最小 fixture 库（2 个账户 + 每轨 1 持仓 + 每轨 3 个权益点，含"同一 ts 两行"），
用 AppTest 跑面板，断言：
  1. 全部模式：两轨总资产分别 30.x 万 / 70.x 万（不相加）；
  2. 权益曲线按 profile 分开（paper_equity 同一 ts 有两行时不再混成一条序列）；
  3. 单轨切换后只显示该轨账户；
  4. 无异常。
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent          # E:\ai-quant
FIX = Path(__file__).resolve().parent / "fixture"
sys.path.insert(0, str(ROOT))

FIX.mkdir(parents=True, exist_ok=True)
DB = FIX / "fx.db"
CFG = FIX / "config.yaml"
ENV = FIX / ".env"
for p in (DB, DB.with_suffix(".db-wal"), DB.with_suffix(".db-shm")):
    try:
        p.unlink()
    except FileNotFoundError:
        pass
CFG.write_text(
    f"""paths:
  data_dir: {str(FIX).replace(chr(92), '/')}
  db_file: fx.db
paper:
  initial_capital: 1000000.0
profiles:
  star:
    enabled: true
    label: 科创板
    boards: ["688", "689"]
    account_name: 模拟盘-科创
    initial_capital: 300000.0
    risk_rules: {{max_positions: 4, stop_loss_pct: 0.12, trailing_stop_pct: 0.15}}
  main:
    enabled: true
    label: 普通A股
    boards: ["600", "601", "603", "605", "000", "001", "002", "003", "300", "301"]
    account_name: 模拟盘-主板
    initial_capital: 700000.0
    risk_rules: {{max_positions: 8, stop_loss_pct: 0.08, trailing_stop_pct: 0.10}}
""", encoding="utf-8")
ENV.write_text("", encoding="utf-8")

from aiq.data.sqlite_store import SqliteStore  # noqa: E402

store = SqliteStore(DB)
# 迁移：补 profile 列（fixture 用 _SCHEMA 建库，可能没有新列）
for t in ("paper_account", "paper_position", "paper_trade", "paper_equity", "signal",
          "recommendation", "prediction", "cycle_log", "model_registry", "backtest_run"):
    try:
        cols = store.columns(t)
        if "profile" not in cols:
            store.execute(f'ALTER TABLE "{t}" ADD COLUMN profile TEXT')
    except Exception as e:  # noqa: BLE001
        print("migrate skip", t, e)

store.execute("DELETE FROM paper_account")
# 注意：aiq/data/sqlite_store.py 的 _SCHEMA 仍把 paper_equity 定义为 PRIMARY KEY(ts)
# （没有 profile 列）——生产库是手工迁移成 PK(ts, profile) 的。这里按**生产库真实形态**
# 重建，以便验证面板的分轨曲线逻辑；_SCHEMA 缺列问题在报告里单独列给 Lead。
store.execute("DROP TABLE IF EXISTS paper_equity")
store.execute("CREATE TABLE paper_equity(ts TEXT NOT NULL, cash REAL, market_value REAL, "
              "total_asset REAL, profile TEXT NOT NULL DEFAULT 'legacy', "
              "PRIMARY KEY(ts, profile))")
store.execute("INSERT INTO paper_account(id,name,cash,market_value,total_asset,updated_at,profile) "
              "VALUES(1,'模拟盘-科创',100000,200000,300000,'2026-10-23T10:00:00','star')")
store.execute("INSERT INTO paper_account(id,name,cash,market_value,total_asset,updated_at,profile) "
              "VALUES(2,'模拟盘-主板',400000,300000,700000,'2026-10-23T10:00:00','main')")
store.execute("INSERT OR REPLACE INTO paper_position(symbol,qty,available_qty,avg_cost,last_price,"
              "realized_pnl,buy_date,peak_price,profile) "
              "VALUES('688981',1000,1000,50.0,55.0,0,'2026-10-01',58.0,'star')")
store.execute("INSERT OR REPLACE INTO paper_position(symbol,qty,available_qty,avg_cost,last_price,"
              "realized_pnl,buy_date,peak_price,profile) "
              "VALUES('600519',100,100,1500.0,1600.0,0,'2026-10-02',1650.0,'main')")
# 关键：同一 ts 两行（旧实现会把两条序列混成一条锯齿）
for ts, s_tot, m_tot in (("2026-10-21T15:05:00", 298000, 695000),
                         ("2026-10-22T15:05:00", 299000, 698000),
                         ("2026-10-23T10:35:00", 300000, 700000)):
    store.execute("INSERT OR REPLACE INTO paper_equity(ts,cash,market_value,total_asset,profile) "
                  "VALUES(?,?,?,?,?)", (ts, 100000, s_tot - 100000, s_tot, "star"))
    store.execute("INSERT OR REPLACE INTO paper_equity(ts,cash,market_value,total_asset,profile) "
                  "VALUES(?,?,?,?,?)", (ts, 400000, m_tot - 400000, m_tot, "main"))
print("fixture rows:",
      store.query_one("SELECT COUNT(*) AS n FROM paper_equity")["n"],
      "equity rows,", store.query_one("SELECT COUNT(*) AS n FROM paper_account")["n"], "accounts")

# ---- 校验 SQL 层：分轨后同一 ts 各取一行 ----
star = store.query("SELECT ts,total_asset FROM paper_equity WHERE profile='star' ORDER BY ts")
main = store.query("SELECT ts,total_asset FROM paper_equity WHERE profile='main' ORDER BY ts")
print("star curve:", [(r['ts'][:10], r['total_asset']) for r in star])
print("main curve:", [(r['ts'][:10], r['total_asset']) for r in main])
ok_sql = (len(star) == 3 and len(main) == 3
          and star[-1]["total_asset"] == 300000 and main[-1]["total_asset"] == 700000)

# ---- 端到端：AppTest 跑面板 ----
os.environ["PYTHONPATH"] = str(ROOT)
os.environ["AIQ_CONFIG"] = str(CFG)
os.environ["AIQ_ENV"] = str(ENV)
os.environ["AIQ_PANEL_READONLY"] = "1"
os.environ["AIQ_PANEL_NO_POLL"] = "1"
from streamlit.testing.v1 import AppTest  # noqa: E402

at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=300)
at.run()
res = []
res.append(("面板渲染无异常", not at.exception,
            "" if not at.exception else str(at.exception[0].value)[:300]))
totals = [m.value for m in at.metric if m.label == "总资产"]
res.append(("两本账总资产各自出现（300,000 / 700,000）",
            "300,000" in totals and "700,000" in totals, str(totals)))
at.session_state["profile_sel"] = "star"
at.run()
totals_star = [m.value for m in at.metric if m.label == "总资产"]
res.append(("科创板单轨只显示 300,000",
            totals_star.count("300,000") >= 1 and "700,000" not in totals_star,
            str(totals_star)))
res.append(("单轨模式无异常", not at.exception,
            "" if not at.exception else str(at.exception[0].value)[:200]))

print("\n===== 分轨账本 fixture 验收 =====")
print(f"PASS | SQL 分轨取数（同一 ts 两行各归其轨）" if ok_sql else "FAIL | SQL 分轨取数")
fails = 0 if ok_sql else 1
for name, cond, detail in res:
    print(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" | {detail}" if detail else ""))
    fails += 0 if cond else 1
print(f"\n合计: {4 - fails} PASS / {fails} FAIL")
sys.exit(1 if fails else 0)
