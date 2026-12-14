import sqlite3, json
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
con.row_factory = sqlite3.Row
print("=== paper_account ===")
for r in con.execute("SELECT * FROM paper_account"):
    print(dict(r))
print("\n=== model_registry (最近 12) ===")
for r in con.execute("SELECT model_version, kind, profile, regime, status, train_end_date, trained_at, metrics_json FROM model_registry ORDER BY trained_at DESC LIMIT 12"):
    m = json.loads(r["metrics_json"] or "{}")
    print(f"{r['model_version']:24s} kind={r['kind']:10s} profile={str(r['profile']):5s} regime={str(r['regime']):8s} status={r['status']:8s} "
          f"end={r['train_end_date']} keys={sorted(m.keys())}")
print("\n=== model_registry profile 分布 ===")
for r in con.execute("SELECT COALESCE(profile,'NULL') p, kind, status, COUNT(*) n FROM model_registry GROUP BY p, kind, status"):
    print(dict(r))
print("\n=== 最新 active 模型 metrics 全文（每轨一个）===")
for r in con.execute("SELECT model_version, profile, metrics_json FROM model_registry WHERE status='active' ORDER BY trained_at DESC"):
    print("---", r["model_version"], r["profile"])
    print(json.dumps(json.loads(r["metrics_json"] or "{}"), ensure_ascii=False)[:1200])
con.close()
