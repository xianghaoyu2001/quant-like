# -*- coding: utf-8 -*-
"""重训后验证：分轨模型注册情况 + 指标 + 与旧模型的对比（只读）。"""
import json
import sqlite3

DB = r"E:\aiq-portable\data\aiq.db"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
con.text_factory = lambda b: b.decode("utf-8", "replace")


def rows(sql, params=()):
    cur = con.execute(sql, params)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


print("== 分轨模型注册情况（按 profile × regime）")
for r in rows("SELECT profile, regime, status, COUNT(*) n, MAX(trained_at) latest "
              "FROM model_registry WHERE kind='lgb' "
              "GROUP BY profile, regime, status ORDER BY profile, regime"):
    print(f"  profile={str(r['profile']):6s} regime={str(r['regime']):6s} "
          f"status={str(r['status']):8s} n={r['n']:3d} latest={str(r['latest'])[:19]}")

print("\n== 每轨最新 active 模型（含指标）")
KEYS = ("ic_valid", "icir_valid", "ic_test", "icir_test", "test_days",
        "auc_y_buy", "best_iteration", "n_features", "degenerate",
        "target_col", "label_min_group", "median_group", "objective")
for pf in ("star", "main", None):
    if pf is None:
        rs = rows("SELECT * FROM model_registry WHERE kind='lgb' AND profile IS NULL "
                  "AND (status IS NULL OR status!='retired') "
                  "ORDER BY trained_at DESC LIMIT 1")
        tag = "legacy(并集)"
    else:
        rs = rows("SELECT * FROM model_registry WHERE kind='lgb' AND profile=? "
                  "AND (status IS NULL OR status!='retired') "
                  "ORDER BY trained_at DESC LIMIT 1", (pf,))
        tag = pf
    if not rs:
        print(f"\n  [{tag}] 无 active 模型")
        continue
    r = rs[0]
    try:
        m = json.loads(r["metrics_json"] or "{}")
    except Exception:  # noqa: BLE001
        m = {}
    print(f"\n  [{tag}] {r['model_version']}  trained_at={str(r['trained_at'])[:19]} "
          f"train_end={r['train_end_date']}")
    for k in KEYS:
        if k in m:
            v = m[k]
            if isinstance(v, float):
                v = round(v, 4)
            print(f"      {k:20s} = {v}")

print("\n== 模型文件存在性")
import os
for r in rows("SELECT model_version, path, profile FROM model_registry "
              "WHERE kind='lgb' AND (status IS NULL OR status!='retired') "
              "ORDER BY trained_at DESC LIMIT 8"):
    p = r["path"] or ""
    ok = os.path.exists(p)
    print(f"  {r['model_version']:34s} profile={str(r['profile']):6s} exists={ok}")

print("\n== cloud: 预测表按 profile 的最近日期")
for r in rows("SELECT profile, COUNT(DISTINCT date) d, MIN(date) a, MAX(date) b, COUNT(*) n "
              "FROM prediction GROUP BY profile"):
    print("  ", r)

print("\n== 两本模拟盘")
for r in rows("SELECT id, profile, name, cash, market_value, total_asset FROM paper_account ORDER BY id"):
    print("  ", r)
con.close()
