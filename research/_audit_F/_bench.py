"""面板首屏耗时基线（AppTest 无头）：cold(清缓存) + warm(留缓存) + SQL 归因。

用法: python _bench.py [app_path]
"""
import os
import sys
import time

os.environ.setdefault("PYTHONPATH", r"E:\ai-quant")
os.environ["AIQ_CONFIG"] = r"E:\aiq-portable\config\config.yaml"
os.environ["AIQ_ENV"] = r"E:\aiq-portable\.env"
sys.path.insert(0, r"E:\ai-quant")

import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import aiq.data.sqlite_store as ss  # noqa: E402

APP = sys.argv[1] if len(sys.argv) > 1 else r"E:\ai-quant\dashboard\app.py"

_sql: list[tuple[float, str]] = []
_q = ss.SqliteStore.query
_q1 = ss.SqliteStore.query_one


def _wrap(fn, name):
    def inner(self, sql, params=()):
        t = time.perf_counter()
        try:
            return fn(self, sql, params)
        finally:
            _sql.append((time.perf_counter() - t, " ".join(str(sql).split())[:110]))
    return inner


ss.SqliteStore.query = _wrap(_q, "query")
ss.SqliteStore.query_one = _wrap(_q1, "query_one")

at = AppTest.from_file(APP, default_timeout=300)

# ---- cold：清所有缓存后首跑 ----
st.cache_data.clear()
_sql.clear()
t0 = time.perf_counter()
at.run()
cold = time.perf_counter() - t0
sql_cold = sum(t for t, _ in _sql)
print(f"[cold] 首跑 {cold:.2f}s  SQL {sql_cold:.2f}s  调用 {len(_sql)} 次  exception={bool(at.exception)}")
if at.exception:
    print("  EXC:", str(at.exception[0].value)[:400])
top = sorted(_sql, reverse=True)[:6]
for t, sql in top:
    print(f"   {t*1000:7.0f}ms  {sql}")

# ---- warm：缓存命中（不点刷新时的稳态）----
runs = []
for _ in range(2):
    t0 = time.perf_counter()
    at.run()
    runs.append(time.perf_counter() - t0)
print(f"[warm] 再跑 {min(runs):.2f}s / {max(runs):.2f}s  exception={bool(at.exception)}")

# ---- 逐页（切 tab 不重跑脚本，只统计元素）----
print(f"[ui] title={len(at.title)} tabs={len(at.tabs)} metrics={len(at.metric)} "
      f"dataframes={len(at.dataframe)} buttons={len(at.button)} exceptions={len(at.exception)}")
if at.exception:
    print("  EXC:", str(at.exception[0].value)[:400])
