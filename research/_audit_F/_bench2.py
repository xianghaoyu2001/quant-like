"""面板首屏耗时对比（AppTest 无头）：old vs new，交替各跑 2 次取最小值。

用法: python _bench2.py <app_path> [label]
"""
import os
import sys
import time

os.environ.setdefault("PYTHONPATH", r"E:\ai-quant")
os.environ["AIQ_CONFIG"] = r"E:\aiq-portable\config\config.yaml"
os.environ["AIQ_ENV"] = r"E:\aiq-portable\.env"
os.environ["AIQ_PANEL_NO_POLL"] = "1"        # 不让进度轮询 sleep/rerun 卡住基准
os.environ["AIQ_PANEL_READONLY"] = "1"       # 基准期间禁止任何写库按钮生效
sys.path.insert(0, r"E:\ai-quant")

import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import aiq.data.sqlite_store as ss  # noqa: E402

APP = sys.argv[1]
LABEL = sys.argv[2] if len(sys.argv) > 2 else APP

_sql: list[tuple[float, str]] = []
_q = ss.SqliteStore.query          # query_one 内部调用 query，只统计 query 避免重复计数


def _wrap(fn):
    def inner(self, sql, params=()):
        t = time.perf_counter()
        try:
            return fn(self, sql, params)
        finally:
            _sql.append((time.perf_counter() - t, " ".join(str(sql).split())[:100]))
    return inner


ss.SqliteStore.query = _wrap(_q)
at = AppTest.from_file(APP, default_timeout=300)
at.run()                                    # 预热 import（不计入）

cold, warm, sql_tot, nq = [], [], [], 0
for _ in range(2):
    st.cache_data.clear()
    _sql.clear()
    t0 = time.perf_counter()
    at.run()
    cold.append(time.perf_counter() - t0)
    sql_tot.append(sum(t for t, _ in _sql))
    nq = len(_sql)
    t0 = time.perf_counter()
    at.run()
    warm.append(time.perf_counter() - t0)

exc = None
if at.exception:
    exc = str(at.exception[0].value)[:300]
print(f"[{LABEL}] cold={min(cold):.2f}s  warm={min(warm):.2f}s  SQL={min(sql_tot):.2f}s  "
      f"queries={nq}  metrics={len(at.metric)}  dfs={len(at.dataframe)}  "
      f"tabs={len(at.tabs)}  exception={bool(exc)}")
if exc:
    print("   EXC:", exc)
for t, sql in sorted(_sql, reverse=True)[:4]:
    print(f"   {t*1000:7.0f}ms  {sql}")
