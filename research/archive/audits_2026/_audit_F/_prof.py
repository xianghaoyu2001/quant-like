"""cProfile 归因：面板首屏 12s 都花在哪。"""
import cProfile
import io
import os
import pstats
import sys

os.environ.setdefault("PYTHONPATH", r"E:\ai-quant")
os.environ["AIQ_CONFIG"] = r"E:\aiq-portable\config\config.yaml"
os.environ["AIQ_ENV"] = r"E:\aiq-portable\.env"
sys.path.insert(0, r"E:\ai-quant")

import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = sys.argv[1] if len(sys.argv) > 1 else r"E:\ai-quant\dashboard\app.py"

at = AppTest.from_file(APP, default_timeout=300)
at.run()            # 预热：imports 只算一次
st.cache_data.clear()

pr = cProfile.Profile()
pr.enable()
at.run()
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(28)
out = s.getvalue()
print(out[:6000])
