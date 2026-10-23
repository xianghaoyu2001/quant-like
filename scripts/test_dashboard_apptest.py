"""面板分轨版无头自测（Streamlit AppTest）。

用途：改完 `dashboard/app.py` 后跑一遍，确认 9 个页签能渲染、分轨切换不报错、
写库按钮在只读模式下被禁用。**不会写生产库**（AIQ_PANEL_READONLY=1）。

运行（必须用 venv python；cwd 任意）：
    D:\\ai-quant-data\\venv\\Scripts\\python.exe -X utf8 scripts\\test_dashboard_apptest.py

说明：本文件在 scripts/ 下，不在 pytest 的 testpaths（tests/）里，因此
`pytest tests -q` 不会收集它——避免把"起一个 Streamlit 应用"的重活塞进单元测试。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---- 环境：读生产配置；只读 + 关闭进度轮询（否则 running 任务会 sleep/rerun 卡住）----
os.environ.setdefault("PYTHONPATH", str(ROOT))
os.environ.setdefault("AIQ_CONFIG", r"E:\aiq-portable\config\config.yaml")
os.environ.setdefault("AIQ_ENV", r"E:\aiq-portable\.env")
os.environ["AIQ_PANEL_READONLY"] = "1"
os.environ["AIQ_PANEL_NO_POLL"] = "1"
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(ROOT / "dashboard" / "app.py")
results: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    results.append(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" | {detail}" if detail else ""))


def _no_exc(at: AppTest, tag: str) -> None:
    ok = not at.exception
    check(f"{tag}-无异常", ok, "" if ok else str(at.exception[0].value)[:300])


# ---------------------------------------------------------------- 首屏
at = AppTest.from_file(APP, default_timeout=300)
at.run()
_no_exc(at, "首屏")
check("标题渲染", len(at.title) == 1 and "AI 量化交易工具" in at.title[0].value,
      at.title[0].value if at.title else "no title")

TAB_LABELS = ["实时信号", "行情情绪", "智能体辩论", "控制台", "回测",
              "模拟盘（账本）", "手动交易", "成本与模型", "运行日志"]
labels = [t.label for t in at.tabs]
check("页签=9 且名称一致", labels == TAB_LABELS, str(labels))
check("顶部 KPI 存在（≥8 个 metric）", len(at.metric) >= 8, f"metrics={len(at.metric)}")
check("有数据表（≥10 个 dataframe）", len(at.dataframe) >= 10, f"dfs={len(at.dataframe)}")

radios = list(at.sidebar.radio) if hasattr(at.sidebar, "radio") else []
check("侧边栏有「轨道」单选", bool(radios), f"radios={len(radios)}")
if radios:
    opts = list(radios[0].options)
    check("轨道选项含 3 项（全部/两轨）", len(opts) == 3, str(opts))

# 只读安全：重置账本按钮必须被禁用
_reset = [b for b in at.button if "重置" in str(b.label)]
check("重置账本按钮在只读模式被禁用",
      (not _reset) or all(getattr(b, "disabled", False) for b in _reset),
      str([(b.label, getattr(b, "disabled", None)) for b in _reset][:3]))

# ------------------------------------------------------- 分轨切换（三种取值）
for key, label in (("star", "科创板"), ("main", "普通A股"), ("__all__", "全部")):
    at.session_state["profile_sel"] = key
    at.run()
    _no_exc(at, f"切轨[{label}]")
    check(f"切轨[{label}]-页签不变", len(at.tabs) == 9, f"tabs={len(at.tabs)}")
    m_labels = [m.label for m in at.metric]
    n_total = sum(1 for x in m_labels if str(x) == "总资产" or str(x).endswith(" 总资产"))
    if key != "__all__":
        # 单轨：顶部 KPI 1 组 + 账本页 1 组 = 2 个"总资产"
        check(f"切轨[{label}]-单轨两处总资产", n_total == 2, f"n={n_total}")
    else:
        # 全部：两轨并列 → 顶部 2 组 + 账本页 2 组 = 4 个"总资产"（绝不相加）
        check("全部模式-两本账各 2 处总资产（不相加）", n_total == 4, f"n={n_total}")
        check("全部模式-两轨并列（指标同时含科创板与普通A股）",
              any("科创板" in str(x) for x in m_labels)
              and any("普通A股" in str(x) for x in m_labels), str(m_labels[:10]))

# ------------------------------------------------------- 关键页签内容抽查
at.session_state["profile_sel"] = "__all__"
at.run()
subs = [s.value for s in at.subheader]
check("模型时间线小节存在", any("模型时间线" in str(x) for x in subs), str(subs[:12]))

model_df = None
for d in at.dataframe:
    try:
        v = d.value
        cols = list(v.columns)
    except Exception:  # noqa: BLE001
        continue
    if "ic_test" in cols or "metrics_source" in cols:
        model_df = v
        break
check("模型时间线含 profile/新指标列", model_df is not None,
      f"columns={list(model_df.columns) if model_df is not None else '未找到含 ic_test/metrics_source 的表'}")
if model_df is not None:
    cols = list(model_df.columns)
    check("模型时间线列齐全",
          all(c in cols for c in ("轨道", "ic_test", "icir_test", "auc_fit",
                                  "target_col", "metrics_source")), str(cols))

check("账本页账户指标存在", any("总资产" in str(m.label) for m in at.metric),
      str([m.label for m in at.metric][:10]))

log_df = None
for d in at.dataframe:
    try:
        if "cycle_id" in list(d.value.columns):
            log_df = d.value
            break
    except Exception:  # noqa: BLE001
        continue
check("周期日志表存在", log_df is not None)

# ---------------------------------------------------------------- 汇总
print("\n===== 面板（分轨版）自测结果 =====")
fails = [r for r in results if r.startswith("FAIL")]
for r in results:
    print(r)
print(f"\n合计: {len(results) - len(fails)} PASS / {len(fails)} FAIL / {len(results)} TOTAL")
sys.exit(1 if fails else 0)
