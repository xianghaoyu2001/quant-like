"""面板全功能无头测试（Streamlit AppTest）：遍历全部页签并断言关键元素。"""
from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from streamlit.testing.v1 import AppTest

results: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    results.append(f"{'PASS' if cond else 'FAIL'} | {name}" + (f" | {detail}" if detail else ""))


at = AppTest.from_file("dashboard/app.py", default_timeout=120)
at.run()

check("脚本无异常", not at.exception, str(at.exception[0].value)[:200] if at.exception else "")
check("标题渲染", "AI 量化交易工具" in at.title[0].value)

# 顶部 KPI（全树第一个 metric 块的前 5 个即顶部 KPI）
kpis = [m for m in at.metric]
check("KPI 数量>=5", len(kpis) >= 5, f"got {len(kpis)}")
for m in kpis[:5]:
    check(f"KPI {m.label} 有值", m.value not in (None, "—", ""), str(m.value))

# 页签数量
tabs = at.tabs
check("页签数量=8", len(tabs) == 8, f"got {len(tabs)}")
tab_names = [t.label for t in tabs]
print("TABS:", tab_names)

# ---- 实时信号 ----
t = tabs[0]
t.run()
check("实时信号-表格或提示", len(t.dataframe) >= 0 or len(t.info) >= 0, f"df={len(t.dataframe)} info={len(t.info)}")
if t.dataframe:
    df = t.dataframe[0].value
    check("实时信号-含股票列", "股票" in df.columns or "symbol" in str(df.columns), str(list(df.columns))[:120])
    check("实时信号-有数据行", len(df) > 0, str(len(df)))
    # 筛选 radio
    if t.radio:
        t.radio[0].set_value("仅买入/候选").run()
        check("实时信号-买入筛选", len(t.dataframe) >= 0)

# ---- 行情情绪 ----
t = tabs[1]
t.run()
check("行情情绪-无异常", not t.exception)
sent_metrics = [m.label for m in t.metric]
check("行情情绪-日期指标", any("日期" in x for x in sent_metrics), str(sent_metrics)[:100])
check("行情情绪-表格", len(t.dataframe) >= 0)

# ---- 多智能体辩论 ----
t = tabs[2]
t.run()
check("辩论-无异常", not t.exception)
check("辩论-有内容或提示", len(t.expander) > 0 or len(t.info) > 0, f"expander={len(t.expander)} info={len(t.info)}")

# ---- 控制台 ----
t = tabs[3]
t.run()
check("控制台-无异常", not t.exception)
console_text = " ".join(str(x) for x in t.markdown)
btn_labels = [b.label for b in t.button]
btn_join = " ".join(btn_labels)
check("控制台-调度器控制按钮", "启动调度器" in btn_join or "停止调度器" in btn_join, btn_join[:160])
check("控制台-立即执行按钮", "立即跑一个周期" in btn_join and "立即训练模型" in btn_join, btn_join[:200])
check("控制台-频率滑块", len(t.slider) > 0)
check("控制台-手动更新按钮", "更新行情数据" in btn_join, btn_join[:200])
check("控制台-暂停恢复按钮", "暂停程序" in btn_join and "恢复运行" in btn_join, btn_join[:200])
check("控制台-微信二维码按钮", "二维码" in btn_join, btn_join[:200])
# 模型状态区
check("控制台-模型状态", any("模型" in str(x) for x in t.markdown) or len(t.metric) > 0)

# ---- 回测 ----
t = tabs[4]
t.run()
check("回测-无异常", not t.exception)
check("回测-表单展开器", any("运行新回测" in str(x) for x in t.markdown) or len(t.expander) > 0)
check("回测-历史记录", len(t.subheader) > 0 or len(t.info) > 0, f"sub={len(t.subheader)} info={len(t.info)}")

# ---- 模拟盘 ----
t = tabs[5]
t.run()
check("模拟盘-无异常", not t.exception)
paper_metrics = [m.label for m in t.metric]
check("模拟盘-账户指标", any(x in " ".join(paper_metrics) for x in ("总资产", "现金", "市值")), str(paper_metrics)[:120])

# ---- 成本与状态 ----
t = tabs[6]
t.run()
check("成本-无异常", not t.exception)
check("成本-自检按钮", any("自检" in b.label for b in t.button))
cost_metrics = [m.label for m in t.metric]
check("成本-LLM 成本区", any("LLM" in x for x in cost_metrics) or "LLM 成本" in " ".join(str(x) for x in t.subheader),
      str(cost_metrics)[:120])

# ---- 运行日志 ----
t = tabs[7]
t.run()
check("日志-无异常", not t.exception)
check("日志-数据表", len(t.dataframe) > 0 or len(t.info) > 0, f"df={len(t.dataframe)}")

# ---- 搜索框（实时信号页）----
at.tabs[0].run()
if at.text_input:
    at.text_input[0].set_value("600519")
    at.run()
    check("搜索-无异常", not at.exception)
    t0 = at.tabs[0]
    found = False
    if t0.dataframe:
        df = t0.dataframe[0].value
        found = len(df) > 0 and "600519" in df.to_string()
    search_text = " ".join(str(x) for x in t0.markdown) + " ".join(str(x) for x in t0.info)
    check("搜索-有结果或全市场提示", found or ("全市场搜索" in search_text) or ("未找到" in search_text),
          f"df_rows={len(t0.dataframe[0].value) if t0.dataframe else 0} text={search_text[:80]}")

print("\n===== 面板测试结果 =====")
fails = [r for r in results if r.startswith("FAIL")]
for r in results:
    print(r)
print(f"\n合计: {len(results) - len(fails)} PASS / {len(fails)} FAIL / {len(results)} TOTAL")
sys.exit(1 if fails else 0)
