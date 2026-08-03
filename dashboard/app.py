"""AI 量化交易工具面板（Streamlit）。

运行：streamlit run dashboard/app.py  （便携版：aiq-dashboard.exe）
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402

st.set_page_config(page_title="AI 量化交易工具", layout="wide")

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

# schema 健康检查：旧进程（缓存旧模块）或旧库缺新表时，立即给出明确指引
try:
    _tabs = {r["name"] for r in store.query(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    _need = ["llm_cost_daily", "alert_log", "snapshot_daily_agg", "forecast_event"]
    _miss = [t for t in _need if t not in _tabs]
    if _miss:
        _nl = chr(10)
        st.error("数据库缺少新功能所需表：" + ", ".join(_miss)
                 + "。原因：面板进程使用了旧版代码（或数据库由旧版程序维护）。"
                 + _nl + "修复：1) 完全关闭本面板窗口后重新启动（streamlit run dashboard/app.py）；"
                 + _nl + "2) 若仍报错，运行 python scripts/migrate_schema.py 迁移数据库。")
except Exception as _e:  # noqa: BLE001
    st.warning("schema 检查跳过: %s" % _e)


ACTION_CN = {"buy": "买入", "sell": "卖出", "hold": "观望"}
ACTION_COLOR = {"buy": "🟢 买入", "sell": "🔴 卖出", "hold": "⚪ 观望"}

# 计算口径说明（中文标注）
CALC_NOTES = """
**各列计算口径：**
- **推荐度** = 动作（买入/卖出/观望）+ 置信度。动作由**最终分**阈值决定：≥0.65 买入、≤0.35 且（智能体判定卖出 或 持仓股新闻强利空≤-0.15）则卖出、其余观望；每周期额外把最终分最高的前 5 名（≥0.35，且非智能体观望、非 RL 强减持）标为"买入候选"。置信度 = |最终分-0.5|×2（0~1）。
- **算法分（0~100）** = LightGBM 预测的"未来 5 日前向收益"评分，在全市场做百分位排名后×100（1.0 表示预测最强）。
- **LLM分（-100~100）** = 多智能体辩论裁定（方向×确信度：买入+1、观望 0、卖出-1，乘以确信度）×100；无辩论记录时用新闻/公告情绪分（-1~1）×100；显示"—"表示该股既未进 LLM 分析池也无新闻情绪（正常每周期前 20 名+持仓都会被分析）。
- **最终分（0~1）** = 0.45×算法分(归一化) + 0.3×新闻情绪（正负都算：利好加分、利空减分） + 0.25×max(0,智能体裁定分)。
- **RL 与信号融合** = RL 建议减持 ≥5% 时否决该股买入；RL 建议增持时按增持比例放大买入预算（单只上限 15%），并展示在 RL建议 列。
- **LLM 时间因素**：解读严格按决策时刻 as-of（新闻按发布时间、日线盘中不含当日/收盘后含当日、基本面按公告日），绝不使用未来数据；新闻提示词含发布时间，可区分旧闻与新消息。
- **说明**：新闻/公告源为东财直连（EmQuoteProvider，个人网络实测可用，2026-08-01 已实测）；模型为基线，样本外 IC≈0.06（弱信号），请人工复核后下单。
"""


def _names() -> dict[str, str]:
    return {r["symbol"]: r["name"] for r in store.query("SELECT symbol, name FROM instrument")}


def _universe_search(q: str, names: dict[str, str]) -> None:
    """全市场搜索：按代码/名称查 instrument，附最近收盘价与历史最近信号。"""
    like = f"%{q}%"
    rows = store.query(
        "SELECT i.symbol, i.name, "
        "(SELECT trade_date FROM daily_bar b WHERE b.symbol=i.symbol ORDER BY trade_date DESC LIMIT 1) AS last_date, "
        "(SELECT close FROM daily_bar b WHERE b.symbol=i.symbol ORDER BY trade_date DESC LIMIT 1) AS last_close "
        "FROM instrument i WHERE i.symbol LIKE ? OR i.name LIKE ? ORDER BY i.symbol LIMIT 20",
        (like, like))
    if not rows:
        st.info(f"未找到代码或名称包含「{q}」的股票。")
        return
    out = []
    for r in rows:
        row = {"代码": r["symbol"], "名称": r["name"] or names.get(r["symbol"], ""),
               "最近交易日": r["last_date"], "最新收盘": r["last_close"]}
        # 该股历史最近一次信号（任意周期）
        sig = store.query(
            "SELECT cycle_id, final_score, action, confidence FROM signal "
            "WHERE symbol=? ORDER BY cycle_id DESC LIMIT 1", (r["symbol"],))
        if sig:
            s = sig[0]
            row["历史最近信号"] = f"{ACTION_CN.get(s['action'], s['action'])} 置信度{(s['confidence'] or 0)*100:.0f}% 分{s['final_score']:.3f}（{s['cycle_id'][-15:]}）"
        else:
            row["历史最近信号"] = "从未进入信号池"
        out.append(row)
    st.dataframe(pd.DataFrame(out), use_container_width=True)
    st.caption("全市场约 5888 只；未在最近周期信号池说明未入选算法前 20 名或持仓，可人工加自选观察。")


@st.cache_data(ttl=60)
def latest_cycle() -> str | None:
    # 按周期运行时刻排序（cycle_id 内嵌运行时间 cyc_YYYYMMDD_HHMMSS）；
    # 不能用 signal.ts：as-of 回放周期的 ts 是决策时刻（可能早于老周期），字符串排序会选出过时周期
    rows = store.query("SELECT DISTINCT cycle_id FROM signal ORDER BY cycle_id DESC LIMIT 1")
    return rows[0]["cycle_id"] if rows else None


@st.cache_data(ttl=60)
def cycle_signals(cycle_id: str) -> pd.DataFrame:
    rows = store.query(
        "SELECT symbol, ml_score, news_score, rl_weight, final_score, action, confidence, "
        "is_candidate FROM signal WHERE cycle_id=? ORDER BY final_score DESC", (cycle_id,))
    return pd.DataFrame(rows)


@st.cache_data(ttl=60)
def cycle_verdicts(cycle_id: str) -> pd.DataFrame:
    rows = store.query(
        "SELECT symbol, action, conviction, reasoning, analyst_note, researcher_note, "
        "trader_note, risk_note FROM agent_verdict WHERE cycle_id=? ORDER BY conviction DESC",
        (cycle_id,))
    return pd.DataFrame(rows)


@st.cache_data(ttl=300)
def _retrain_status() -> tuple:
    """自训练检查结果缓存 5 分钟：IC 计算要扫日线大表，每次刷新重算会卡死页面。"""
    from aiq.pipeline.auto import should_retrain
    try:
        return should_retrain(store, cfg)
    except Exception:  # noqa: BLE001
        return None, "数据不足"


def _read_task_progress(task: str) -> dict | None:
    """读后台任务进度文件（cycle/backtest/train），用于进度条/卡死检测。"""
    from aiq.pipeline.progress import read_progress
    return read_progress(cfg, task)


def _task_progress_ui(task: str, title: str, stale_s: int = 1200) -> None:
    """后台任务进度卡片：running 显示进度条+阶段+卡死警告并自动轮询刷新；
    done/error/skipped 显示结果。task: cycle/backtest/train。"""
    import time as _time
    prog = _read_task_progress(task)
    if not prog:
        return
    status = prog.get("status")
    age = _time.time() - float(prog.get("ts") or 0)
    if status != "running" and age > 600:
        return  # 终态结果只展示最近 10 分钟，避免陈旧信息常驻
    if status == "running":
        st.subheader(title)
        st.progress(min(float(prog.get("pct") or 0) / 100.0, 1.0))
        st.caption(f"{prog.get('phase', '')}：{prog.get('msg', '')}（更新于 {prog.get('ts_str', '')}）")
        if age > stale_s:
            st.warning(f"⚠ 进度已 {int(age // 60)} 分钟未更新，可能卡住（PID {prog.get('pid', '?')}）")
        elif age > 60:
            st.caption(f"最近更新 {int(age // 60)} 分钟前")
        _time.sleep(15)
        st.rerun()  # 轮询：每 15 秒刷新一次直到任务结束
    elif status == "done":
        st.success(f"{title}完成：{prog.get('msg', '')}（{prog.get('ts_str', '')}）")
    elif status == "error":
        st.error(f"{title}失败：{prog.get('error') or prog.get('msg', '')}")
    elif status == "skipped":
        st.info(f"{title}跳过：{prog.get('msg', '')}")


st.title("AI 量化交易工具")
st.caption("LightGBM 算法选股 × DeepSeek 多智能体辩论 × RL 仓位建议（仅供研究参考，人工下单）")

# 顶部 KPI 概览（一眼掌握全局，可读性）
def _overview_kpis() -> None:
    try:
        row = store.query_one("SELECT cash, market_value, total_asset FROM paper_account WHERE id=1")
        pos_n = store.query_one("SELECT COUNT(*) AS n FROM paper_position")
        cyc = store.query_one("SELECT MAX(ts) AS ts, COUNT(*) AS n FROM cycle_log")
        sig = store.query_one("SELECT COUNT(*) AS n FROM signal")
        m = store.latest_model("lgb")
        ic_txt = "-"
        if m:
            try:
                from aiq.pipeline.auto import compute_ic
                ic = compute_ic(store, m["model_version"], cfg["ml"]["label_h"])
                ic_txt = f"{ic['ic_mean']:.3f}" if ic else "样本不足"
            except Exception:  # noqa: BLE001
                pass
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("总资产", f"{row['total_asset']:,.0f}" if row else "-")
        k2.metric("持仓", f"{pos_n['n']} 只" if pos_n else "-")
        k3.metric("模型IC(近30日)", ic_txt)
        k4.metric("累计信号", f"{sig['n']:,}" if sig else "-")
        k5.metric("最近周期", (cyc["ts"] or "-")[:16] if cyc else "-")
    except Exception:  # noqa: BLE001
        pass


_overview_kpis()

# 指标中文化（回测/模型共用，可读性）
METRIC_CN = {
    "total_return": "总收益", "annual_return": "年化收益", "annual_vol": "年化波动",
    "sharpe": "夏普", "max_drawdown": "最大回撤", "max_drawdown_date": "最大回撤日",
    "win_rate": "胜率", "profit_factor": "盈亏比", "n_trades": "交易笔数",
    "benchmark_return": "基准收益", "excess_return": "超额收益",
    "ic_valid": "验证集IC", "icir_valid": "验证集ICIR", "ic_days": "IC天数",
    "auc_y_buy": "模型AUC", "mae": "模型MAE", "n_features": "特征数",
    "degenerate": "退化标记",
}
_METRIC_ORDER = ["total_return", "annual_return", "sharpe", "max_drawdown",
                 "win_rate", "profit_factor", "n_trades", "benchmark_return",
                 "excess_return", "ic_valid", "icir_valid", "auc_y_buy"]
with st.expander("📖 指标计算口径说明（推荐度 / 算法分 / LLM分 / 最终分）"):
    st.markdown(CALC_NOTES)

# 刷新策略（可读性）：默认关闭自动刷新，避免整页重载打断阅读。
# 开启时用应用级 st.rerun 轮询（不重载浏览器页面，滚动位置与输入框内容保持）；
# 手动刷新按钮与任务进度页的 3 秒轮询不受影响。
_auto_refresh = st.sidebar.checkbox("自动刷新（每 60 秒）", value=False,
                                    help="阅读时建议关闭；开启后每 60 秒应用内刷新一次（不重载页面）")
st.sidebar.button("🔄 立即刷新", help="手动刷新当前数据")

tab_sig, tab_sent, tab_debate, tab_console, tab_bt, tab_paper, tab_cost, tab_log = st.tabs(
    ["实时信号", "行情情绪", "多智能体辩论报告", "控制台", "回测", "模拟盘", "成本与状态", "运行日志"])

with tab_sig:
    cid = latest_cycle()
    if not cid:
        st.info("暂无信号（先跑一个周期：python -m aiq.cli cycle --force）")
    else:
        names = _names()
        df = cycle_signals(cid)
        vmap = {}
        vaction = {}
        verdicts = cycle_verdicts(cid)
        for _, r in verdicts.iterrows():
            vmap[r["symbol"]] = {"buy": 1.0, "hold": 0.0, "sell": -1.0}.get(r["action"], 0.0) * (r["conviction"] or 0)
            vaction[r["symbol"]] = r["action"]
        df["名称"] = df["symbol"].map(names).fillna("")
        _act = df["action"].map(ACTION_COLOR)
        _cand = (df["action"] == "buy") & (df.get("is_candidate", 0).fillna(0) == 1)
        df["推荐度"] = _act.where(~_cand, _act + "(候选)") + " " + (
            df["confidence"] * 100).round(0).astype(int).astype(str) + "%"
        df["算法分"] = (df["ml_score"] * 100).round(1)
        llm_val = (df["symbol"].map(vmap).fillna(df["news_score"].fillna(0)) * 100).round(1)
        # 区分"已分析但观望(hold)"与"未分析(—)"：hold 裁定显示"观望"而非 0，
        # 避免用户误以为 LLM 没分析（如 ML 分第一但 LLM 独立判断观望的高分股）
        no_llm = ~df["symbol"].isin(vmap) & (df["news_score"].fillna(0) == 0)
        llm_disp = llm_val.where(~no_llm, other="—")
        hold_mask = df["symbol"].map(vaction) == "hold"
        llm_disp = llm_disp.astype(object).where(~hold_mask, other="观望")
        df["LLM分"] = llm_disp
        df["最终分"] = df["final_score"].round(3)

        # RL（PPO）仓位建议：rl_weight 非零 = 建议增持/减持（结合组合再平衡目标）
        def _fmt_rl(w):
            if w is None or (isinstance(w, float) and pd.isna(w)) or w == 0:
                return "—"
            return ("+" if w > 0 else "") + f"{w * 100:.1f}%"
        df["RL建议"] = df["rl_weight"].map(_fmt_rl)
        # 持仓标注（可读性）：持仓股显示名加 📌 前缀 + 独立"持仓"列
        holdings = {r["symbol"] for r in store.query("SELECT symbol FROM paper_position")}
        df["持仓"] = df["symbol"].isin(holdings).map({True: "📌 持仓", False: ""})
        df["显示名"] = df["symbol"] + " " + df["名称"]
        df["显示名"] = df.apply(
            lambda r: ("📌 " if r["symbol"] in holdings else "") + r["显示名"], axis=1)

        # 股票搜索：先搜当前周期信号；无结果则全市场搜索（instrument + 最近行情 + 历史信号）
        q = st.text_input("🔍 搜索股票（代码或名称，如 600519 / 茅台）", "")
        if q:
            df = df[df["显示名"].str.contains(q, na=False)]
        if q and df.empty:
            with st.expander(f"「{q}」不在最近周期信号池，展开全市场搜索结果", expanded=True):
                _universe_search(q, names)
        # 快捷筛选（可读性）
        _filter = st.radio("信号筛选", ["全部", "仅买入/候选", "仅卖出", "仅观望"],
                           horizontal=True, index=0)
        if _filter == "仅买入/候选":
            df = df[df["action"] == "buy"]
        elif _filter == "仅卖出":
            df = df[df["action"] == "sell"]
        elif _filter == "仅观望":
            df = df[df["action"] == "hold"]
        show = df[["显示名", "持仓", "推荐度", "算法分", "LLM分", "RL建议", "最终分"]].rename(
            columns={"显示名": "股票"})
        st.subheader(f"最近周期 {cid}（信号 {len(df)} 条）")
        st.caption("RL建议 = PPO 仓位调整（正增持/负减持，组合再平衡视角，仅研究参考）；与算法分、LLM 裁定共同构成最终推荐依据。")
        if (df["news_score"].fillna(0) == 0).all() and not df.empty:
            st.caption("注：本周期新闻/公告情绪为空（个别公告源不可达），LLM 分来自多智能体辩论裁定。")
        st.dataframe(
            show, use_container_width=True, height=520,
            column_config={
                "最终分": st.column_config.ProgressColumn(
                    "最终分", min_value=0.0, max_value=1.0, format="%.2f"),
                "算法分": st.column_config.ProgressColumn(
                    "算法分", min_value=0.0, max_value=100.0, format="%.1f"),
                "LLM分": st.column_config.NumberColumn("LLM分", format="%.1f"),
                "RL建议": st.column_config.TextColumn("RL建议"),
            })
        buys = df[df["action"] == "buy"]
        sells = df[df["action"] == "sell"]
        c1, c2 = st.columns(2)
        c1.metric("买入/候选", len(buys))
        c2.metric("卖出", len(sells))

with tab_sent:
    """行情情绪：市场概况、资金流、涨停池、龙虎榜、数据新鲜度（第一手掌握大盘温度）。"""
    names = _names()

    def _latest_sent_date(table: str) -> str | None:
        r = store.query_one(f"SELECT MAX(trade_date) AS d FROM {table}")
        return r["d"] if r else None

    ff_date = _latest_sent_date("fund_flow_daily")
    zt_date = _latest_sent_date("limit_up_pool")
    lhb_date = _latest_sent_date("lhb_record")

    st.subheader("行情情绪（资金流 / 涨停 / 龙虎榜）")
    fc1, fc2, fc3 = st.columns(3)
    fc1.metric("资金流日期", ff_date or "无")
    fc2.metric("涨停池日期", zt_date or "无")
    fc3.metric("龙虎榜日期", lhb_date or "无")

    if ff_date:
        # 市场概况：资金净流入总量 + 净流入/流出分布
        agg = store.query_one(
            "SELECT COUNT(*) AS n, SUM(main_net) AS total_net, "
            "SUM(CASE WHEN main_net>0 THEN 1 ELSE 0 END) AS inflow_cnt "
            "FROM fund_flow_daily WHERE trade_date=?", (ff_date,))
        if agg:
            gc1, gc2, gc3 = st.columns(3)
            total_net = (agg["total_net"] or 0) / 1e8
            gc1.metric("全市场净流入", f"{total_net:+.1f} 亿")
            gc2.metric("净流入家数", f"{agg['inflow_cnt'] or 0} / {agg['n'] or 0}")
            gc3.metric("净流出家数", f"{(agg['n'] or 0) - (agg['inflow_cnt'] or 0)}")
        st.markdown("**主力净流入 TOP 15**（当日，元）")
        top_in = pd.DataFrame(store.query(
            "SELECT symbol, main_net, change_pct FROM fund_flow_daily "
            "WHERE trade_date=? ORDER BY main_net DESC LIMIT 15", (ff_date,)))
        if not top_in.empty:
            top_in["名称"] = top_in["symbol"].map(names).fillna("")
            top_in["净流入(亿)"] = (top_in["main_net"] / 1e8).round(2)
            top_in["涨跌幅%"] = top_in["change_pct"].round(2)
            st.dataframe(top_in[["symbol", "名称", "净流入(亿)", "涨跌幅%"]],
                         use_container_width=True, hide_index=True)
        st.markdown("**主力净流出 TOP 15**")
        top_out = pd.DataFrame(store.query(
            "SELECT symbol, main_net, change_pct FROM fund_flow_daily "
            "WHERE trade_date=? ORDER BY main_net ASC LIMIT 15", (ff_date,)))
        if not top_out.empty:
            top_out["名称"] = top_out["symbol"].map(names).fillna("")
            top_out["净流出(亿)"] = (-top_out["main_net"] / 1e8).round(2)
            top_out["涨跌幅%"] = top_out["change_pct"].round(2)
            st.dataframe(top_out[["symbol", "名称", "净流出(亿)", "涨跌幅%"]],
                         use_container_width=True, hide_index=True)

    if zt_date:
        st.markdown("---")
        st.markdown("**涨停板池**（当日）")
        zt = pd.DataFrame(store.query(
            "SELECT symbol, change_pct, turnover_rate, first_limit_time, last_limit_time, "
            "open_times, limit_stat, flow_amt FROM limit_up_pool WHERE trade_date=? "
            "ORDER BY CAST(SUBSTR(limit_stat,1,INSTR(limit_stat,'/')-1) AS INTEGER) DESC, "
            "flow_amt DESC", (zt_date,)))
        if not zt.empty:
            zc1, zc2, zc3 = st.columns(3)
            zc1.metric("涨停家数", len(zt))
            lianban = zt["limit_stat"].astype(str).str.split("/").str[0].astype(int)
            zc2.metric("最高连板", int(lianban.max()))
            zc3.metric("连板≥2 家数", int((lianban >= 2).sum()))
            zt["名称"] = zt["symbol"].map(names).fillna("")
            zt["连板"] = lianban
            zt["封板资金(亿)"] = (zt["flow_amt"] / 1e8).round(2)
            zt["换手%"] = zt["turnover_rate"].round(2)
            zt["首次封板"] = zt["first_limit_time"].fillna("-")
            st.dataframe(zt[["symbol", "名称", "连板", "封板资金(亿)", "换手%", "首次封板"]],
                         use_container_width=True, hide_index=True, height=320)

    if lhb_date:
        st.markdown("---")
        st.markdown("**龙虎榜**（近 7 日，净买入 TOP 15——游资/机构动向）")
        lhb = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, name, change_pct, close_price, net_buy, buy_amt, sell_amt "
            "FROM lhb_record WHERE trade_date>=date(?, '-7 day') ORDER BY net_buy DESC LIMIT 15",
            (lhb_date,)))
        if not lhb.empty:
            lhb["净买(亿)"] = (lhb["net_buy"] / 1e8).round(2)
            lhb["买入(亿)"] = (lhb["buy_amt"] / 1e8).round(2)
            lhb["涨跌幅%"] = lhb["change_pct"].round(2)
            st.dataframe(lhb[["trade_date", "symbol", "name", "净买(亿)", "买入(亿)", "涨跌幅%"]],
                         use_container_width=True, hide_index=True)

    if not (ff_date or zt_date or lhb_date):
        st.info("暂无情绪数据。调度器 15:30 数据更新会自动抓取；也可在控制台手动更新。")

with tab_debate:
    cid = latest_cycle()
    if not cid:
        st.info("暂无辩论报告")
    else:
        names = _names()
        v = cycle_verdicts(cid)
        if v.empty:
            st.info("该周期未执行多智能体辩论（可能 LLM 关闭或失败）")
        else:
            for _, r in v.iterrows():
                with st.expander(
                        f"{r['symbol']} {names.get(r['symbol'], '')} · "
                        f"{ACTION_CN.get(r['action'], r['action'])} · "
                        f"确信度 {(r['conviction'] or 0) * 100:.0f}%"):
                    if r.get("reasoning"):
                        st.markdown(f"**组合经理裁定**：{r['reasoning']}")
                    for label, key in (("金融分析师", "analyst_note"), ("研究员", "researcher_note"),
                                       ("交易员", "trader_note"), ("风控", "risk_note")):
                        txt = r.get(key) or ""
                        if txt:
                            st.markdown(f"**{label}**：{txt}")
                    if r.get("context"):
                        st.markdown("**智能体输入上下文（含新闻时间戳，LLM 不接触 ML 分）**")
                        st.code(r["context"][:2500], language=None)

with tab_console:
    import threading as _threading
    import subprocess as _subprocess
    from aiq.pipeline.auto import is_paused, set_paused, should_retrain
    from aiq.scheduler import manager as _sched

    # ---- 调度器控制 ----
    st.subheader("调度器（全自动运行）")
    data_dir = cfg["paths"]["data_dir"]
    sched_state = _sched.scheduler_status(data_dir)
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("调度器状态", sched_state)
    sc2.metric("暂停状态", "暂停中" if is_paused(store) else "运行中")
    m = store.latest_model("lgb")
    sc3.metric("当前模型", m["model_version"][-8:] if m else "无")
    sb1, sb2 = st.columns(2)
    if sched_state == "运行中":
        if sb1.button("停止调度器"):
            _sched.stop_scheduler(data_dir)
            st.success("调度器已停止")
    else:
        if sb1.button("启动调度器（后台）"):
            pid = _sched.start_scheduler(data_dir)
            st.success(f"调度器已启动（PID {pid}），日志见下方")
    with st.expander("调度器运行日志（最近 15 行）"):
        tail = _sched.scheduler_log_tail(data_dir)
        st.code(tail or "暂无日志", language=None)
    st.caption("调度器自动执行：交易时段每 N 分钟筛选+推送 / 15:05 收盘总结 / 15:30 数据更新 / IC 漂移或超 7 天自动重训")

    # ---- 模型状态 ----
    st.subheader("模型算法状态（自动进化）")
    if m:
        import json as _json
        try:
            metrics = _json.loads(m["metrics_json"] or "{}")
        except Exception:  # noqa: BLE001
            metrics = {}
        try:
            age = (pd.Timestamp.now() - pd.Timestamp(m["trained_at"])).days
        except Exception:  # noqa: BLE001
            age = None
        need, reason = _retrain_status()
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("训练时间", str(m["trained_at"])[:16])
        mc2.metric("验证AUC", f"{metrics.get('auc_y_buy', '-'):.3f}" if metrics.get("auc_y_buy") else "-")
        mc3.metric("MAE", f"{metrics.get('mae', '-'):.4f}" if metrics.get("mae") else "-")
        mc4.metric("模型年龄(天)", f"{age}" if age is not None else "-")
        st.caption(f"自训练检查：{'需要重训 - ' if need else '正常 - '}{reason}；"
                   f"触发条件：IC < {cfg['ml'].get('ic_retrain_threshold', 0.02)} 或模型超 7 天或每周日；"
                   "OOS 走前验证：python scripts/eval_oos.py")

        # ---- 算法模型实时信息（LGB + RL + 预测分布）----
        st.subheader("算法模型实时信息")
        model_dir = Path(cfg["paths"]["data_dir"]) / "models"
        # LGB 详细
        lc1, lc2, lc3 = st.columns(3)
        lc1.metric("LGB 特征数", metrics.get("n_features", "-"))
        lc2.metric("LGB 目标", "LambdaRank" if metrics.get("objective") == "lambdarank" else "回归")
        lc3.metric("训练截止", str(metrics.get("train_end_date", "-")))
        # RL (PPO) 模型：文件 glob 最新
        import glob as _glob
        ppo_zips = sorted(_glob.glob(str(model_dir / "ppo_*.zip"))) if model_dir.exists() else []
        rc1, rc2, rc3 = st.columns(3)
        if ppo_zips:
            latest_ppo = ppo_zips[-1]
            import os as _os
            import time as _time
            rc1.metric("RL 模型", _os.path.basename(latest_ppo)[-15:])
            rc2.metric("RL 训练时间", str(pd.Timestamp.fromtimestamp(_os.path.getmtime(latest_ppo)).strftime("%m-%d %H:%M")))
            rc3.metric("RL 候选数", "20")
            st.caption(f"RL 模型共 {len(ppo_zips)} 个留档；推理时加载最新。RL 随 LightGBM 每周日自动重训。")
        else:
            rc1.metric("RL 模型", "无")
            rc2.metric("RL 训练时间", "-")
            rc3.metric("RL 候选数", "-")
            st.caption("无 PPO 模型——RL 仓位建议未启用。可运行 python scripts/train_rl.py 训练。")
        # 当前周期预测区分度（防模型退化监控）
        lcid = latest_cycle()
        if lcid:
            sig = store.query(
                "SELECT count(*) AS n, count(DISTINCT ml_score) AS d FROM signal WHERE cycle_id=?",
                (lcid,))
            if sig:
                sd1, sd2 = st.columns(2)
                sd1.metric("预测样本", sig[0]["n"])
                sd2.metric("不同分数", sig[0]["d"])
                if sig[0]["n"] and sig[0]["d"] / sig[0]["n"] < 0.005:
                    st.warning("⚠ 当前模型预测区分度过低（退化风险），建议触发重训")
                else:
                    st.caption(f"预测区分度 {sig[0]['d']}/{sig[0]['n']}（>0.5% 为健康）")
        # RL 仓位建议已并入「实时信号」页签（RL建议 列），此处不再重复展示

    # ---- 立即执行 ----
    st.subheader("立即执行")
    if "task_msg" not in st.session_state:
        st.session_state.task_msg = ""
    tb1, tb2, tb3 = st.columns(3)
    if tb1.button("立即跑一个周期"):
        def _cyc():
            from aiq.pipeline.cycle import run_cycle
            try:
                r = run_cycle(force=True)
                st.session_state.task_msg = f"周期完成：{r}"
            except Exception as e:  # noqa: BLE001
                st.session_state.task_msg = f"周期失败：{e}"
        _threading.Thread(target=_cyc, daemon=True).start()
        st.info("周期已启动（约 10-20 分钟，含智能体分析；有新信号会推送微信）")
    if tb2.button("立即训练模型"):
        def _tr():
            from aiq.pipeline.train import run_training
            try:
                v = run_training()
                st.session_state.task_msg = f"训练完成：{v}"
            except Exception as e:  # noqa: BLE001
                st.session_state.task_msg = f"训练失败：{e}"
        _threading.Thread(target=_tr, daemon=True).start()
        st.info("训练已启动（约 30-60 分钟）")
    if tb3.button("运行回测"):
        def _bt():
            from aiq.pipeline.backtest import run_offline_backtest
            try:
                r = run_offline_backtest()
                st.session_state.task_msg = f"回测完成：{r.metrics}"
            except Exception as e:  # noqa: BLE001
                st.session_state.task_msg = f"回测失败：{e}"
        _threading.Thread(target=_bt, daemon=True).start()
        st.info("回测已启动（约 10-30 分钟）")
    if st.session_state.task_msg:
        st.code(st.session_state.task_msg, language=None)
    # 后台任务进度监控（按钮/调度器触发均显示；running 时每 3 秒自动刷新）
    _task_progress_ui("cycle", "周期进度")
    _task_progress_ui("train", "训练进度")
    _task_progress_ui("backtest", "回测进度")

    st.subheader("模型算法状态（自动进化）")
    if m:
        import json as _json
        try:
            metrics = _json.loads(m["metrics_json"] or "{}")
        except Exception:  # noqa: BLE001
            metrics = {}
        from datetime import datetime as _dt
        try:
            age = (pd.Timestamp.now() - pd.Timestamp(m["trained_at"])).days
        except Exception:  # noqa: BLE001
            age = None
        # 实际 IC/ICIR（与自训练触发同口径，可读性）
        ic_info = None
        try:
            from aiq.pipeline.auto import compute_ic
            ic_info = compute_ic(store, m["model_version"], cfg["ml"]["label_h"])
        except Exception:  # noqa: BLE001
            pass
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("样本外IC（近30日）",
                   f"{ic_info['ic_mean']:.3f}" if ic_info else "待样本积累",
                   delta=None)
        mc2.metric("样本外ICIR",
                   f"{ic_info['icir']:.2f}" if ic_info else "-",
                   delta=None)
        mc3.metric("验证集IC", f"{metrics.get('ic_valid', '-'):.3f}" if metrics.get("ic_valid") is not None else "-")
        mc4.metric("验证集AUC", f"{metrics.get('auc_y_buy', '-'):.3f}" if metrics.get("auc_y_buy") else "-")
        st.caption(f"模型年龄 {age} 天；自训练触发：IC < {cfg['ml'].get('ic_retrain_threshold', 0.02)} "
                   f"或 ICIR < {cfg['ml'].get('icir_retrain_threshold', 0.15)} 或超 7 天；"
                   "每周日自动重训，新模型自动生效，旧模型留档可回溯。")

    st.subheader("计算频率（推送/筛选周期）")
    import yaml
    cur_interval = int(cfg["schedule"].get("intraday_interval_minutes", 30))
    new_interval = st.slider("周期间隔（分钟）", 15, 60, cur_interval, 5,
                             help="交易时段内每 N 分钟跑一轮筛选并推送（默认 30）")
    if st.button("应用频率设置"):
        cpath = Path(cfg.get("_config_path", Path("config/config.yaml")))
        # 定位实际 config 路径
        from aiq.config import CONFIG_PATH
        with CONFIG_PATH.open(encoding="utf-8") as f:
            y = yaml.safe_load(f)
        y.setdefault("schedule", {})["intraday_interval_minutes"] = new_interval
        y["schedule"].pop("intraday_times", None)
        with CONFIG_PATH.open("w", encoding="utf-8") as f:
            yaml.safe_dump(y, f, allow_unicode=True, sort_keys=False)
        st.success(f"已写入 config.yaml：周期间隔 {new_interval} 分钟（重启调度器生效）")

    st.divider()
    st.subheader("手动更新")
    st.caption("说明：全市场增量更新较慢（数千只股票，约 10-60 分钟），已改为后台执行，可在'运行日志'查看进度；"
               "新闻/公告只更新当前候选池，较快。")
    import threading
    if "update_thread" not in st.session_state:
        st.session_state.update_thread = None
    b1, b2 = st.columns(2)
    if b1.button("更新行情数据（日线+财务，后台）"):
        if st.session_state.update_thread and st.session_state.update_thread.is_alive():
            st.warning("已有更新任务在运行，请稍候")
        else:
            def _run():
                from aiq.scheduler.jobs import daily_update
                try:
                    daily_update()
                except Exception as e:  # noqa: BLE001
                    st.session_state.update_error = str(e)
            st.session_state.update_thread = threading.Thread(target=_run, daemon=True)
            st.session_state.update_thread.start()
            st.success("后台更新已启动（全市场增量，约 10-60 分钟），请到'运行日志'查看进度")
    if st.session_state.update_thread and st.session_state.update_thread.is_alive():
        st.info("⏳ 行情更新进行中...")
    if b2.button("更新新闻/公告（当前候选池）"):
        with st.spinner("正在抓取候选池公告..."):
            from aiq.data.provider import DataProvider
            pool = [r["symbol"] for r in store.query(
                "SELECT DISTINCT symbol FROM signal ORDER BY ts DESC LIMIT 20")]
            p = DataProvider()
            n = 0
            for sym in pool:
                df = p.news(sym)
                if df is not None and not df.empty:
                    n += len(store.upsert_news(df.to_dict("records")))
        st.success(f"新闻/公告更新完成（新增 {n} 条）")

    st.divider()
    st.subheader("暂停 / 恢复")
    b3, b4 = st.columns(2)
    if b3.button("暂停程序"):
        set_paused(store, True)
        st.success("已暂停（调度器将跳过周期，进程保持运行）")
    if b4.button("恢复运行"):
        set_paused(store, False)
        st.success("已恢复")

    st.divider()
    st.subheader("微信扫码登录")
    st.caption("会话过期（errcode -14）或推送失败时，重新扫码：")
    if "qr" not in st.session_state:
        st.session_state.qr = None
    if st.button("生成登录二维码"):
        from aiq.notify.weixin_login import get_qrcode
        try:
            q, u, base = get_qrcode()
            st.session_state.qr = (q, u, base)
            import qrcode as qrlib
            img = qrlib.make(u)
            st.image(img.get_image().resize((280, 280)))
            st.caption("用微信扫一扫，扫码后点下方按钮确认")
        except Exception as e:  # noqa: BLE001
            st.error(f"获取二维码失败: {e}")
    if st.session_state.qr and st.button("我已扫码，确认登录"):
        from aiq.notify.weixin_login import check_qrcode_status, _update_env_token
        try:
            res = check_qrcode_status(st.session_state.qr[0], st.session_state.qr[2])
            if res["status"] == "confirmed":
                bt = res["credentials"].get("bot_token")
                if bt:
                    _update_env_token(bt)
                    st.success("登录成功，WEIXIN_TOKEN 已更新！")
                else:
                    st.warning("已确认但未取到 token，请重试")
                    st.code(str(res.get("raw", ""))[:300], language="json")
            else:
                st.info(f"当前状态：{res['status']}（wait/scaned 请先扫码）")
        except Exception as e:  # noqa: BLE001
            st.error(f"确认失败: {e}")

with tab_bt:
    import json
    # 回测参数表单（P2-1）
    with st.expander("运行新回测（自定义参数）", expanded=False):
        st.caption("walk-forward 模式（默认）：每个决策日使用当时已训练完成的模型，"
                   "因此模型训练日期之前的时段无信号属正常；"
                   "最近模型训练于 2026-08-01，8 月中旬前的回测窗口会显示 0 信号。")
        with st.form("bt_form"):
            c1, c2, c3, c4 = st.columns(4)
            bt_start = c1.date_input("开始日期", value=pd.Timestamp.now() - pd.Timedelta(days=400))
            bt_end = c2.date_input("结束日期", value=pd.Timestamp.now())
            bt_topk = c3.number_input("top_k", min_value=1, max_value=20, value=5)
            bt_min_score = c4.number_input("min_score（0=不过滤）", min_value=0.0,
                                           max_value=1.0, value=0.0, step=0.05)
            submitted = st.form_submit_button("运行回测（约 10-30 分钟）")
        if submitted:
            def _bt():
                from aiq.pipeline.backtest import run_offline_backtest
                try:
                    r = run_offline_backtest(
                        start=bt_start.strftime("%Y-%m-%d"),
                        end=bt_end.strftime("%Y-%m-%d"),
                        top_k=int(bt_topk),
                        min_score=float(bt_min_score) or None)
                    st.session_state.task_msg = f"回测完成：{r.metrics}"
                except Exception as e:  # noqa: BLE001
                    st.session_state.task_msg = f"回测失败：{e}"
            _threading.Thread(target=_bt, daemon=True).start()
            st.info("回测已启动（约 10-30 分钟）")
        _task_progress_ui("backtest", "回测进度")
    runs = store.query("SELECT * FROM backtest_run ORDER BY start DESC LIMIT 5")
    if not runs:
        st.info("暂无回测结果（python -m aiq.cli backtest）")
    for r in runs:
        st.subheader(f"回测 {r['run_id'][-12:]}  {r['start']} ~ {r['end']}")
        try:
            metrics = json.loads(r["metrics_json"])
        except Exception:  # noqa: BLE001
            metrics = {}
        # 指标中文化 + 关键指标排序（可读性）
        _items = [(k, v) for k, v in metrics.items() if k in METRIC_CN]
        _items.sort(key=lambda kv: (_METRIC_ORDER.index(kv[0]) if kv[0] in _METRIC_ORDER else 99,
                                    kv[0]))
        cols = st.columns(len(_items) or 1)
        for c, (k, v) in zip(cols, _items):
            if isinstance(v, float):
                c.metric(METRIC_CN[k], f"{v:.2%}" if k in (
                    "total_return", "annual_return", "max_drawdown",
                    "benchmark_return", "excess_return") else f"{v:.4f}")
            else:
                c.metric(METRIC_CN[k], v)
        # 净值曲线（含基准对比）
        try:
            curve = json.loads(r["curve_json"] or "{}")
            if curve.get("equity"):
                eq = pd.DataFrame({
                    "回测净值": pd.Series(curve["equity"]),
                    "基准": pd.Series(curve.get("bench") or []),
                })
                eq["回测净值"] = eq["回测净值"] / eq["回测净值"].iloc[0]
                if eq["基准"].notna().any():
                    eq["基准"] = eq["基准"] / eq["基准"].dropna().iloc[0]
                st.line_chart(eq, height=300)
                st.caption(f"净值曲线（初始归一化=1），共 {len(curve['dates'])} 个交易日"
                           + ("，含基准对比" if curve.get("bench") else ""))
            else:
                st.caption("（该回测无净值曲线数据，需重新运行回测生成）")
        except Exception:  # noqa: BLE001
            st.caption("（该回测无净值曲线数据，需重新运行回测生成）")
        # 成交明细与持仓曲线（P2-1）
        trades = pd.DataFrame(store.query(
            "SELECT * FROM backtest_trade WHERE run_id=?", (r["run_id"],)))
        if not trades.empty:
            with st.expander(f"成交明细（{len(trades)} 笔）"):
                st.dataframe(trades[["ts", "symbol", "side", "price", "qty", "fee", "pnl"]],
                             use_container_width=True)
        positions = pd.DataFrame(store.query(
            "SELECT * FROM backtest_position WHERE run_id=? ORDER BY ts", (r["run_id"],)))
        if not positions.empty:
            pos_pivot = positions.pivot_table(index="ts", columns="symbol",
                                              values="market_value", aggfunc="sum")
            if not pos_pivot.empty:
                st.line_chart(pos_pivot, height=220)
                st.caption("持仓市值曲线（按日）")

with tab_paper:
    row = store.query_one("SELECT * FROM paper_account WHERE id=1")
    if row:
        c1, c2, c3 = st.columns(3)
        c1.metric("总资产", f"{row['total_asset']:,.0f}")
        c2.metric("现金", f"{row['cash']:,.0f}")
        c3.metric("市值", f"{row['market_value']:,.0f}")
        st.caption("费用已计入：佣金 0.025%（最低 5 元）+ 印花税 0.05%（仅卖出）+ 过户费 0.001% + 滑点 0.1%")
        pos = pd.DataFrame(store.query("SELECT * FROM paper_position"))
        if not pos.empty:
            pos["市值"] = pos["qty"] * pos["last_price"]
            pos["浮动盈亏"] = (pos["last_price"] - pos["avg_cost"]) * pos["qty"]
            pos["盈亏%"] = (pos["last_price"] / pos["avg_cost"] - 1) * 100
            pos["峰值回撤"] = (pos["last_price"] / pos["peak_price"] - 1) * 100
            # P0-4 持仓天数（自然日近似）
            try:
                from datetime import datetime as _dt
                now_d = _dt.now().date()
                pos["持仓天数"] = pos["buy_date"].apply(
                    lambda b: (now_d - _dt.strptime(str(b)[:10], "%Y-%m-%d").date()).days
                    if b else None)
            except Exception:  # noqa: BLE001
                pos["持仓天数"] = None
            st.dataframe(pos[["symbol", "qty", "avg_cost", "last_price", "市值",
                              "浮动盈亏", "盈亏%", "峰值回撤", "持仓天数", "buy_date"]],
                         use_container_width=True)
        trades = pd.DataFrame(store.query("SELECT * FROM paper_trade ORDER BY ts DESC LIMIT 50"))
        if not trades.empty:
            st.subheader("最近成交（含手续费）")
            st.dataframe(trades[["ts", "symbol", "side", "price", "qty", "fee", "cash_after"]],
                         use_container_width=True)

        # 模拟盘净值曲线（P2-2）：paper_equity 每周期/收盘落一行（含持仓市值）
        eq = pd.DataFrame(store.query(
            "SELECT ts, cash, market_value, total_asset FROM paper_equity ORDER BY ts ASC"))
        if not eq.empty:
            eq["ts"] = pd.to_datetime(eq["ts"], errors="coerce")
            eq = eq.dropna(subset=["ts"])
            st.subheader("模拟盘净值曲线")
            st.line_chart(eq.set_index("ts")[["total_asset"]], height=280)
            init = cfg.get("paper", {}).get("initial_capital", 1000000.0)
            total_now = float(row["total_asset"])
            first_ts = eq["ts"].iloc[0]
            st.caption(f"当前总资产 {total_now:,.0f} 元（现金 {row['cash']:,.0f} + 市值 "
                       f"{row['market_value']:,.0f}）；区间收益 "
                       f"{(total_now / init - 1):+.2%}（自 {first_ts.date()} 起）")
        else:
            # 兼容旧数据：无权益历史时回退现金轨迹
            all_trades = pd.DataFrame(store.query(
                "SELECT ts, cycle_id, side, qty, price, fee, realized_pnl, cash_after "
                "FROM paper_trade ORDER BY ts ASC, rowid ASC"))
            if not all_trades.empty and row:
                ts_raw = all_trades["ts"].astype(str)
                missing = ts_raw.eq("") | ts_raw.isna()
                if missing.any():
                    cid = all_trades["cycle_id"].astype(str).str.extract(r"cyc_(\d{8})_(\d{6})")
                    repl = pd.to_datetime(cid[0] + cid[1], format="%Y%m%d%H%M%S", errors="coerce")
                    ts_raw = ts_raw.where(~missing, other=repl.astype(str).where(missing))
                all_trades["ts"] = pd.to_datetime(ts_raw, errors="coerce")
                all_trades = all_trades.dropna(subset=["ts"]).sort_values("ts")
                equity = all_trades[["ts", "cash_after"]].copy()
                equity = equity.groupby("ts", as_index=False).last()
                init_capital = cfg.get("paper", {}).get("initial_capital", 1000000.0)
                equity = pd.concat([
                    pd.DataFrame({"ts": [equity["ts"].iloc[0] - pd.Timedelta(seconds=1)],
                                   "cash_after": [init_capital]}),
                    equity,
                ], ignore_index=True)
                st.subheader("模拟盘现金曲线（含当前总资产标注）")
                st.line_chart(equity.set_index("ts")[["cash_after"]], height=280)
                st.caption(f"当前总资产 {row['total_asset']:,.0f} 元（现金 {row['cash']:,.0f} + "
                           f"市值 {row['market_value']:,.0f}）；旧数据无权益历史，曲线为现金轨迹")
    else:
        st.info("模拟盘未初始化")

with tab_cost:
    st.subheader("LLM 成本（按日累计，P1 预算熔断）")
    costs = pd.DataFrame(store.query(
        "SELECT date, model, prompt_tokens, completion_tokens, cost_rmb, calls "
        "FROM llm_cost_daily ORDER BY date DESC LIMIT 30"))
    if not costs.empty:
        budget = float(cfg.get("llm", {}).get("daily_budget_rmb", 0.0))
        today_cost = float(costs[costs["date"] == costs["date"].max()]["cost_rmb"].sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("今日 LLM 花费", f"{today_cost:.3f} 元")
        c2.metric("每日预算", f"{budget:.1f} 元" if budget > 0 else "不限")
        c3.metric("近 30 天累计", f"{costs['cost_rmb'].sum():.2f} 元")
        st.dataframe(costs, use_container_width=True)
        st.caption("超过预算后周期自动降级：跳过新闻情绪与多智能体裁定（纯 ML 运行）。")
    else:
        st.info("暂无成本记录（DeepSeek 调用后自动统计）")

    st.subheader("信号权重（自动校准，P1-2.7）")
    wrow = store.query_one("SELECT v FROM app_state WHERE k='signal_weights'")
    wdate = store.query_one("SELECT v FROM app_state WHERE k='signal_weights_date'")
    if wrow and wrow["v"]:
        try:
            import json as _json
            w = _json.loads(wrow["v"])
            st.write("生效权重：ML {:.3f} / 新闻 {:.3f} / 智能体 {:.3f}".format(
                w.get("ml_score", 0), w.get("news_score", 0), w.get("agent_sig", 0)))
            if wdate:
                st.caption(f"校准时间：{wdate['v']}")
        except Exception:  # noqa: BLE001
            pass
    else:
        st.caption("未启用自动校准（config signals.weight_calibrate_auto 或尚未运行校准任务）")

    st.subheader("模型时间线（walk-forward 回放，P0-1）")
    models = pd.DataFrame(store.query(
        "SELECT model_version, trained_at, train_end_date, metrics_json "
        "FROM model_registry WHERE kind='lgb' ORDER BY trained_at"))
    if not models.empty:
        show = models[["model_version", "trained_at", "train_end_date"]].copy()
        st.dataframe(show, use_container_width=True)
        try:
            import json as _json
            last = _json.loads(models.iloc[-1]["metrics_json"] or "{}")
            st.caption(f"最新模型：IC={last.get('ic_valid')} ICIR={last.get('icir_valid')} "
                       f"AUC={last.get('auc_y_buy')} seeds={last.get('n_seeds')} "
                       f"校准={last.get('calibrated')}")
        except Exception:  # noqa: BLE001
            pass

    st.subheader("回测记录（含 walk-forward 元信息）")
    bts = pd.DataFrame(store.query(
        "SELECT run_id, start, end, model_version, metrics_json, status "
        "FROM backtest_run ORDER BY run_id DESC LIMIT 10"))
    if not bts.empty:
        st.dataframe(bts[["run_id", "start", "end", "status"]], use_container_width=True)

    st.subheader("系统自检")
    if st.button("运行自检"):
        try:
            from aiq.common.selfcheck import check
            res = check(cfg, store)
            for e in res.get("errors", []):
                st.error(e)
            for w in res.get("warnings", []):
                st.warning(w)
            if not res.get("errors") and not res.get("warnings"):
                st.success("自检通过")
            st.json({k: v for k, v in res.items()
                     if k not in ("errors", "warnings")})
        except Exception as e:  # noqa: BLE001
            st.error(f"自检失败: {e}")

with tab_log:
    cycles = pd.DataFrame(store.query("SELECT * FROM cycle_log ORDER BY ts DESC LIMIT 50"))
    if not cycles.empty:
        st.dataframe(cycles, use_container_width=True)
    pushes = pd.DataFrame(store.query("SELECT * FROM push_log ORDER BY ts DESC LIMIT 20"))
    if not pushes.empty:
        st.subheader("推送记录")
        st.dataframe(pushes, use_container_width=True)

# 自动刷新轮询（应用级，不重载页面）：放在所有内容渲染之后，
# 滚动位置与输入框内容保持，不再打断阅读
if _auto_refresh:
    time.sleep(60)
    st.rerun()
