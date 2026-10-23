"""AI 量化交易工具面板（Streamlit）。

运行：streamlit run dashboard/app.py  （便携版：aiq-dashboard.exe）
"""

from __future__ import annotations

import json
import glob
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    import psutil  # P（2026-08-24）任务防重入检测；模块级导入确保 PyInstaller 打包收集
except ImportError:  # pragma: no cover
    psutil = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402

st.set_page_config(page_title="AI 量化交易工具", layout="wide")

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

# schema 健康检查：旧进程（缓存旧模块）或旧库缺新表时，立即给出明确指引
@st.cache_data(ttl=600)
def _schema_check() -> None:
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


_schema_check()


ACTION_CN = {"buy": "买入", "sell": "卖出", "hold": "观望"}
ACTION_COLOR = {"buy": "🟢 买入", "sell": "🔴 卖出", "hold": "⚪ 观望"}

# 计算口径说明（中文标注）
CALC_NOTES = """
**各列计算口径：**
- **推荐度** = 动作（买入/卖出/观望）+ 置信度。买入 = ML 池内排名前 K（否决制：新闻/智能体只进 reasons 与过滤链否决，不参与加权）；卖出 = 仅由风控硬规则触发（时间/成本/移动止盈/MA/事件利空）。置信度 = ML 池内分位。
- **算法分（0~100）** = LightGBM 预测的"未来 5 日前向收益"评分，在全市场做百分位排名后×100（1.0 表示预测最强）。
- **LLM分（-100~100）** = 多智能体辩论裁定（方向×确信度：买入+1、观望 0、卖出-1，乘以确信度）×100；无辩论记录时用新闻/公告情绪分（-1~1）×100；显示"—"表示该股既未进 LLM 分析池也无新闻情绪（正常每周期前 20 名+持仓都会被分析）。
- **模型** = 按当日 regime（牛/熊/震荡）自动选对应子模型（分 regime 训练，实证 OOS IC +31%），信号页展示所用模型版本。
- **LLM 时间因素**：解读严格按决策时刻 as-of（新闻按发布时间、日线盘中不含当日/收盘后含当日、基本面按公告日），绝不使用未来数据；新闻提示词含发布时间，可区分旧闻与新消息。
- **说明**：新闻/公告源为东财直连（EmQuoteProvider，个人网络实测可用，2026-08-01 已实测）；RL（PPO）经 OOS 复验无决策价值已禁用；样本外 IC≈0.07（弱信号），请人工复核后下单。
"""


def _dt_today():
    """今天日期（手动交易表单默认值）。"""
    from datetime import date as _d
    return _d.today()


def _record_manual_trade(store, side: str, symbol: str, qty: int, price: float,
                         fee: float, date: str) -> None:
    """手动交易记账（合入 paper_position + 同步模拟现金）。
    买入=累加（加权平均成本）+扣现金；卖出=减仓+已实现盈亏+回现金；清仓时峰值/买入日期
    存档（position_archive）——重买（记账还原）时恢复（P：防峰值丢失→止盈线失真）。
    P2（2026-08-06 用户要求）：总资产必须反映真实盈亏（100 万本金+赚的）——
    手动买卖同步 paper_account.cash（买入扣/卖出加），否则手动持仓市值白送/蒸发，
    总资产数字失真。隔离的是"自动交易触发"（手动买卖不进入系统信号/周期推荐），
    不是账目。"""
    import time as _t
    from aiq.common.timezone import now as _tz
    ts = _tz().isoformat()
    cid = f"manual_{_t.time():.0f}"
    sym = str(symbol).zfill(6)
    row = store.query_one("SELECT * FROM paper_position WHERE symbol=?", (sym,))
    if side == "buy":
        amt = qty * price + fee
        store.execute("UPDATE paper_account SET cash=cash-?", (round(amt, 2),))
        if row:
            old_qty = int(row["qty"])
            old_cost = float(row["avg_cost"])
            new_qty = old_qty + qty
            avg = (old_cost * old_qty + price * qty) / new_qty
            peak = max(float(row["peak_price"] or 0), price)
            store.execute(
                "UPDATE paper_position SET qty=?, available_qty=qty, avg_cost=?, "
                "last_price=?, peak_price=?, buy_date=COALESCE(buy_date,?) "
                "WHERE symbol=?", (new_qty, round(avg, 4), price, peak, date, sym))
        else:
            # P：重买恢复存档（记账还原场景——峰值/买入日期保留真实持仓期）
            arch = store.query_one(
                "SELECT peak_price, buy_date FROM position_archive WHERE symbol=?", (sym,))
            if arch and (arch["peak_price"] or arch["buy_date"]):
                peak = max(float(arch["peak_price"] or 0), price)
                bd = arch["buy_date"] or date
                store.execute(
                    "INSERT INTO paper_position(symbol, qty, available_qty, avg_cost, last_price, "
                    "realized_pnl, buy_date, peak_price) VALUES(?,?,?,?,?,0,?,?)",
                    (sym, qty, qty, price, price, bd, peak))
                store.execute("DELETE FROM position_archive WHERE symbol=?", (sym,))
            else:
                store.execute(
                    "INSERT INTO paper_position(symbol, qty, available_qty, avg_cost, last_price, "
                    "realized_pnl, buy_date, peak_price) VALUES(?,?,?,?,?,0,?,?)",
                    (sym, qty, qty, price, price, date, price))
        store.execute(
            "INSERT INTO paper_trade(ts, symbol, side, price, qty, fee, cash_after, "
            "realized_pnl, cycle_id) VALUES(?,?,?,?,?,?,?,?,?)",
            (ts, sym, side, qty, price, fee, None, None, cid))
    else:  # sell
        if not row:
            return
        old_qty = int(row["qty"])
        avg = float(row["avg_cost"])
        sell_qty = min(qty, old_qty)
        pnl = (price - avg) * sell_qty - fee
        amt = sell_qty * price - fee
        store.execute("UPDATE paper_account SET cash=cash+?", (round(amt, 2),))
        new_qty = old_qty - sell_qty
        if new_qty <= 0:
            # P：清仓前存档峰值/买入日期（供重买恢复）
            store.execute(
                "INSERT OR REPLACE INTO position_archive(symbol, peak_price, buy_date, closed_at) "
                "VALUES(?,?,?,?)",
                (sym, row.get("peak_price"), row.get("buy_date"), ts))
            store.execute("DELETE FROM paper_position WHERE symbol=?", (sym,))
        else:
            store.execute(
                "UPDATE paper_position SET qty=?, available_qty=qty, "
                "realized_pnl=realized_pnl+? WHERE symbol=?",
                (new_qty, round(pnl, 2), sym))
        store.execute(
            "INSERT INTO paper_trade(ts, symbol, side, price, qty, fee, cash_after, "
            "realized_pnl, cycle_id) VALUES(?,?,?,?,?,?,?,?,?)",
            (ts, sym, side, sell_qty, price, fee, None, round(pnl, 2), cid))


@st.cache_data(ttl=30, show_spinner=False)
def _live_prices(symbols: tuple[str, ...]) -> dict[str, float]:
    """实时价（腾讯批量行情，30 秒缓存）——面板信号/持仓实时价列。
    失败返回空 dict（列显示 None，不阻断页面）。"""
    if not symbols:
        return {}
    try:
        from aiq.data.provider import TencentProvider
        df = TencentProvider().spot(list(symbols))
        return {str(r["symbol"]).zfill(6): float(r["price"])
                for _, r in df.iterrows() if r.get("price")}
    except Exception as _e:  # noqa: BLE001
        return {}


@st.cache_data(ttl=300)
def _names() -> dict[str, str]:
    """instrument 代码→名称映射（5 分钟缓存；原每帧 3 次全表查询）。"""
    return {r["symbol"]: r["name"] for r in store.query("SELECT symbol, name FROM instrument")}


@st.cache_data(ttl=300)
def _cached_ic(model_version: str, label_h: int) -> dict | None:
    """样本外 IC/ICIR（5 分钟缓存；原顶部 KPI 与控制台各算一次，单帧最多 3 次
    全表扫 prediction + 日线大表）。"""
    from aiq.pipeline.auto import compute_ic
    try:
        return compute_ic(store, model_version, label_h)
    except Exception:  # noqa: BLE001
        return None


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
    st.dataframe(pd.DataFrame(out), width="stretch")
    st.caption("全市场约 5888 只；未在最近周期信号池说明未入选算法前 20 名或持仓，可人工加自选观察。")


@st.cache_data(ttl=60)
def latest_cycle() -> str | None:
    # 按周期运行时刻排序（cycle_id 内嵌运行时间 cyc_YYYYMMDD_HHMMSS）；
    # 不能用 signal.ts：as-of 回放周期的 ts 是决策时刻（可能早于老周期），字符串排序会选出过时周期
    # P：只认标准周期（cyc_ 前缀），排除 smoke/replay 等测试周期污染展示
    rows = store.query(
        "SELECT DISTINCT cycle_id FROM signal WHERE cycle_id LIKE 'cyc_%' "
        "ORDER BY cycle_id DESC LIMIT 1")
    return rows[0]["cycle_id"] if rows else None


@st.cache_data(ttl=60)
def cycle_signals(cycle_id: str) -> pd.DataFrame:
    rows = store.query(
        "SELECT symbol, ml_score, raw_score, news_score, final_score, "
        "action, confidence, is_candidate, reasons FROM signal WHERE cycle_id=? "
        # P（2026-08-11）：按真实模型分排序（final_score 是池内归一化——池外
        # 全 0.5 无区分——用户看到\"算法分最高没进 LLM\"的假象）
        "ORDER BY raw_score DESC", (cycle_id,))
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
    done/error/skipped 显示结果。task: cycle/backtest/train。

    P（2026-08-16 根治：进度残留 running 劫持整页）：任务崩溃不会写终态
    （train_progress 停在 running 六天的实证）——旧实现对任何 running 都
    sleep(15)+st.rerun() 无限轮询，排在后面的 tab 永远渲染不到（部署版
    回测/模拟盘/手动交易/成本/日志五页空白的根因）。现在：running 且陈旧
    （>stale_s）或任务进程已死 → 判定中断残留，只警告不轮询，页面照常渲染。"""
    import time as _time
    from aiq.scheduler.manager import pid_alive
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
        _pid = prog.get("pid")
        _alive = False
        try:
            _alive = bool(_pid) and pid_alive(int(_pid))
        except Exception:  # noqa: BLE001
            _alive = False
        if age > stale_s or not _alive:
            st.warning(f"⚠ 进度已 {int(age // 60)} 分钟未更新"
                       + ("" if _alive else "且任务进程已不在运行")
                       + "——判定为中断残留，不再轮询（页面其余部分正常渲染）。"
                       + "如需重跑请在上方重新启动任务。")
        elif age > 60:
            st.caption(f"最近更新 {int(age // 60)} 分钟前")
        if age <= stale_s and _alive:
            _time.sleep(15)
            st.rerun()  # 轮询：每 15 秒刷新一次直到任务结束（仅活跃任务）
    elif status == "done":
        st.success(f"{title}完成：{prog.get('msg', '')}（{prog.get('ts_str', '')}）")
    elif status == "error":
        st.error(f"{title}失败：{prog.get('error') or prog.get('msg', '')}")
    elif status == "skipped":
        st.info(f"{title}跳过：{prog.get('msg', '')}")


st.title("AI 量化交易工具")
st.caption("LightGBM 二分类选股（跑赢市场中位数概率排序）× DeepSeek 多智能体辩论（仅供研究参考，人工下单）")


# ---- P（2026-08-23 可读性 P0）：盈亏正负色（A 股习惯：红涨绿跌）----
def _color_signed(v: object) -> str:
    """带符号数值文本 → CSS 颜色样式；正=红 负=绿 零/非数值=无样式"""
    try:
        _x = float(str(v).replace(",", "").replace("%", "").replace("+", "").replace("⚠", ""))
    except (ValueError, TypeError):
        return ""
    if pd.isna(_x) or _x == 0:
        return ""
    return "color:#c0392b;font-weight:600" if _x > 0 else "color:#1e8449;font-weight:600"


def _style_pnl(df: pd.DataFrame, subset: list[str]) -> pd.io.formats.style.Styler:
    """对 df 的指定列施加正负色；兼容 pandas 2.1+ 的 .map 与旧版 .applymap"""
    _st = df.style
    try:
        return _st.map(_color_signed, subset=subset)
    except AttributeError:  # pandas < 2.1
        return _st.applymap(_color_signed, subset=subset)


def _parse_naive_ts(v: object) -> pd.Timestamp | None:
    """解析时间戳并去时区——P（2026-08-23 根因修复）：model_registry.trained_at 带
    '+08:00' 时区，与 naive 的 Timestamp.now() 相减抛 TypeError（被上层 except 吞掉），
    导致顶部 KPI「模型龄」一直显示 '-'。"""
    try:
        _t = pd.Timestamp(v)
        return _t.tz_localize(None) if _t.tzinfo is not None else _t
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=300, show_spinner=False)
def _kpi_data() -> dict:
    """KPI 数据（5 分钟缓存）——估值新鲜度查询扫 600 万行 daily_valuation，
    不能每帧重算（首屏曾因此 +10s）。"""
    _bar = store.query_one("SELECT MAX(trade_date) AS d FROM daily_bar")
    _val = store.query_one("SELECT MAX(trade_date) AS d FROM daily_valuation WHERE pe_ttm IS NOT NULL")
    m = store.latest_model("lgb")
    _age, _mv, _ic = None, None, None
    if m:
        try:
            _t0 = _parse_naive_ts(m["trained_at"])
            if _t0 is not None:
                _age = (pd.Timestamp.now() - _t0).days
            _mj = json.loads(m["metrics_json"] or "{}")
            _ic = _mj.get("cv", {}).get("ic_mean")
        except Exception:  # noqa: BLE001
            pass
        _mv = m["model_version"]
    else:
        # P（2026-08-23 兜底）：latest_model(regime=None) 只匹配 regime IS NULL——
        # 带 regime 注册的新模型会查不到（模型龄显示 "-"）。此处不限 regime 取
        # 最新未退役模型；再不行才回退 prediction 表的版本号。
        _m2 = store.query_one(
            "SELECT * FROM model_registry WHERE kind='lgb' "
            "AND (status IS NULL OR status!='retired') "
            "ORDER BY trained_at DESC LIMIT 1")
        if _m2:
            try:
                _t0 = _parse_naive_ts(_m2["trained_at"])
                if _t0 is not None:
                    _age = (pd.Timestamp.now() - _t0).days
                _mj = json.loads(_m2["metrics_json"] or "{}")
                _ic = _mj.get("cv", {}).get("ic_mean")
            except Exception:  # noqa: BLE001
                pass
            _mv = _m2["model_version"]
        else:
            _mv2 = store.query_one(
                "SELECT DISTINCT model_version FROM prediction ORDER BY rowid DESC LIMIT 1")
            if _mv2 and _mv2.get("model_version"):
                _mv = str(_mv2["model_version"])
                # 从版本号解析训练日期计算年龄（lgb_20260823_xxx → 2026-08-23）
                _dm = re.search(r"(20\d{6})", _mv)
                if _dm:
                    try:
                        _age = (pd.Timestamp.now().normalize()
                                - pd.Timestamp(_dm.group(1))).days
                    except Exception:  # noqa: BLE001
                        pass
    _prev = store.query_one(
        "SELECT total_asset FROM paper_equity WHERE ts<? ORDER BY ts DESC LIMIT 1",
        (pd.Timestamp.now().strftime("%Y-%m-%d"),))
    return {"bar": _bar and _bar["d"], "val": _val and _val["d"],
            "model": _mv, "model_age": _age, "model_ic": _ic,
            "prev_equity": float(_prev["total_asset"]) if _prev and _prev.get("total_asset") else None}


# ---- P3 顶部异常横幅（关键异常不用翻进控制台，打开页面第一眼可见）----
def _alert_banner() -> None:
    try:
        from aiq.pipeline.auto import is_paused as _paused
        if _paused(store):
            st.error("⏸ 程序处于**暂停**状态（调度器跳过周期）——到「控制台 → 暂停/恢复」恢复。")
        stale = store.query_one("SELECT v FROM app_state WHERE k='valuation_stale'")
        if stale and stale.get("v"):
            st.error(f"⚠ 估值数据过期：{stale['v']}（估值特征已停用旧值，请跑 scripts/fetch_valuation.py 回补）")
        _k = _kpi_data()
        if _k["model_age"] is not None and _k["model_age"] > 7:
            st.warning(f"⚠ 模型已 {_k['model_age']} 天未更新（{_k['model']}）——超过 7 天自动重训阈值，请检查训练任务。")
    except Exception:  # noqa: BLE001
        pass


_alert_banner()


# ---- P2 驾驶舱 KPI：总资产(今日盈亏) / 今日信号 / 市场状态 / 模型 / 数据新鲜度 ----
def _overview_kpis() -> None:
    try:
        row = store.query_one("SELECT cash, market_value, total_asset FROM paper_account WHERE id=1")
        pos_n = store.query_one("SELECT COUNT(*) AS n FROM paper_position WHERE qty>0")
        _k = _kpi_data()
        _init = float(cfg["paper"]["initial_capital"])
        _total = float(row["total_asset"]) if row else _init
        _day_pnl = _total - (_k["prev_equity"] if _k["prev_equity"] is not None else _init)
        # 今日信号数
        _today = pd.Timestamp.now().strftime("%Y-%m-%d")
        _sig_n = store.query_one(
            "SELECT COUNT(*) AS n FROM recommendation WHERE ts>=?", (f"{_today}T00:00:00",))
        # 市场状态
        _regime = "-"
        try:
            from aiq.signals.regime import current_regime
            _regime = current_regime(store) or "neutral"
        except Exception:  # noqa: BLE001
            pass
        _REG_CN = {"bull": "🐂 牛", "neutral": "⚪ 中性", "bear": "🐻 熊"}
        # 模型龄 + IC + 数据新鲜度（缓存数据）
        _m_txt = f"{_k['model_age']} 天" if _k["model_age"] is not None else "-"
        _m_help = (f"{_k['model']}（CV IC {_k['model_ic']:.3f}）"
                   if _k["model_ic"] is not None and _k["model"] else (_k["model"] or "-"))
        _nd = lambda d: "-" if not d else f"{(pd.Timestamp.now() - pd.Timestamp(str(d))).days} 天前"  # noqa: E731
        _bar_d, _val_d = _k["bar"], _k["val"]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("总资产（今日盈亏）", f"{_total:,.0f}",
                  f"{_day_pnl:+,.0f}", help="模拟盘总资产；delta 为今日盈亏（相对上一收盘权益）")
        k2.metric("持仓 / 今日信号", f"{pos_n['n'] if pos_n else 0} 只 · {_sig_n['n'] if _sig_n else 0} 条",
                  help="持仓数 · 今日推荐条数")
        k3.metric("市场状态", _REG_CN.get(_regime, _regime),
                  help="regime 三档：牛=放宽仓位/止盈，熊=缩仓/收紧，中性=基础档")
        k4.metric("模型龄", _m_txt, help=_m_help)
        k5.metric("数据新鲜度（日线/估值）", f"{_nd(_bar_d)} / {_nd(_val_d)}",
                  help="日线=行情库最新交易日距今；估值=pe_ttm 最新回补日距今（>21 天会触发顶部红色告警）")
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

tab_sig, tab_sent, tab_debate, tab_console, tab_bt, tab_paper, tab_manual, tab_cost, tab_log = st.tabs(
    ["实时信号", "行情情绪", "多智能体辩论报告", "控制台", "回测", "模拟盘", "手动交易", "成本与状态", "运行日志"])


class _TabSafe:
    """tab 级异常隔离（2026-08-16）：单个 tab 渲染抛异常只在自身显示错误框，
    不中断整个脚本——否则异常点之后的所有 tab 全部空白（部署版 8-15 面板
    渲染中途进程死亡时的同款症状，任何数据形状异常都不该再有能力拖死兄弟页）。"""

    def __init__(self, tab, label: str):
        self._tab, self._label = tab, label

    def __enter__(self):
        self._tab.__enter__()
        return self

    def __exit__(self, et, ev, tb):
        self._tab.__exit__(et, ev, tb)
        if et is not None and issubclass(et, Exception):
            import traceback as _tb
            _msg = "".join(_tb.format_exception(et, ev, tb, limit=3)).strip()
            st.error(f"「{self._label}」页渲染失败（其余页面不受影响）：\n```\n{_msg}\n```")
            return True   # 吞掉异常，脚本继续渲染后续 tab
        return False


with _TabSafe(tab_sig, "实时信号"):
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
        # P（2026-08-12 4B-3）：已持仓的 hold 标"持有中"（与观望区分——
        # 用户曾困惑"持仓股为何显示观望"）
        # P（2026-08-13 修复）：store.query 返回 list[dict]，非 sqlite 游标——
        # 原 `.fetchall()` 报 AttributeError（打包版面板打开实时信号页即崩）
        _held = {str(r["symbol"]) for r in store.query(
            "SELECT symbol FROM paper_position WHERE qty>0")}
        _hold_held = (df["action"] == "hold") & df["symbol"].isin(_held)
        df["推荐度"] = _act.where(~_cand, _act + "(候选)")
        df["推荐度"] = df["推荐度"].where(~_hold_held, "持有中")
        df["推荐度"] = df["推荐度"] + " " + (
            df["confidence"] * 100).round(0).astype(int).astype(str) + "%"
        df["算法分"] = (df["ml_score"] * 100).round(1)
        llm_val = (df["symbol"].map(vmap).fillna(df["news_score"].fillna(0)) * 100).round(1)
        # 区分"已分析但观望(hold)"与"未分析(—)"：hold 裁定显示"观望"而非 0，
        # 避免用户误以为 LLM 没分析（如 ML 分第一但 LLM 独立判断观望的高分股）
        no_llm = ~df["symbol"].isin(vmap) & (df["news_score"].fillna(0) == 0)
        llm_disp = llm_val.where(~no_llm, other="—")
        hold_mask = df["symbol"].map(vaction) == "hold"
        llm_disp = llm_disp.astype(object).where(~hold_mask, other="观望")
        df["LLM分"] = llm_disp.astype(str)
        # P（2026-08-05 显示修正）：买入候选的 LLM"观望"改"无异议"——低确信 hold
        # 不否决 ML 排名（新汇总规则），"观望"并排"买入"易误读为矛盾
        _buy_syms = set(df[df["action"] == "buy"]["symbol"])
        df.loc[(df["LLM分"].astype(str) == "观望") & df["symbol"].isin(_buy_syms),
               "LLM分"] = "无异议"
        df["最终分"] = df["final_score"].round(3)

        # P（2026-08-13 分 regime）：展示本周期所用模型版本（牛/熊/震荡各训一个，
        # 决策链按当日 regime 自动选）——P（2026-08-16 可读性）从列移到表头上方
        # 徽章行：每行同值的全表列是纯视觉噪音
        _mv = store.query_one(
            "SELECT model_version FROM prediction ORDER BY ts DESC LIMIT 1")
        _regime_txt = ""
        try:
            from aiq.signals.regime import current_regime as _cr
            _rg = _cr(store) or "neutral"
            _regime_txt = {"bull": "🐂 牛", "neutral": "⚪ 中性", "bear": "🐻 熊"}.get(_rg, _rg)
        except Exception:  # noqa: BLE001
            pass
        _badge = (f"`{_regime_txt}` " if _regime_txt else "") \
            + f"`模型 {(_mv['model_version'][-14:] if _mv else '—')}` `周期 {cid[-15:]}`"
        st.markdown(_badge)
        # 持仓标注（可读性）：持仓股显示名加 📌 前缀 + 独立"持仓"列
        holdings = {r["symbol"] for r in store.query("SELECT symbol FROM paper_position")}
        df["持仓"] = df["symbol"].isin(holdings).map({True: "📌 持仓", False: ""})
        # P（2026-08-05 用户要求）：不筛选——全量信号展示（含池外 hold 行），
        # 用户可用搜索/筛选器自行过滤。原 _keep 过滤池外常数行被移除。
        df["显示名"] = df["symbol"] + " " + df["名称"]
        df["显示名"] = df["显示名"].where(
            ~df["symbol"].isin(holdings), "📌 " + df["显示名"])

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
        # P（2026-08-05 用户要求）：现价列——关键行（候选/买卖/持仓）抓腾讯实时，
        # 其余行用最新快照价（全市场覆盖；全量实时抓取 URL 超长不可行）
        try:
            _key = df[(df["is_candidate"].fillna(0) == 1) | (df["action"] != "hold")
                      | (df["symbol"].isin(holdings))]
            _lp = _live_prices(tuple(_key["symbol"].unique())) if not _key.empty else {}
            _snap = {r["symbol"]: r["price"] for r in store.query(
                "SELECT symbol, price FROM realtime_snapshot "
                "WHERE ts=(SELECT MAX(ts) FROM realtime_snapshot)")}
            df["现价"] = df["symbol"].map(lambda s: _lp.get(s) or _snap.get(s))
        except Exception:
            df["现价"] = None
        # P（2026-08-05 用户要求）：卖出参考价——持仓行显示动态止盈线/成本止损线
        # （与持仓 tab/微信简报同口径：浮盈越厚线越紧，max(5%, 10%×(1-min(浮盈,40%)))）
        def _sell_ref(sym: str) -> str:
            if sym not in holdings:
                return ""
            r = store.query_one(
                "SELECT avg_cost, peak_price FROM paper_position WHERE symbol=?", (sym,))
            if not r:
                return ""
            cost = float(r["avg_cost"] or 0)
            peak = float(r["peak_price"] or cost)
            px = df.loc[df["symbol"] == sym, "现价"]
            px = float(px.iloc[0]) if len(px) and pd.notna(px.iloc[0]) else 0.0
            pnl = px / cost - 1 if cost and px else 0.0
            trail = max(0.05, 0.10 * (1 - min(max(pnl, 0.0), 0.4)))
            return f"止盈 {peak * (1 - trail):.2f} / 止损 {cost * 0.92:.2f}"
        df["卖出参考"] = df["symbol"].map(_sell_ref)
        # P（2026-08-16 可读性 P1）：主表瘦身——模型原始分/最终分/原因移入下方
        # 详情折叠区；现价附涨跌幅；列头加 tooltip 替代底部大段口径说明
        _chg = {r["symbol"]: r["change_pct"] for r in store.query(
            "SELECT symbol, change_pct FROM realtime_snapshot "
            "WHERE ts=(SELECT MAX(ts) FROM realtime_snapshot)")}
        df["涨跌%"] = df["symbol"].map(_chg)
        df["现价±%"] = df.apply(
            lambda r: "" if pd.isna(r["现价"]) or r["现价"] is None else
            (f"{r['现价']:.2f}" + (f" ({r['涨跌%']:+.1f}%)" if pd.notna(r["涨跌%"]) else "")),
            axis=1)
        df["模型原始分"] = df["raw_score"].fillna(0).round(3)
        _reasons = df["reasons"].fillna("")
        df["原因"] = _reasons.where(_reasons.astype(str) != "", other="—")
        show = df[["显示名", "持仓", "推荐度", "算法分", "LLM分", "现价±%", "卖出参考"]].rename(
            columns={"显示名": "股票"})
        # P（2026-08-23 可读性 P2）：周期标题截短——cyc_20260821_143011_a9d3d9f2 → 08-21 14:30
        _cid_m = re.match(r"cyc_(\d{8})_(\d{6})", str(cid or ""))
        _cid_disp = (f"{_cid_m.group(1)[4:6]}-{_cid_m.group(1)[6:8]} "
                     f"{_cid_m.group(2)[:2]}:{_cid_m.group(2)[2:4]}") if _cid_m else str(cid or "")
        st.subheader(f"最近周期 {_cid_disp}（信号 {len(df)} 条）")
        st.dataframe(
            show, width="stretch", height=520,
            column_config={
                # P（2026-08-23 binary 适配）：进度条刻度改为 [50,100]——
                # 二分类模型下概率集中在 95+，0~100 满格刻度完全失去区分度；
                # 50%（与中位数持平）是天然基线，从基线起条形才有信息量
                "算法分": st.column_config.ProgressColumn(
                    "算法分", min_value=50.0, max_value=100.0, format="%.1f",
                    help="模型预测'跑赢市场中位数'的概率 ×100；50% = 与中位数持平，"
                         ">60% 显著看好，>90% 强势候选（条形长度按 50~100 区间绘制）"),
                "LLM分": st.column_config.TextColumn(
                    "LLM分", help="多智能体辩论裁定（方向×确信度 ×100）；观望/无异议为文案标注；"
                                  "— 表示未进分析池或 LLM 降级/欠费（此时 BUY 不受影响，纯 ML 排名决策）"),
                "现价±%": st.column_config.TextColumn(
                    "现价", help="候选/持仓行 = 腾讯实时（30 秒缓存），其余行 = 周期快照；括号内为当日涨跌幅"),
                "卖出参考": st.column_config.TextColumn(
                    "卖出参考", help="仅持仓行：动态止盈线/成本止损线（浮盈越厚止盈越紧；跌破止损线必卖）"),
                "推荐度": st.column_config.TextColumn(
                    "推荐度", help="动作 + 跑赢概率：买入=ML 排名前 K 且概率高；卖出=风控硬规则触发；"
                                   "持有中=已持仓不加仓（百分比为跑赢市场中位数概率）"),
            })
        # 详情折叠区：完整分数与被拒原因（关注买卖决策时再展开）
        _detail = df[df["action"].isin(["buy", "sell"])].copy()
        if not _detail.empty:
            with st.expander(f"📋 买卖详情（{_detail.shape[0]} 条：完整分数与原因链）"):
                st.dataframe(
                    _detail[["显示名", "action", "算法分", "模型原始分", "最终分",
                             "LLM分", "原因"]].rename(columns={"显示名": "股票", "action": "动作"}),
                    width="stretch", hide_index=True)
        buys = df[df["action"] == "buy"]
        sells = df[df["action"] == "sell"]
        c1, c2 = st.columns(2)
        c1.metric("买入/候选", len(buys))
        c2.metric("卖出", len(sells))

with _TabSafe(tab_sent, "行情情绪"):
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
                         width="stretch", hide_index=True)
        st.markdown("**主力净流出 TOP 15**")
        top_out = pd.DataFrame(store.query(
            "SELECT symbol, main_net, change_pct FROM fund_flow_daily "
            "WHERE trade_date=? ORDER BY main_net ASC LIMIT 15", (ff_date,)))
        if not top_out.empty:
            top_out["名称"] = top_out["symbol"].map(names).fillna("")
            top_out["净流出(亿)"] = (-top_out["main_net"] / 1e8).round(2)
            top_out["涨跌幅%"] = top_out["change_pct"].round(2)
            st.dataframe(top_out[["symbol", "名称", "净流出(亿)", "涨跌幅%"]],
                         width="stretch", hide_index=True)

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
                         width="stretch", hide_index=True, height=320)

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
                         width="stretch", hide_index=True)

    if not (ff_date or zt_date or lhb_date):
        st.info("暂无情绪数据。调度器 15:30 数据更新会自动抓取；也可在控制台手动更新。")

with _TabSafe(tab_debate, "多智能体辩论报告"):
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

with _TabSafe(tab_console, "控制台"):
    from aiq.pipeline.auto import is_paused, set_paused, should_retrain
    from aiq.scheduler import manager as _sched

    _ROOT = Path(__file__).resolve().parent.parent

    def _launch(argv: list[str]) -> int:
        """后台子进程执行 CLI（P：原线程内 run_cycle/run_training 与 UI 同进程
        抢 CPU/GPU 并共享 store._lock，长任务会卡住面板查询）。
        冻结版（aiq-dashboard.exe）调用同目录 aiq.exe；开发版调 python -m aiq.cli。"""
        if getattr(sys, "frozen", False):
            exe = Path(sys.executable).resolve().parent / "aiq.exe"
            cmd, cwd = [str(exe), *argv], str(exe.parent)
        else:
            cmd, cwd = [sys.executable, "-m", "aiq.cli", *argv], str(_ROOT)
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        p = subprocess.Popen(cmd, cwd=cwd, env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return p.pid

    with st.expander('📊 调度器与模型状态', expanded=True):
        # ---- 调度器控制 ----
        st.subheader("调度器（全自动运行）")
        data_dir = cfg["paths"]["data_dir"]
        sched_state = _sched.scheduler_status(data_dir)
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("调度器状态", sched_state)
        sc2.metric("暂停状态", "暂停中" if is_paused(store) else "运行中")
        m = store.latest_model("lgb")
        sc3.metric("当前模型", m["model_version"][-8:] if m else "无")
        # P：市场状态（regime）展示——牛/中性/熊，附当日宽度
        _regime = None
        try:
            from aiq.signals.regime import current_regime
            _regime = current_regime(store)
        except Exception:  # noqa: BLE001
            pass
        _REGIME_CN = {"bull": "🐂 牛", "neutral": "⚪ 中性", "bear": "🐻 熊"}
        rc1, rc2 = st.columns(2)
        rc1.metric("市场状态", _REGIME_CN.get(_regime, "-"))
        rc2.metric("信号参数档", ("regime 覆盖" if _regime in ("bull", "bear") else "基础档"))
        # D 配置：组合熔断状态展示——峰值/净值/回撤 + 当日是否已触发减半
        cb1, cb2, cb3 = st.columns(3)
        try:
            _peak_row = store.query_one("SELECT MAX(total_asset) AS peak FROM paper_equity")
            _peak = float(_peak_row["peak"]) if _peak_row and _peak_row["peak"] else 0.0
            _last_row = store.query_one(
                "SELECT total_asset FROM paper_equity ORDER BY ts DESC LIMIT 1")
            _last = float(_last_row["total_asset"]) if _last_row else 0.0
            _dd = (_peak - _last) / _peak if _peak > 0 else 0.0
            cb1.metric("组合峰值", f"{_peak / 1e4:.1f}万" if _peak else "-")
            cb2.metric("当前净值", f"{_last / 1e4:.1f}万" if _last else "-")
            cb3.metric("峰值回撤", f"{_dd:.1%}" if _peak > 0 else "-")
        except Exception:  # noqa: BLE001
            pass
        _cb_row = store.query_one("SELECT v FROM app_state WHERE k='circuit_breaker_date'")
        _cb_date = _cb_row["v"] if _cb_row else ""
        cb4, cb5 = st.columns(2)
        cb4.metric("熔断阈值",
                   f"{float((cfg.get('risk_rules') or {}).get('circuit_breaker_drawdown', 0.10)):.0%}")
        cb5.metric("熔断状态",
                   (f"今日已减半（{_cb_date}）"
                    if _cb_date == pd.Timestamp.now().strftime("%Y-%m-%d")
                    else (f"最近触发 {_cb_date}" if _cb_date else "未触发")))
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
            # 样本外 IC/ICIR（与自训练触发同口径；缓存 5 分钟，不再单独整块重复）
            ic_info = _cached_ic(m["model_version"], cfg["ml"]["label_h"])
            ic1, ic2 = st.columns(2)
            ic1.metric("样本外IC（近30日）",
                       f"{ic_info['ic_mean']:.3f}" if ic_info else "待样本积累")
            ic2.metric("样本外ICIR", f"{ic_info['icir']:.2f}" if ic_info else "-")

            # ---- 算法模型实时信息（分 regime LGB + 预测分布）----
            st.subheader("算法模型实时信息")
            model_dir = Path(cfg["paths"]["data_dir"]) / "models"
            # 分 regime 模型：牛/熊/震荡各一个，决策链按当日 regime 选
            lc1, lc2, lc3 = st.columns(3)
            lc1.metric("LGB 特征数", metrics.get("n_features", "-"))
            lc2.metric("LGB 目标", "LambdaRank" if metrics.get("objective") == "lambdarank" else "回归")
            lc3.metric("训练截止", str(metrics.get("train_end_date", "-")))
            # P（2026-08-13 分 regime 展示）：三档子模型各自 IC——替换已禁用的 RL 卡片
            try:
                _reg_rows = store.query(
                    "SELECT regime, model_version, metrics_json FROM model_registry "
                    "WHERE kind='lgb' AND regime IS NOT NULL ORDER BY trained_at DESC")
                _seen: set[str] = set()
                _reg_ic: dict[str, float] = {}
                for _r in _reg_rows:
                    if _r["regime"] in _seen:
                        continue
                    _seen.add(_r["regime"])
                    _m = _json.loads(_r["metrics_json"] or "{}")
                    _reg_ic[_r["regime"]] = _m.get("ic_valid")
                if _reg_ic:
                    rc1, rc2, rc3 = st.columns(3)
                    rc1.metric("牛模型 IC", f"{_reg_ic.get('bull', float('nan')):.3f}" if "bull" in _reg_ic else "-")
                    rc2.metric("熊模型 IC", f"{_reg_ic.get('bear', float('nan')):.3f}" if "bear" in _reg_ic else "-")
                    rc3.metric("震荡模型 IC", f"{_reg_ic.get('neutral', float('nan')):.3f}" if "neutral" in _reg_ic else "-")
                    st.caption("分 regime 训练：牛/熊/震荡各训一个模型，决策链按当日 regime 自动选用"
                               "（实证：单模型 IC 0.068 → 分 regime 加权 0.085，+31%）。")
                else:
                    st.caption("尚无分 regime 模型（旧版单模型）。")
            except Exception:  # noqa: BLE001
                pass
            # 当前周期预测区分度（防模型退化监控）
            # P（2026-08-05）：用 raw_score（模型原始分）——原用 ml_score（池内归一化
            # 分，90%+ 池外行恒为 0.5 常数）→ 唯一值被稀释 → 误报"区分度过低"
            lcid = latest_cycle()
            if lcid:
                sig = store.query(
                    "SELECT count(*) AS n, count(DISTINCT raw_score) AS d FROM signal "
                    "WHERE cycle_id=? AND raw_score IS NOT NULL",
                    (lcid,))
                if sig:
                    sd1, sd2 = st.columns(2)
                    sd1.metric("预测样本", sig[0]["n"])
                    sd2.metric("不同分数", sig[0]["d"])
                    if sig[0]["n"] and sig[0]["d"] / sig[0]["n"] < 0.005:
                        st.warning("⚠ 当前模型预测区分度过低（退化风险），建议触发重训")
                    else:
                        st.caption(f"预测区分度 {sig[0]['d']}/{sig[0]['n']}（>0.5% 为健康）")

        # ---- 立即执行（子进程运行，不占面板进程；进度经 progress 文件回传）----
    @st.cache_data(ttl=10, show_spinner=False)
    def _task_running(kind: str) -> bool:
        """P（2026-08-24 OOM 事故修复）：检测同类任务子进程是否在跑——psutil 按
        命令行参数精确匹配（跨 session/面板重启有效，也能看到调度器拉起的任务）。
        事故背景：用户连点"跑周期"→ 2 个 cycle 子进程并发（各 ~2GB）+ 调度器
        泄漏累积 → 16GB 物理内存打爆，盘中周期 OOM 失败。
        匹配语义：cmdline 参数列表中任一参数（除 argv[0] 程序路径）== kind——
        'aiq.exe cycle --force' → ['...aiq.exe', 'cycle', '--force'] 命中 'cycle'；
        调度器 'aiq.exe run' 命中 'run'，不会误伤。"""
        if psutil is None:
            return False  # psutil 缺失 → 不锁按钮（宁可放行也不假阳性锁死）
        try:
            for _p in psutil.process_iter(["name", "cmdline"]):
                try:
                    if _p.info["name"] == "aiq.exe" and _p.info["cmdline"]:
                        if any(str(_a).lower() == kind
                               for _a in _p.info["cmdline"][1:]):
                            return True
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            return False
        except Exception:  # noqa: BLE001  枚举失败 → 不锁按钮
            return False

    st.subheader("立即执行")
    if "task_msg" not in st.session_state:
        st.session_state.task_msg = ""
    tb1, tb2, tb3 = st.columns(3)
    _cycle_busy = _task_running("cycle")
    if tb1.button("立即跑一个周期", disabled=_cycle_busy,
                  help="已有周期任务在运行，防止内存并发打爆" if _cycle_busy else None):
        pid = _launch(["cycle", "--force"])
        st.session_state.task_msg = f"周期已启动（PID {pid}，约 10-20 分钟，含智能体分析；有新信号会推送微信）"
        st.info(st.session_state.task_msg)
    if _cycle_busy:
        tb1.caption("⏳ 周期运行中…")
    _train_busy = _task_running("train")
    if tb2.button("立即训练模型", disabled=_train_busy,
                  help="已有训练任务在运行" if _train_busy else None):
        pid = _launch(["train"])
        st.session_state.task_msg = f"训练已启动（PID {pid}，约 30-60 分钟；LGB GPU + PPO GPU）"
        st.info(st.session_state.task_msg)
    if _train_busy:
        tb2.caption("⏳ 训练运行中…")
    _bt_busy = _task_running("backtest")
    if tb3.button("运行回测", disabled=_bt_busy,
                  help="已有回测任务在运行" if _bt_busy else None):
        pid = _launch(["backtest"])
        st.session_state.task_msg = f"回测已启动（PID {pid}，约 10-30 分钟）"
        st.info(st.session_state.task_msg)
    if _bt_busy:
        tb3.caption("⏳ 回测运行中…")
    if st.session_state.task_msg:
        st.code(st.session_state.task_msg, language=None)
    # 后台任务进度监控（按钮/调度器触发均显示；running 时每 3 秒自动刷新）
    _task_progress_ui("cycle", "周期进度")
    _task_progress_ui("train", "训练进度")
    _task_progress_ui("backtest", "回测进度")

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

    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    b1, b2 = st.columns(2)
    if b1.button("更新行情数据（日线+财务，后台）"):
        if st.session_state.get("update_pid") and _pid_alive(st.session_state["update_pid"]):
            st.warning("已有更新任务在运行，请稍候")
        else:
            pid = _launch(["fetch"])
            st.session_state.update_pid = pid
            st.success(f"后台更新已启动（PID {pid}，全市场增量，约 10-60 分钟），请到'运行日志'查看进度")
    if st.session_state.get("update_pid") and _pid_alive(st.session_state["update_pid"]):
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

with _TabSafe(tab_bt, "回测"):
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
            args = ["backtest", "--start", bt_start.strftime("%Y-%m-%d"),
                    "--end", bt_end.strftime("%Y-%m-%d"), "--top-k", str(int(bt_topk))]
            if bt_min_score:
                args += ["--min-score", str(float(bt_min_score))]
            pid = _launch(args)
            st.info(f"回测已启动（PID {pid}，约 10-30 分钟）")
        _task_progress_ui("backtest", "回测进度")
    runs = store.query("SELECT * FROM backtest_run ORDER BY start DESC LIMIT 5")
    if not runs:
        st.info("暂无回测结果（python -m aiq.cli backtest）")
    # P（2026-08-16 可读性 P4）：历史回测折叠为条目（默认只展开最新一次），
    # 标题直接带总收益/区间——扫一眼可比；成交明细改 toggle（expander 不能嵌套）
    for _ri, r in enumerate(runs):
        try:
            _met = json.loads(r["metrics_json"])
        except Exception:  # noqa: BLE001
            _met = {}
        _tr = _met.get("total_return")
        _title = (f"{'🟢' if isinstance(_tr, float) and _tr > 0 else '🔴' if isinstance(_tr, float) else '⚪'} "
                  f"{r['start']} ~ {r['end']}"
                  + (f" · 总收益 {float(_tr):+.1%}" if isinstance(_tr, float) else "")
                  + (f" · 夏普 {float(_met['sharpe']):.2f}" if _met.get("sharpe") is not None else "")
                  + f" · {r['run_id'][-8:]}")
        with st.expander(_title, expanded=(_ri == 0)):
            _mv = str(r.get("model_version") or "")
            _wf_on = True
            try:
                _meta = json.loads(_mv)
                _wf_on = bool(_meta.get("walk_forward", True))
            except Exception:  # noqa: BLE001
                _wf_on = False  # 旧版纯模型串 = 单模型样本内
            if not _wf_on:
                st.warning("⚠ 单模型样本内模式（walk_forward=false 或旧版记录）：收益/夏普显著虚高，"
                           "仅供功能验证，不可作为策略评估依据。")
            # 指标中文化 + 关键指标排序（可读性）
            _items = [(k, v) for k, v in _met.items() if k in METRIC_CN]
            _items.sort(key=lambda kv: (_METRIC_ORDER.index(kv[0]) if kv[0] in _METRIC_ORDER else 99,
                                        kv[0]))
            cols = st.columns(min(len(_items), 6) or 1)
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
                    _base = eq["回测净值"].iloc[0]
                    if _base and _base > 0:
                        eq["回测净值"] = eq["回测净值"] / _base
                    if eq["基准"].notna().any():
                        _bb = eq["基准"].dropna().iloc[0]
                        if _bb and _bb > 0:
                            eq["基准"] = eq["基准"] / _bb
                    st.line_chart(eq, height=300)
                    st.caption(f"净值曲线（初始归一化=1），共 {len(curve['dates'])} 个交易日"
                               + ("，含基准对比" if curve.get("bench") else ""))
                else:
                    st.caption("（该回测无净值曲线数据，需重新运行回测生成）")
            except Exception:  # noqa: BLE001
                st.caption("（该回测无净值曲线数据，需重新运行回测生成）")
            # 成交明细与持仓曲线（toggle 展示——expander 不可嵌套）
            trades = pd.DataFrame(store.query(
                "SELECT * FROM backtest_trade WHERE run_id=?", (r["run_id"],)))
            if not trades.empty and st.toggle(f"成交明细（{len(trades)} 笔）", key=f"tk_{r['run_id']}"):
                st.dataframe(trades[["ts", "symbol", "side", "price", "qty", "fee", "pnl"]],
                             width="stretch")
            positions = pd.DataFrame(store.query(
                "SELECT * FROM backtest_position WHERE run_id=? ORDER BY ts", (r["run_id"],)))
            if not positions.empty:
                pos_pivot = positions.pivot_table(index="ts", columns="symbol",
                                                  values="market_value", aggfunc="sum")
                if not pos_pivot.empty and st.toggle("持仓市值曲线", key=f"pk_{r['run_id']}"):
                    st.line_chart(pos_pivot, height=220)

with _TabSafe(tab_paper, "模拟盘"):
    row = store.query_one("SELECT * FROM paper_account WHERE id=1")
    if row:
        c1, c2, c3 = st.columns(3)
        c1.metric("总资产", f"{row['total_asset']:,.0f}")
        c2.metric("现金", f"{row['cash']:,.0f}")
        c3.metric("市值", f"{row['market_value']:,.0f}")
        st.caption("费用已计入：佣金 0.025%（最低 5 元）+ 印花税 0.05%（仅卖出）+ 过户费 0.001% + 滑点 0.1%")
        pos = pd.DataFrame(store.query("SELECT * FROM paper_position WHERE qty>0"))
        if not pos.empty:
            # P（2026-08-05 用户要求）：持仓加实时价（腾讯行情）——last_price 是
            # 周期快照价（30 分钟级），实时价用于盘中决策
            try:
                _lp = _live_prices(tuple(pos["symbol"]))
                pos["实时价"] = pos["symbol"].map(lambda s: _lp.get(s))
                _px = pos["实时价"].fillna(pos["last_price"])
            except Exception:
                _px = pos["last_price"]
            pos["市值"] = pos["qty"] * _px
            pos["浮动盈亏"] = (_px - pos["avg_cost"]) * pos["qty"]
            pos["盈亏%"] = (_px / pos["avg_cost"] - 1) * 100
            pos["峰值回撤"] = (_px / pos["peak_price"] - 1) * 100
            # P（2026-08-05 用户要求）：卖出参考价（动态止盈线 + 成本止损线）
            # P（2026-08-23 修复）：_sell_ref 原用 _px.iloc[0]（全表第一行的现价）算
            # 每一行的浮盈——错位。改为每行自己的实时价；同时拆成止盈线/止损线两列
            def _sell_ref(row):
                cost = float(row["avg_cost"] or 0)
                px = float(row["实时价"]) if row.get("实时价") is not None and pd.notna(row.get("实时价")) else cost
                peak = float(row["peak_price"] or px or cost)
                pnl = px / cost - 1 if cost and px else 0
                trail = max(0.05, 0.10 * (1 - min(max(pnl, 0), 0.4)))
                return pd.Series({"止盈线": f"{peak * (1 - trail):,.2f}",
                                  "止损线": f"⚠ {cost * 0.92:,.2f}"})
            pos[["止盈线", "止损线"]] = pos.apply(_sell_ref, axis=1)
            # P0-4 持仓天数（自然日近似）
            try:
                from datetime import datetime as _dt
                now_d = _dt.now().date()
                pos["持有天数"] = pos["buy_date"].apply(
                    lambda b: (now_d - _dt.strptime(str(b)[:10], "%Y-%m-%d").date()).days
                    if b else None)
            except Exception:  # noqa: BLE001
                pos["持有天数"] = None
            # ---- P（2026-08-23 可读性 P1）：列名中文化 + 千分位格式化 + 正负色 ----
            pos = pos.dropna(subset=["symbol"])  # 清理 qty>0 但其余字段缺失的脏行（截图发现底部空行）
            pos["代码"] = "📌 " + pos["symbol"]
            pos["数量"] = pd.to_numeric(pos["qty"], errors="coerce").astype("Int64")
            pos["成本价"] = pd.to_numeric(pos["avg_cost"], errors="coerce").map(lambda v: f"{v:,.2f}")
            pos["实时价"] = pd.to_numeric(pos["实时价"], errors="coerce").map(lambda v: f"{v:,.2f}")  # P：修复 52.1600000 未格式化
            pos["市值元"] = pd.to_numeric(pos["市值"], errors="coerce").map(lambda v: f"{v:,.0f}")
            pos["浮动盈亏±"] = pd.to_numeric(pos["浮动盈亏"], errors="coerce").map(
                lambda v: f"{v:+,.2f}" if pd.notna(v) else "—")
            pos["盈亏%±"] = pd.to_numeric(pos["盈亏%"], errors="coerce").map(
                lambda v: f"{v:+.2f}%" if pd.notna(v) else "—")
            # P0-3 峰值回撤醒目化：< -10% 加 ⚠ 前缀（配合下方红色样式）
            pos["回撤%⚠"] = pd.to_numeric(pos["峰值回撤"], errors="coerce").map(
                lambda v: (f"{'⚠ ' if v < -10 else ''}{v:+.2f}%") if pd.notna(v) else "—")
            pos["买入日期"] = pd.to_datetime(pos["buy_date"], errors="coerce").dt.strftime("%m-%d").fillna("—")
            _pos_cols = ["代码", "数量", "成本价", "实时价", "市值元",
                         "浮动盈亏±", "盈亏%±", "回撤%⚠", "止盈线", "止损线"]
            if pos["持有天数"].notna().any():
                _pos_cols.append("持有天数")
            _pos_cols.append("买入日期")
            st.dataframe(
                _style_pnl(pos[_pos_cols], ["浮动盈亏±", "盈亏%±", "回撤%⚠"]),
                width="stretch", height=380, hide_index=True,
                column_config={
                    "回撤%⚠": st.column_config.TextColumn(
                        "峰值回撤", help="现价相对持仓期峰值的回撤幅度；< -10% 标 ⚠ 并红色加粗"),
                    "止损线": st.column_config.TextColumn(
                        "止损线", help="成本 ×0.92，跌破必卖"),
                    "止盈线": st.column_config.TextColumn(
                        "止盈线", help="动态止盈：峰值 × (1 − max(5%, 10%×(1−min(浮盈,40%))))，跌破锁利卖出"),
                })
            st.caption("实时价 = 腾讯行情（30 秒缓存）；🔴红=盈利 🟢绿=亏损（A 股习惯）；"
                       "止盈/止损为动态线（浮盈越厚止盈越紧；跌破止损线必卖）。")

        # ---- P（2026-08-23 用户要求）：模拟盘管理（一键重置 + 改初始资金）----
        with st.expander("⚙️ 模拟盘管理", expanded=False):
            _new_cap = st.number_input("新总资产（元）", min_value=100_000,
                                       max_value=100_000_000, step=100_000,
                                       value=int(row["total_asset"]))
            _rc1, _rc2 = st.columns(2)
            with _rc1:
                if st.button("🔄 重置为纯现金", help="清空持仓 + 现金设为新金额；历史净值/成交记录保留"):
                    store.execute("DELETE FROM paper_position")
                    store.execute("UPDATE paper_account SET cash=?, market_value=0,"
                                  " total_asset=? WHERE id=1", (_new_cap, _new_cap))
                    st.success(f"已重置：现金 {_new_cap:,.0f} 元，持仓清空")
                    st.rerun()
            with _rc2:
                if st.button("💰 仅调整现金", help="保留持仓不动，仅修改现金金额"):
                    _delta = _new_cap - float(row["cash"])
                    store.execute("UPDATE paper_account SET cash=? WHERE id=1",
                                  (_new_cap,))
                    st.success(f"已调整：现金 → {_new_cap:,.0f} 元（Δ{_delta:+,.0f}）")
                    st.rerun()
            st.caption("⚠️ 重置会清空所有持仓记录；调整现金不影响已有持仓的成本价。"
                       "操作立即生效且不可撤销。")
        trades = pd.DataFrame(store.query("SELECT * FROM paper_trade ORDER BY ts DESC LIMIT 50"))
        if not trades.empty:
            st.subheader("最近成交（含手续费）")
            st.dataframe(trades[["ts", "symbol", "side", "price", "qty", "fee", "cash_after"]],
                         width="stretch")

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

with _TabSafe(tab_manual, "手动交易"):
    """手动交易：记录真实持仓（买入/卖出/价格/日期）——合入 paper_position，
    自动享受系统规则监控（止损/止盈/MA/信号推送），不碰模拟盘现金。"""
    st.subheader("手动交易（真实持仓记账）")
    st.caption("买入/卖出录入后自动进入系统监控：动态止盈/成本止损/MA 趋势方向/事件止损，"
               "卖出信号推送微信。不修改模拟盘现金（真实资金在券商管理）。")
    names = _names()
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### 记录买入")
        with st.form("manual_buy"):
            sym_in = st.text_input("代码（6 位，如 688307）", "", max_chars=6)
            sym = sym_in.strip().zfill(6) if sym_in.strip() else ""
            if sym:
                nm = names.get(sym, "")
                if nm:
                    st.caption(f"{sym} {nm}")
                else:
                    st.warning("代码不在 instrument 表（请确认 6 位代码）")
            qty = st.number_input("数量（股）", min_value=100, step=100, value=100)
            price = st.number_input("价格（元）", min_value=0.01, step=0.01, value=10.0)
            fee = st.number_input("费用（元，可选）", min_value=0.0, step=1.0, value=0.0)
            bdate = st.date_input("买入日期", value=None)
            if st.form_submit_button("记录买入"):
                if not sym or sym not in names:
                    st.error("请输入有效的 6 位股票代码")
                elif qty <= 0 or price <= 0:
                    st.error("数量与价格必须为正")
                else:
                    bd = (bdate or _dt_today()).strftime("%Y-%m-%d")
                    _record_manual_trade(store, "buy", sym, qty, price, fee, bd)
                    st.success(f"已记录买入 {sym} {qty}股 @{price}（{bd}）")
                    st.rerun()

    with c2:
        st.markdown("#### 记录卖出")
        pos_rows = store.query(
            "SELECT symbol, qty, avg_cost FROM paper_position WHERE qty>0 ORDER BY symbol")
        if not pos_rows:
            st.info("无持仓可卖（先记录买入）")
        else:
            with st.form("manual_sell"):
                opts = {f"{p['symbol']} {names.get(p['symbol'], '')} (持仓{p['qty']})": p
                        for p in pos_rows}
                pick = st.selectbox("选择持仓", list(opts.keys()))
                p = opts[pick]
                # 小持仓（<100 股，如熔断减半后的零股）时下限动态收窄，否则
                # value < min_value 渲染报错（StreamlitValueBelowMinError）
                _qty = int(p["qty"])
                sqty = st.number_input("卖出数量", min_value=min(100, _qty),
                                       max_value=_qty, step=100, value=_qty)
                sprice = st.number_input("卖出价格（元）", min_value=0.01, step=0.01,
                                         value=round(float(p["avg_cost"]), 2))
                sfee = st.number_input("卖出费用（元，可选）", min_value=0.0, step=1.0,
                                       value=0.0)
                sdate = st.date_input("卖出日期", value=None)
                if st.form_submit_button("记录卖出"):
                    sd = (sdate or _dt_today()).strftime("%Y-%m-%d")
                    _record_manual_trade(store, "sell", p["symbol"], sqty, sprice, sfee, sd)
                    st.success(f"已记录卖出 {p['symbol']} {sqty}股 @{sprice}（{sd}）")
                    st.rerun()

    st.markdown("#### 手动交易历史")
    mt = pd.DataFrame(store.query(
        "SELECT ts, symbol, side, price, qty, fee, realized_pnl FROM paper_trade "
        "WHERE cycle_id LIKE 'manual%' ORDER BY ts DESC LIMIT 50"))
    if not mt.empty:
        mt["方向"] = mt["side"].map({"buy": "买入", "sell": "卖出"})
        mt["盈亏"] = mt["realized_pnl"].round(0)
        st.dataframe(mt[["ts", "symbol", "方向", "price", "qty", "fee", "盈亏"]],
                     width="stretch")
    else:
        st.caption("暂无手动交易记录")

with _TabSafe(tab_cost, "成本与状态"):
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
        st.dataframe(costs, width="stretch")
        st.caption("超过预算后周期自动降级：跳过新闻情绪与多智能体裁定（纯 ML 运行）。")
    else:
        st.info("暂无成本记录（DeepSeek 调用后自动统计）")

    st.subheader("模型时间线（walk-forward 回放，P0-1）")
    models = pd.DataFrame(store.query(
        "SELECT model_version, regime, trained_at, train_end_date, metrics_json "
        "FROM model_registry WHERE kind='lgb' ORDER BY trained_at"))
    if not models.empty:
        show = models[["model_version", "regime", "trained_at", "train_end_date"]].copy()
        st.dataframe(show, width="stretch")
        st.caption("regime = bull/neutral/bear（分 regime 训练的子模型）；空 = 旧版全市场单模型。")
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
        st.dataframe(bts[["run_id", "start", "end", "status"]], width="stretch")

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

with _TabSafe(tab_log, "运行日志"):
    # P（2026-08-16 可读性 P4）：状态着色（❌ error / ⚠ skip / ✅ ok）+
    # "只看异常"过滤——排错时不用翻 50 行正常周期
    cycles = pd.DataFrame(store.query(
        "SELECT * FROM cycle_log ORDER BY ts DESC LIMIT 200"))
    _err_only = st.toggle("只看异常（error / skip）", value=False)
    if not cycles.empty and "status" in cycles.columns:
        _icon = cycles["status"].astype(str).map(
            {"ok": "✅ ok", "error": "❌ error", "skip": "⚠ skip"}).fillna(cycles["status"])
        cycles["状态"] = _icon
        if _err_only:
            cycles = cycles[~cycles["status"].astype(str).isin(["ok", "✅ ok"])]
    st.subheader("周期日志（最近 200 条）")
    if not cycles.empty:
        st.dataframe(cycles, width="stretch", height=420)
    else:
        st.caption(_err_only and "近 200 条周期全部正常（无 error/skip）" or "暂无周期日志")
    pushes = pd.DataFrame(store.query("SELECT * FROM push_log ORDER BY ts DESC LIMIT 20"))
    if not pushes.empty:
        st.subheader("推送记录")
        st.dataframe(pushes, width="stretch")

# 自动刷新轮询（应用级，不重载页面）：放在所有内容渲染之后，
# 滚动位置与输入框内容保持，不再打断阅读
if _auto_refresh:
    time.sleep(60)
    st.rerun()
