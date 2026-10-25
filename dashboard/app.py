"""AI 量化交易工具面板（Streamlit）——板块双轨（profile）版。

运行：
    streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
（便携版由 start_panel.ps1 拉起，已注入 AIQ_CONFIG / AIQ_ENV / REQUESTS_CA_BUNDLE）

## 板块双轨（2026-10-23）

`config.yaml → profiles` 定义互斥的轨（科创板 star / 普通A股 main）。一只股票只属于
一个轨，因此下列表都带 `profile` 列：

    signal / recommendation / prediction / paper_* / cycle_log / model_registry / backtest_run

- 两本**独立账本**（各自现金、持仓、权益曲线），面板**绝不相加**；
- `model_registry.profile IS NULL` = 分轨前的并集/legacy 模型；
- 旧库（无 profile 列）自动退化为单轨（`aiq.profiles.has_column` 探测）。

## 首屏性能（2026-10-23 重构，16.7s → 见 README/报告）

cProfile 归因与修复：

| 旧实现 | 耗时 | 修复 |
|---|---|---|
| `should_retrain()` 为了显示一行字，在面板里重算 IC（全市场 forward_returns） | 7.3s | 删掉：改读 `model_registry.metrics_json.ic_test`（分轨模型自带离线评估） |
| `_cached_ic` → `compute_ic` | 7.3s | 改为「按需按钮 + 30 分钟会话缓存」，不进首屏 |
| `_task_running` 用 `process_iter(["name","cmdline"])` 枚举 874 进程 ×3 次 | 3.2s | 一次枚举、只对 python/aiq 取 cmdline，且按 python.exe 也认（venv 直跑） |
| `MAX(trade_date)` 全表扫描（768 万 / 656 万行）× 2 | 1.5s | `@st.cache_data(ttl=600)`，每次运行只算一次 |

本轮全部取数都按 profile 过滤，命中 `idx_signal_profile_ts` / `idx_pred_profile_date` /
`idx_reco_profile_ts` / `idx_model_profile`。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

try:  # 任务防重入检测（缺失时降级为不锁按钮）
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.profiles import (has_column, is_legacy, profile_cfg,  # noqa: E402
                          profile_names, profile_of_symbol, profile_spec)

st.set_page_config(page_title="AI 量化交易工具", layout="wide")

cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

ALL = "__all__"
PROFILE_KEYS: list[str] = profile_names(cfg)      # ["star", "main"] 或 ["legacy"]
LEGACY_MODE = is_legacy(cfg)
_COL_CACHE: dict[str, bool] = {}                   # 表 → 是否有 profile 列
# 实时价用模块级线程池：超时后不让 `with` 退出把慢请求等回来（见 live_prices 注释）
_LIVE_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="live-px")


# ===========================================================================
# 0. 基础工具（不产生查询）
# ===========================================================================
def _has_profile(table: str) -> bool:
    """表是否有 profile 列（旧库/未迁移库 → False，走单轨 SQL）。"""
    if table not in _COL_CACHE:
        try:
            _COL_CACHE[table] = has_column(store, table)
        except Exception:  # noqa: BLE001
            _COL_CACHE[table] = False
    return _COL_CACHE[table]


def _label(p: str) -> str:
    if p == ALL:
        return "全部"
    if p in (None, "", "legacy"):
        return "全部A股（未分轨）"
    try:
        return str(profile_spec(cfg, p).get("label") or p)
    except Exception:  # noqa: BLE001
        return p


def _tags(p) -> str:
    """「轨道」展示列：NULL → 并集/未标记。"""
    if p is None or p == "" or (isinstance(p, float) and pd.isna(p)):
        return "—（未标记）"
    if p == "legacy":
        return "并集/legacy"
    return _label(str(p))


def _pwhere(p: str, col: str = "profile") -> tuple[str, tuple]:
    """profile 过滤片段；ALL/legacy/无该列 → 空条件。"""
    if p in (ALL, "legacy") or not col:
        return "", ()
    return f" AND {col}=?", (p,)


def _pcfg(p: str) -> dict:
    if p == ALL:
        return cfg
    try:
        return profile_cfg(cfg, p)
    except Exception:  # noqa: BLE001
        return cfg


def _initial_capital(p: str) -> float:
    if p not in (ALL, "legacy"):
        try:
            spec = profile_spec(cfg, p)
        except Exception:  # noqa: BLE001
            spec = {}
        cap = spec.get("initial_capital") or (spec.get("paper") or {}).get("initial_capital")
        if cap:
            return float(cap)
    return float((cfg.get("paper") or {}).get("initial_capital", 1_000_000.0))


def _account_name(p: str) -> str:
    if p not in (ALL, "legacy"):
        try:
            nm = profile_spec(cfg, p).get("account_name")
            if nm:
                return str(nm)
        except Exception:  # noqa: BLE001
            pass
    return str((cfg.get("paper") or {}).get("account_name", "模拟盘"))


def _f(v, nd: int = 0) -> str:
    try:
        return f"{float(v):,.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def _fnum(v, nd: int = 3) -> str:
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def _ts(series) -> pd.Series:
    """时间戳统一成 naive 本地时间（库里混有 'T...+08:00' 与旧空格格式）。"""
    s = pd.Series(series).astype(str).str.slice(0, 19).str.replace("T", " ", regex=False)
    return pd.to_datetime(s, errors="coerce")


def _metrics(mj) -> dict:
    """metrics_json → dict（历史行存在非 JSON 记录，如 lgb_20260731_191518）。"""
    if isinstance(mj, dict):
        return mj
    try:
        d = json.loads(mj or "{}")
        return d if isinstance(d, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _first(d: dict, *keys):
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return None


def _color_signed(v: object) -> str:
    """A 股习惯：红涨绿跌。"""
    try:
        x = float(str(v).replace(",", "").replace("%", "").replace("+", "").replace("⚠", ""))
    except (ValueError, TypeError):
        return ""
    if pd.isna(x) or x == 0:
        return ""
    return "color:#c0392b;font-weight:600" if x > 0 else "color:#1e8449;font-weight:600"


def _style_pnl(df: pd.DataFrame, subset: list[str]):
    try:
        return df.style.map(_color_signed, subset=subset)
    except AttributeError:  # pandas < 2.1
        return df.style.applymap(_color_signed, subset=subset)


def _pid_alive(pid) -> bool:
    """复用 manager.pid_alive（Windows 上 os.kill(pid,0) 会误杀进程）。"""
    try:
        from aiq.scheduler.manager import pid_alive
        return pid_alive(int(pid))
    except Exception:  # noqa: BLE001
        return False


def _write_enabled() -> bool:
    """写库动作总开关（AppTest / 只读巡检时可关掉，避免误触生产账本）。"""
    return os.environ.get("AIQ_PANEL_READONLY", "") not in ("1", "true", "yes")


# ===========================================================================
# 1. 只读取数层（全部 @st.cache_data；键含 profile，避免串轨）
# ===========================================================================
@st.cache_data(ttl=600, show_spinner=False)
def freshness() -> dict:
    """日线/估值最新交易日。

    两次全表 MAX 在 768 万 / 656 万行上各约 0.8-0.9 秒（`daily_bar` 的可用索引是
    (symbol, trade_date)，`MAX(trade_date)` 用不上）→ 三层缓存：
      1. `st.cache_data(ttl=600)`：同进程内不再重算；
      2. 磁盘小文件 `data/logs/.panel_freshness.json`：**跨进程**复用——面板重启后
         第一次打开不用再付这 1.9 秒（Streamlit 的 cache 是进程内的）；
      3. 兜底：读不到/过期就重算，失败静默（KPI 显示 "—"）。
    根治建议（需 aiq/迁移侧加索引，不在本面板范围）：
      `CREATE INDEX idx_daily_bar_date ON daily_bar(trade_date)` 及
      `idx_daily_valuation_date ON daily_valuation(trade_date)`。
    """
    cache_file = Path(cfg["paths"]["data_dir"]) / "logs" / ".panel_freshness.json"
    try:
        if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < 600:
            d = json.loads(cache_file.read_text(encoding="utf-8"))
            if d.get("bar") or d.get("val"):
                return {"bar": d.get("bar"), "val": d.get("val")}
    except Exception:  # noqa: BLE001
        pass
    out: dict = {"bar": None, "val": None}
    try:
        r = store.query_one("SELECT MAX(trade_date) AS d FROM daily_bar")
        out["bar"] = r["d"] if r else None
    except Exception:  # noqa: BLE001
        pass
    try:
        r = store.query_one(
            "SELECT MAX(trade_date) AS d FROM daily_valuation WHERE pe_ttm IS NOT NULL")
        out["val"] = r["d"] if r else None
    except Exception:  # noqa: BLE001
        pass
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, cache_file)
    except Exception:  # noqa: BLE001
        pass
    return out


@st.cache_data(ttl=600, show_spinner=False)
def instrument_names() -> dict[str, str]:
    try:
        return {r["symbol"]: (r["name"] or "") for r in
                store.query("SELECT symbol, name FROM instrument")}
    except Exception:  # noqa: BLE001
        return {}


@st.cache_data(ttl=60, show_spinner=False)
def latest_cycle() -> str | None:
    """最近标准周期。用 cycle_log 的时间序（signal.ts 是决策时刻，as-of 回放会乱序）。"""
    try:
        rows = store.query("SELECT cycle_id FROM cycle_log WHERE cycle_id LIKE 'cyc_%' "
                           "ORDER BY ts DESC LIMIT 1")
        if rows:
            return rows[0]["cycle_id"]
    except Exception:  # noqa: BLE001
        pass
    try:
        rows = store.query("SELECT cycle_id FROM signal WHERE cycle_id LIKE 'cyc_%' "
                           "ORDER BY cycle_id DESC LIMIT 1")
        return rows[0]["cycle_id"] if rows else None
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=60, show_spinner=False)
def cycle_signals(cycle_id: str, profile: str) -> pd.DataFrame:
    if not cycle_id:
        return pd.DataFrame()
    where, params = _pwhere(profile)
    try:
        return pd.DataFrame(store.query(
            "SELECT symbol, ml_score, raw_score, news_score, final_score, action, "
            "confidence, is_candidate, reasons, profile FROM signal WHERE cycle_id=?"
            + where + " ORDER BY raw_score DESC", (cycle_id, *params)))
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


@st.cache_data(ttl=60, show_spinner=False)
def cycle_verdicts(cycle_id: str) -> pd.DataFrame:
    """agent_verdict 无 profile 列（3967 行）→ 按 symbol 与信号表合并。"""
    if not cycle_id:
        return pd.DataFrame()
    try:
        return pd.DataFrame(store.query(
            "SELECT symbol, action, conviction, reasoning, analyst_note, researcher_note, "
            "trader_note, risk_note, context FROM agent_verdict WHERE cycle_id=? "
            "ORDER BY conviction DESC", (cycle_id,)))
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


@st.cache_data(ttl=30, show_spinner=False)
def accounts() -> dict[str, dict]:
    """{profile: paper_account 行}。"""
    out: dict[str, dict] = {}
    try:
        rows = store.query("SELECT * FROM paper_account ORDER BY id")
    except Exception:  # noqa: BLE001
        return out
    for r in rows:
        key = str(r.get("profile") or "legacy") if _has_profile("paper_account") else "legacy"
        out[key] = dict(r)
    return out


@st.cache_data(ttl=30, show_spinner=False)
def positions(profile: str) -> pd.DataFrame:
    where, params = _pwhere(profile)
    try:
        return pd.DataFrame(store.query(
            f"SELECT * FROM paper_position WHERE qty>0{where} ORDER BY symbol", params))
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


@st.cache_data(ttl=30, show_spinner=False)
def trades(profile: str, limit: int = 50) -> pd.DataFrame:
    where, params = _pwhere(profile)
    try:
        return pd.DataFrame(store.query(
            f"SELECT * FROM paper_trade WHERE 1=1{where} ORDER BY ts DESC LIMIT {int(limit)}",
            params))
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


@st.cache_data(ttl=60, show_spinner=False)
def equity(profile: str) -> pd.DataFrame:
    """权益曲线。`paper_equity` 主键 (ts, profile)：**必须按 profile 取**，
    否则同一时刻两行被画进一条序列（锯齿 + 年化/波动全错）。"""
    where, params = _pwhere(profile)
    try:
        return pd.DataFrame(store.query(
            f"SELECT ts, cash, market_value, total_asset FROM paper_equity WHERE 1=1{where} "
            "ORDER BY ts ASC", params))
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


@st.cache_data(ttl=120, show_spinner=False)
def active_model(profile: str) -> dict | None:
    """该轨 active 全量模型（legacy/ALL → profile=None）。"""
    try:
        return store.latest_model(
            "lgb", profile=(None if profile in (ALL, "legacy") else profile))
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=30, show_spinner=False)
def live_prices(symbols: tuple[str, ...], deadline_s: float = 3.0) -> dict[str, float]:
    """腾讯实时价（30s 缓存 + 3s 硬超时；失败静默返回 {}，绝不阻塞首屏）。

    注意：必须用**模块级**线程池 + `result(timeout)`，不能用 `with ThreadPoolExecutor()`——
    后者退出时会 `shutdown(wait=True)`，把已经超时的网络调用又等回来（实测多花 1s）。
    """
    syms = [s for s in (symbols or ()) if s]
    if not syms:
        return {}

    def _fetch():
        from aiq.data.provider import TencentProvider
        df = TencentProvider().spot(syms)
        return {str(r["symbol"]).zfill(6): float(r["price"])
                for _, r in df.iterrows() if r.get("price")}

    try:
        fut = _LIVE_POOL.submit(_fetch)
    except Exception:  # noqa: BLE001  池已关闭
        return {}
    try:
        return fut.result(timeout=deadline_s) or {}
    except Exception:  # noqa: BLE001  超时/网络失败 → 丢弃结果
        fut.cancel()
        return {}


@st.cache_data(ttl=30, show_spinner=False)
def snapshot_prices() -> tuple[dict[str, float], dict[str, float]]:
    """最新周期快照价 + 涨跌幅（一次查询，全市场）。"""
    px: dict[str, float] = {}
    chg: dict[str, float] = {}
    try:
        for r in store.query(
                "SELECT symbol, price, change_pct FROM realtime_snapshot "
                "WHERE ts=(SELECT MAX(ts) FROM realtime_snapshot)"):
            s = str(r["symbol"]).zfill(6)
            if r.get("price"):
                px[s] = float(r["price"])
            if r.get("change_pct") is not None:
                chg[s] = r["change_pct"]
    except Exception:  # noqa: BLE001
        pass
    return px, chg


@st.cache_data(ttl=30, show_spinner=False)
def models(kind: str = "lgb") -> pd.DataFrame:
    """模型注册表。旧库无 profile 列时补 NULL 列。"""
    cols = ("model_version, kind, profile, regime, status, trained_at, train_end_date, "
            "path, metrics_json") if _has_profile("model_registry") else (
            "model_version, kind, NULL AS profile, regime, status, trained_at, "
            "train_end_date, path, metrics_json")
    try:
        return pd.DataFrame(store.query(
            f"SELECT {cols} FROM model_registry WHERE kind=? ORDER BY trained_at DESC", (kind,)))
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


@st.cache_data(ttl=10, show_spinner=False)
def running_tasks() -> dict[str, bool]:
    """一次进程枚举 → {cycle/train/backtest/run} 是否有子进程在跑。

    旧实现每个 kind 各枚举 874 个进程并强制取 cmdline（3.2s），且只认 `aiq.exe`
    ——面板用 venv 直跑时子进程是 `python.exe`，防重入形同虚设。
    """
    out = {"cycle": False, "train": False, "backtest": False, "run": False}
    if psutil is None:
        return out
    try:
        for proc in psutil.process_iter(["name"]):
            nm = (proc.info.get("name") or "").lower()
            if nm not in ("aiq.exe", "python.exe", "pythonw.exe"):
                continue
            try:
                args = [str(a).lower() for a in proc.cmdline()]
            except Exception:  # noqa: BLE001
                continue
            if not args:
                continue
            sub = None
            if "aiq.cli" in args:
                i = args.index("aiq.cli")
                if i + 1 < len(args):
                    sub = args[i + 1]
            elif nm == "aiq.exe" and len(args) > 1:
                sub = args[1]
            if sub in out:
                out[sub] = True
    except Exception:  # noqa: BLE001
        pass
    return out


# ===========================================================================
# 2. 写库动作（全部 profile 隔离 + 二次确认；AIQ_PANEL_READONLY=1 时禁用）
# ===========================================================================
def reset_paper(profile: str, init_cash: float) -> tuple[bool, str]:
    """重置**本轨**账本：持仓/成交/权益清空，现金回到初始资金。"""
    if not _write_enabled():
        return False, "只读模式（AIQ_PANEL_READONLY=1），已拒绝写库"
    try:
        with store.transaction():   # P2-29：4 条写库必须原子
            if _has_profile("paper_position"):
                store.execute("DELETE FROM paper_position WHERE profile=?", (profile,))
            else:
                store.execute("DELETE FROM paper_position")
            if _has_profile("paper_trade"):
                store.execute("DELETE FROM paper_trade WHERE profile=?", (profile,))
            else:
                store.execute("DELETE FROM paper_trade")
            if _has_profile("paper_equity"):
                store.execute("DELETE FROM paper_equity WHERE profile=?", (profile,))
            if _has_profile("paper_account"):
                store.execute(
                    "UPDATE paper_account SET cash=?, market_value=0, total_asset=?, updated_at=? "
                    "WHERE profile=?", (init_cash, init_cash, datetime.now().isoformat(), profile))
            else:
                store.execute("UPDATE paper_account SET cash=?, market_value=0, total_asset=? "
                              "WHERE id=1", (init_cash, init_cash))
            return True, f"{_label(profile)} 账本已重置（现金 {init_cash:,.0f}）"
    except Exception as e:  # noqa: BLE001
        return False, f"重置失败：{e}"


def record_manual_trade(profile: str, side: str, symbol: str, qty: int, price: float,
                        fee: float, date: str) -> tuple[bool, str]:
    """手动记账（**按 profile 隔离**）：现金/持仓/成交三表都带 profile。

    与 `aiq.paper.account.PaperAccount` 同语义（加权成本、卖出现金回笼）；
    不复用该类是因为它做 mark_to_market 全量重写，手动单不需要。
    """
    if not _write_enabled():
        return False, "只读模式（AIQ_PANEL_READONLY=1），已拒绝写库"
    from aiq.common.timezone import now as _tz_now
    ts = _tz_now().isoformat()
    cid = f"manual_{int(time.time())}"
    sym = str(symbol).zfill(6)
    has_pos = _has_profile("paper_position")
    has_trd = _has_profile("paper_trade")
    has_acct = _has_profile("paper_account")
    try:
        row = store.query_one("SELECT * FROM paper_position WHERE symbol=?", (sym,))
    except Exception:  # noqa: BLE001
        row = None
    if row and has_pos and str(row.get("profile") or "") not in ("", profile):
        return False, (f"{sym} 已在「{_tags(row.get('profile'))}」账本持仓，"
                       "不能记到另一轨（先在本轨卖出）")
    try:
        with store.transaction():   # P2-29：现金/持仓/成交三表必须原子
            if side == "buy":
                amt = qty * price + fee
                if has_acct:
                    store.execute("UPDATE paper_account SET cash=cash-? WHERE profile=?",
                                  (round(amt, 2), profile))
                else:
                    store.execute("UPDATE paper_account SET cash=cash-?", (round(amt, 2),))
                if row:
                    old_q = int(row["qty"])
                    new_q = old_q + qty
                    avg = (float(row["avg_cost"]) * old_q + price * qty) / new_q
                    peak = max(float(row.get("peak_price") or 0), price)
                    q = ("UPDATE paper_position SET qty=?, available_qty=qty, avg_cost=?, "
                         "last_price=?, peak_price=?, buy_date=COALESCE(buy_date,?) "
                         "WHERE symbol=?" + (" AND profile=?" if has_pos else ""))
                    params = (new_q, round(avg, 4), price, peak, date, sym,
                              *([profile] if has_pos else []))
                    store.execute(q, params)
                else:
                    if has_pos:
                        store.execute(
                            "INSERT OR REPLACE INTO paper_position(symbol, qty, available_qty, "
                            "avg_cost, last_price, realized_pnl, buy_date, peak_price, profile) "
                            "VALUES(?,?,?,?,?,0,?,?,?)",
                            (sym, qty, qty, price, price, date, price, profile))
                    else:
                        store.execute(
                            "INSERT OR REPLACE INTO paper_position(symbol, qty, available_qty, "
                            "avg_cost, last_price, realized_pnl, buy_date, peak_price) "
                            "VALUES(?,?,?,?,?,0,?,?)", (sym, qty, qty, price, price, date, price))
            else:  # sell
                if not row:
                    return False, f"本轨无 {sym} 持仓"
                old_q = int(row["qty"])
                avg = float(row["avg_cost"])
                sell_q = min(qty, old_q)
                pnl = (price - avg) * sell_q - fee
                amt = sell_q * price - fee
                new_q = old_q - sell_q
                if has_acct:
                    store.execute("UPDATE paper_account SET cash=cash+? WHERE profile=?",
                                  (round(amt, 2), profile))
                else:
                    store.execute("UPDATE paper_account SET cash=cash+?", (round(amt, 2),))
                if new_q <= 0:
                    store.execute("DELETE FROM paper_position WHERE symbol=?"
                                  + (" AND profile=?" if has_pos else ""),
                                  (sym, *([profile] if has_pos else [])))
                else:
                    store.execute(
                        "UPDATE paper_position SET qty=?, available_qty=qty, "
                        "realized_pnl=COALESCE(realized_pnl,0)+? WHERE symbol=?"
                        + (" AND profile=?" if has_pos else ""),
                        (new_q, round(pnl, 2), sym, *([profile] if has_pos else [])))
                store.execute(
                    ("INSERT INTO paper_trade(ts, symbol, side, price, qty, fee, cash_after, "
                     "realized_pnl, cycle_id, profile) VALUES(?,?,?,?,?,?,?,?,?,?)")
                    if has_trd else
                    ("INSERT INTO paper_trade(ts, symbol, side, price, qty, fee, cash_after, "
                     "realized_pnl, cycle_id) VALUES(?,?,?,?,?,?,?,?,?)"),
                    (ts, sym, side, price, sell_q if side == "sell" else qty, fee, None,
                     round(pnl, 2) if side == "sell" else None, cid,
                     *([profile] if has_trd else [])))
                return True, f"已记录卖出 {sym} {sell_q}股 @{price}"
            # buy 落成交
            store.execute(
                ("INSERT INTO paper_trade(ts, symbol, side, price, qty, fee, cash_after, "
                 "realized_pnl, cycle_id, profile) VALUES(?,?,?,?,?,?,?,?,?,?)")
                if has_trd else
                ("INSERT INTO paper_trade(ts, symbol, side, price, qty, fee, cash_after, "
                 "realized_pnl, cycle_id) VALUES(?,?,?,?,?,?,?,?,?)"),
                (ts, sym, side, price, qty, fee, None, None, cid,
                 *([profile] if has_trd else [])))
            return True, f"已记录买入 {sym} {qty}股 @{price}"
    except Exception as e:  # noqa: BLE001
        return False, f"记账失败：{e}"


# ===========================================================================
# 3. 外壳：轨道选择器
# ===========================================================================
st.title("AI 量化交易工具")
st.caption("LightGBM 分轨选股 × DeepSeek 多智能体辩论（仅供研究参考，人工下单）｜"
           + ("双轨并行：科创板 / 普通A股（两本独立账本，互不相加）"
              if not LEGACY_MODE else "单轨模式（config 未配置 profiles）"))

with st.sidebar:
    st.subheader("轨道")
    _opts = [ALL] + list(PROFILE_KEYS)
    _fmt = {ALL: "全部（分轨并列）", **{p: _label(p) for p in PROFILE_KEYS}}
    SEL = st.radio("查看轨道", _opts, format_func=lambda x: _fmt.get(x, x), index=0,
                   key="profile_sel")
    if SEL == ALL:
        st.caption("「全部」= 各轨**并列**展示，不做加总（两本账独立资金）")
    else:
        st.caption(f"初始资金 {_initial_capital(SEL):,.0f} 元｜账户 {_account_name(SEL)}")
    st.divider()
    auto_refresh = st.checkbox("自动刷新（每 60 秒）", value=False)
    if st.button("🔄 立即刷新"):
        st.cache_data.clear()
        st.rerun()
    if LEGACY_MODE:
        st.warning("config 无 profiles 段：按 legacy 单轨展示。")
    if not _write_enabled():
        st.error("只读模式（AIQ_PANEL_READONLY=1）：所有写库按钮已禁用。")

SCOPES = list(PROFILE_KEYS) if SEL == ALL else [SEL]


# ===========================================================================
# 4. 顶部 KPI（分轨并列）+ 全局横幅
# ===========================================================================
def _kpi_block(p: str) -> None:
    acct = accounts().get(p) or {}
    cap = _initial_capital(p)
    total = float(acct.get("total_asset") or 0.0)
    cash = float(acct.get("cash") or 0.0)
    mv = float(acct.get("market_value") or 0.0)
    pos = positions(p)
    eq = equity(p)
    prev = None
    if not eq.empty:
        try:
            e = eq.copy()
            e["_d"] = _ts(e["ts"]).dt.strftime("%Y-%m-%d")
            today = datetime.now().strftime("%Y-%m-%d")
            older = e[e["_d"] < today]
            if len(older):
                prev = float(older["total_asset"].iloc[-1])
        except Exception:  # noqa: BLE001
            prev = None
    day_pnl = total - (prev if prev is not None else cap)
    cum = (total / cap - 1) * 100 if cap else 0.0
    st.markdown(f"**{_label(p)}**　`{_account_name(p)}`")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("总资产", _f(total), f"{day_pnl:+,.0f}",
              help="Δ = 相对上一收盘权益（无历史时相对初始资金）")
    c2.metric("累计收益", f"{cum:+.2f}%", help=f"初始资金 {cap:,.0f} 元")
    c3.metric("现金", _f(cash), help=f"仓位 {(mv / total * 100 if total else 0):.0f}%")
    c4.metric("市值", _f(mv))
    c5.metric("持仓", f"{len(pos)} 只",
              help=f"本轨上限 {_pcfg(p)['risk_rules'].get('max_positions', '—')}")


if SEL == ALL:
    for _i, _p in enumerate(SCOPES):
        if _i:
            st.divider()
        _kpi_block(_p)
else:
    _kpi_block(SEL)

fresh = freshness()
_dbar, _dval = fresh.get("bar"), fresh.get("val")
_k1, _k2, _k3 = st.columns(3)
_k1.metric("日线新鲜度", "—" if not _dbar else
           f"{(pd.Timestamp.now().normalize() - pd.Timestamp(str(_dbar))).days} 天前",
           help=f"最新交易日 {_dbar or '—'}（全市场口径）")
_k2.metric("估值新鲜度", "—" if not _dval else
           f"{(pd.Timestamp.now().normalize() - pd.Timestamp(str(_dval))).days} 天前",
           help=f"pe_ttm 最新回补 {_dval or '—'}（>21 天会告警）")
_regime = "-"
try:
    from aiq.signals.regime import current_regime
    _regime = current_regime(store) or "neutral"
except Exception:  # noqa: BLE001
    pass
_k3.metric("市场状态（全局）",
           {"bull": "🐂 牛", "neutral": "⚪ 中性", "bear": "🐻 熊"}.get(_regime, _regime),
           help="regime 由全市场指数/宽度判定，不分轨")

try:
    from aiq.pipeline.auto import is_paused as _is_paused
    if _is_paused(store):
        st.error("⏸ 程序处于**暂停**状态（调度器跳过周期）——到「控制台 → 暂停/恢复」恢复。")
except Exception:  # noqa: BLE001
    pass
if _dval:
    try:
        if (pd.Timestamp.now().normalize() - pd.Timestamp(str(_dval))).days > 21:
            st.warning(f"⚠ 估值数据已过期：最新 {_dval}（估值特征会退化为旧值）。")
    except Exception:  # noqa: BLE001
        pass
for _p in SCOPES:
    _m = active_model(_p)
    if not _m:
        st.error(f"⚠ {_label(_p)} 没有 active 模型（该轨不会产出信号）。")
        continue
    try:
        _age = (pd.Timestamp.now().normalize()
                - pd.Timestamp(str(_m.get("trained_at"))[:19]).normalize()).days
        if _age > 7:
            st.warning(f"⚠ {_label(_p)} 模型已 {_age} 天未更新（{_m['model_version']}）。")
    except Exception:  # noqa: BLE001
        pass

with st.expander("📖 指标口径（分轨版）"):
    st.markdown("""
- **轨道**：`config.yaml → profiles`；一股票只属一轨（科创板 688/689，其余 A 股归主板）。
- **两本账**：科创板 30 万 / 主板 70 万，各自独立现金/持仓/权益曲线；面板**不加总**。
- **算法分（0~100）**：LightGBM 预测"未来 20 日跑赢**本轨**中位数"的概率 ×100。
- **LLM 分**：多智能体裁定（方向×确信度）×100；"—"=未进分析池或 LLM 不可用。
- **止损/止盈线**：取**本轨** `risk_rules`（科创板 -12%/移动 15%，主板 -8%/10%）。
- **数据口径**：严格 as-of（新闻按发布时间；日线盘中不含当日）；面板只读展示。
""")

# ===========================================================================
# 5. 页签
# ===========================================================================
TAB_LABELS = ["实时信号", "行情情绪", "智能体辩论", "控制台", "回测", "模拟盘（账本）",
              "手动交易", "成本与模型", "运行日志"]
(tab_sig, tab_sent, tab_debate, tab_console, tab_bt, tab_paper, tab_manual,
 tab_cost, tab_log) = st.tabs(TAB_LABELS)


class _TabSafe:
    """单页异常隔离：某页渲染失败只在本页报错，不影响其它页（旧版有整页空白事故）。"""

    def __init__(self, tab, label: str):
        self._tab, self._label = tab, label

    def __enter__(self):
        self._tab.__enter__()
        return self

    def __exit__(self, et, ev, tb):
        self._tab.__exit__(et, ev, tb)
        if et is not None and issubclass(et, Exception):
            import traceback as _tb
            msg = "".join(_tb.format_exception(et, ev, tb, limit=3)).strip()
            st.error(f"「{self._label}」页渲染失败（其余页面不受影响）：\n```\n{msg}\n```")
            return True
        return False


ANOMALY = {"buy": "🟢 买入", "sell": "🔴 卖出", "hold": "⚪ 观望"}

# ---------------------------------------------------------------------------
# 5.1 实时信号（按轨过滤/并列）
# ---------------------------------------------------------------------------
with _TabSafe(tab_sig, "实时信号"):
    cid = latest_cycle()
    if not cid:
        st.info("暂无信号（先跑一个周期：控制台 →「立即跑一个周期」，或 "
                "`python -m aiq.cli cycle --force`）")
    else:
        names = instrument_names()
        verd = cycle_verdicts(cid)
        q = st.text_input("🔍 搜索股票（代码或名称，如 688981 / 中芯）", "")
        flt = st.radio("信号筛选", ["全部", "仅买入/候选", "仅卖出", "仅观望"],
                       horizontal=True, index=0)
        empties: list[str] = []
        for _pi, _p in enumerate(SCOPES):
            df = cycle_signals(cid, _p)
            st.subheader(f"{_label(_p)}　周期 {cid[-15:]}　信号 {len(df)} 条")
            _am = active_model(_p)
            st.caption(f"模型 `{(_am or {}).get('model_version', '—')[-16:]}`"
                       f"｜regime {_regime}｜账户 {_account_name(_p)}")
            if df.empty:
                empties.append(_label(_p))
                st.caption("本周期该轨无信号（可能被风控/仓位上限拦截，或该轨未运行）。")
                continue
            held = set(positions(_p)["symbol"]) if not positions(_p).empty else set()
            vmap, vact = {}, {}
            if not verd.empty:
                for _, r in verd[verd["symbol"].isin(set(df["symbol"]))].iterrows():
                    vmap[r["symbol"]] = {"buy": 1.0, "hold": 0.0, "sell": -1.0}.get(
                        r["action"], 0.0) * float(r["conviction"] or 0)
                    vact[r["symbol"]] = r["action"]
            df = df.copy()
            df["轨道"] = _label(_p)
            df["名称"] = df["symbol"].map(names).fillna("")
            df["推荐度"] = (df["action"].map(ANOMALY).fillna(df["action"]) + " "
                        + (df["confidence"].fillna(0) * 100).round(0).astype(int).astype(str)
                        + "%")
            df.loc[(df["action"] == "hold") & df["symbol"].isin(held), "推荐度"] = "📌 持有中"
            df["算法分"] = (pd.to_numeric(df["ml_score"], errors="coerce") * 100).round(1)
            llm = (df["symbol"].map(vmap).fillna(df["news_score"].fillna(0)) * 100).round(1)
            no_llm = ~df["symbol"].isin(vmap) & (df["news_score"].fillna(0) == 0)
            disp = llm.astype(object).where(~no_llm, other="—")
            disp = pd.Series(disp, index=df.index).where(
                df["symbol"].map(vact).fillna("") != "hold", other="观望")
            buy_syms = set(df.loc[df["action"] == "buy", "symbol"])
            disp = pd.Series(disp, index=df.index).mask(
                (disp.astype(str) == "观望") & df["symbol"].isin(buy_syms), "无异议")
            df["LLM分"] = disp.astype(str)
            df["最终分"] = pd.to_numeric(df["final_score"], errors="coerce").round(3)
            df["股票"] = (df["symbol"] + " " + df["名称"]).where(
                ~df["symbol"].isin(held), "📌 " + df["symbol"] + " " + df["名称"])
            key = df[(df["is_candidate"].fillna(0) == 1) | (df["action"] != "hold")
                     | df["symbol"].isin(held)]
            lp = live_prices(tuple(sorted(set(key["symbol"])))) if not key.empty else {}
            snap, chg = snapshot_prices()
            df["现价"] = df["symbol"].map(lambda s: lp.get(s) or snap.get(s))
            df["涨跌%"] = df["symbol"].map(chg)
            df["现价±%"] = [
                "—" if pd.isna(p) else
                f"{float(p):.2f}" + (f" ({float(c):+.1f}%)" if pd.notna(c) else "")
                for p, c in zip(df["现价"], df["涨跌%"])]
            show = df
            if q:
                show = show[show["股票"].str.contains(q, na=False)]
            if flt == "仅买入/候选":
                show = show[show["action"] == "buy"]
            elif flt == "仅卖出":
                show = show[show["action"] == "sell"]
            elif flt == "仅观望":
                show = show[show["action"] == "hold"]
            if show.empty:
                st.caption("无匹配信号。")
            else:
                st.dataframe(show[["股票", "轨道", "推荐度", "算法分", "LLM分", "现价±%"]],
                             width="stretch", height=360, hide_index=True,
                             column_config={
                                 "算法分": st.column_config.ProgressColumn(
                                     "算法分", min_value=50.0, max_value=100.0, format="%.1f",
                                     help="跑赢本轨中位数的概率 ×100（50=与中位数持平）"),
                                 "LLM分": st.column_config.TextColumn(
                                     "LLM分", help="多智能体裁定；「—」=未进池或 LLM 不可用"),
                                 "现价±%": st.column_config.TextColumn(
                                     "现价", help="候选/持仓=实时（30s 缓存，3s 超时）；"
                                                 "其余=周期快照"),
                             })
            det = show[show["action"].isin(["buy", "sell"])]
            if not det.empty:
                with st.expander(f"📋 {_label(_p)} 买卖详情（{len(det)} 条：完整分数与原因链）"):
                    st.dataframe(
                        det[["股票", "action", "算法分", "raw_score", "最终分", "LLM分",
                             "reasons"]].rename(columns={
                                 "action": "动作", "raw_score": "模型原始分", "reasons": "原因"}),
                        width="stretch", hide_index=True)
            a, b, cc = st.columns(3)
            a.metric("买入/候选", int((df["action"] == "buy").sum()))
            b.metric("卖出", int((df["action"] == "sell").sum()))
            cc.metric("本轨持仓", len(held))
            if _pi < len(SCOPES) - 1:
                st.divider()
        if SEL == ALL and empties:
            st.caption("无信号轨：" + "、".join(empties))
        if q:
            try:
                hit = store.query(
                    "SELECT i.symbol, i.name FROM instrument i WHERE i.symbol LIKE ? "
                    "OR i.name LIKE ? ORDER BY i.symbol LIMIT 20", (f"%{q}%", f"%{q}%"))
                if hit:
                    st.caption("全市场匹配（含不在本周期信号池的股票）：")
                    st.dataframe(pd.DataFrame(hit), width="stretch", hide_index=True,
                                 height=min(220, 40 + 35 * len(hit)))
            except Exception:  # noqa: BLE001
                pass

# ---------------------------------------------------------------------------
# 5.2 行情情绪（全市场）
# ---------------------------------------------------------------------------
with _TabSafe(tab_sent, "行情情绪"):
    st.caption("资金流 / 涨停池 / 龙虎榜是**全市场**口径（不按轨拆分），用于判断大盘温度。")

    def _latest_date(table: str) -> str | None:
        try:
            r = store.query_one(f"SELECT MAX(trade_date) AS d FROM {table}")
            return r["d"] if r else None
        except Exception:  # noqa: BLE001
            return None

    ff_date = _latest_date("fund_flow_daily")
    zt_date = _latest_date("limit_up_pool")
    lhb_date = _latest_date("lhb_record")
    x1, x2, x3 = st.columns(3)
    x1.metric("资金流日期", ff_date or "无")
    x2.metric("涨停池日期", zt_date or "无")
    x3.metric("龙虎榜日期", lhb_date or "无")
    names = instrument_names()
    if ff_date:
        agg = store.query_one(
            "SELECT COUNT(*) AS n, SUM(main_net) AS total_net, "
            "SUM(CASE WHEN main_net>0 THEN 1 ELSE 0 END) AS inflow FROM fund_flow_daily "
            "WHERE trade_date=?", (ff_date,))
        if agg:
            g1, g2, g3 = st.columns(3)
            g1.metric("全市场净流入", f"{(agg['total_net'] or 0) / 1e8:+.1f} 亿")
            g2.metric("净流入家数", f"{agg['inflow'] or 0} / {agg['n'] or 0}")
            g3.metric("净流出家数", f"{(agg['n'] or 0) - (agg['inflow'] or 0)}")
        for title, order in (("主力净流入 TOP 15", "DESC"), ("主力净流出 TOP 15", "ASC")):
            st.markdown(f"**{title}**（{ff_date}）")
            d = pd.DataFrame(store.query(
                f"SELECT symbol, main_net, change_pct FROM fund_flow_daily WHERE trade_date=? "
                f"ORDER BY main_net {order} LIMIT 15", (ff_date,)))
            if not d.empty:
                d["名称"] = d["symbol"].map(names).fillna("")
                d["净额(亿)"] = (d["main_net"] / 1e8).round(2)
                d["涨跌幅%"] = d["change_pct"].round(2)
                st.dataframe(d[["symbol", "名称", "净额(亿)", "涨跌幅%"]],
                             width="stretch", hide_index=True)
    if zt_date:
        st.markdown(f"**涨停板池**（{zt_date}）")
        zt = pd.DataFrame(store.query(
            "SELECT symbol, change_pct, turnover_rate, first_limit_time, limit_stat, flow_amt "
            "FROM limit_up_pool WHERE trade_date=? ORDER BY flow_amt DESC", (zt_date,)))
        if not zt.empty:
            try:
                lianban = zt["limit_stat"].astype(str).str.split("/").str[0].astype(float)
            except Exception:  # noqa: BLE001
                lianban = pd.Series(np.zeros(len(zt)))
            z1, z2, z3 = st.columns(3)
            z1.metric("涨停家数", len(zt))
            z2.metric("最高连板", int(lianban.max()) if len(lianban) else 0)
            z3.metric("连板≥2", int((lianban >= 2).sum()))
            zt["名称"] = zt["symbol"].map(names).fillna("")
            zt["连板"] = lianban.round(0).astype("Int64")
            zt["封板资金(亿)"] = (zt["flow_amt"] / 1e8).round(2)
            zt["换手%"] = zt["turnover_rate"].round(2)
            st.dataframe(zt[["symbol", "名称", "连板", "封板资金(亿)", "换手%",
                             "first_limit_time"]], width="stretch", hide_index=True, height=300)
    if lhb_date:
        st.markdown("**龙虎榜**（近 7 日净买入 TOP 15）")
        lhb = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, name, close_price, net_buy FROM lhb_record "
            "WHERE trade_date>=date(?, '-7 day') ORDER BY net_buy DESC LIMIT 15", (lhb_date,)))
        if not lhb.empty:
            lhb["净买(亿)"] = (lhb["net_buy"] / 1e8).round(2)
            st.dataframe(lhb[["trade_date", "symbol", "name", "close_price", "净买(亿)"]],
                         width="stretch", hide_index=True)
    if not (ff_date or zt_date or lhb_date):
        st.info("暂无情绪数据（调度器 15:30 数据更新会抓取）。")

# ---------------------------------------------------------------------------
# 5.3 智能体辩论（按轨过滤 symbol）
# ---------------------------------------------------------------------------
with _TabSafe(tab_debate, "智能体辩论"):
    cid = latest_cycle()
    if not cid:
        st.info("暂无辩论报告")
    else:
        names = instrument_names()
        verd = cycle_verdicts(cid)
        for _pi, _p in enumerate(SCOPES):
            sig = cycle_signals(cid, _p)
            st.subheader(f"{_label(_p)}（{len(sig)} 只进入决策池）")
            if verd.empty:
                st.info("该周期未执行多智能体辩论（LLM 关闭/欠费/未启用）。")
            elif sig.empty:
                st.caption("本周期该轨无信号记录。")
            else:
                vv = verd[verd["symbol"].isin(set(sig["symbol"]))]
                if vv.empty:
                    st.caption("本周期该轨无裁定记录。")
                for _, r in vv.iterrows():
                    with st.expander(
                            f"{r['symbol']} {names.get(r['symbol'], '')} · "
                            f"{ANOMALY.get(r['action'], r['action'])} · "
                            f"确信度 {float(r.get('conviction') or 0) * 100:.0f}%"):
                        if r.get("reasoning"):
                            st.markdown(f"**组合经理裁定**：{r['reasoning']}")
                        for lbl, k in (("金融分析师", "analyst_note"),
                                       ("研究员", "researcher_note"),
                                       ("交易员", "trader_note"), ("风控", "risk_note")):
                            if r.get(k):
                                st.markdown(f"**{lbl}**：{r[k]}")
                        if r.get("context"):
                            st.markdown("**智能体输入上下文（LLM 不接触 ML 分）**")
                            st.code(str(r["context"])[:2000], language=None)
            if _pi < len(SCOPES) - 1:
                st.divider()

# ---------------------------------------------------------------------------
# 5.4 控制台
# ---------------------------------------------------------------------------
with _TabSafe(tab_console, "控制台"):
    from aiq.config import CONFIG_PATH
    from aiq.pipeline.auto import is_paused, resolve_intraday_times, set_paused
    from aiq.scheduler import manager as sched

    data_dir = cfg["paths"]["data_dir"]
    _ROOT = Path(__file__).resolve().parent.parent

    def _launch(argv: list[str]) -> int:
        """后台子进程：复用 manager.aiq_command() 的**唯一**可执行文件解析。

        P1-1（2026-10-25 审查，已复核·证实）：旧实现冻结版取
        `Path(sys.executable).parent / "aiq.exe"`（= panel/aiq.exe，实测不存在）
        → 控制台四个"立即执行"按钮必抛 FileNotFoundError。现统一走
        aiq_command()（支持 AIQ_BIN，且会往上一级目录找 aiq.exe）。
        """
        from aiq.scheduler.manager import aiq_command

        try:
            base = aiq_command()
        except Exception as _e:  # noqa: BLE001
            st.error(f"无法定位 aiq 可执行文件，操作未执行：{_e}")
            return -1
        cmd = [*base, *argv]
        cwd = str(Path(base[0]).resolve().parent) if getattr(sys, "frozen", False) else str(_ROOT)
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        return subprocess.Popen(
            cmd, cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).pid

    def _confirm(key: str, prompt: str, yes_label: str = "✅ 确认", no_label: str = "取消"):
        """两段式确认：返回 (yes, no)。调用方先置 session_state['confirm']=key。"""
        if st.session_state.get("confirm") != key:
            return False, False
        st.warning(prompt)
        y, n = st.columns(2)
        ok = y.button(yes_label, key=f"yes_{key}")
        no = n.button(no_label, key=f"no_{key}")
        if ok or no:
            st.session_state.pop("confirm", None)
        return ok, no

    st.subheader("调度器")
    st_state = sched.scheduler_status(data_dir)
    times = resolve_intraday_times(cfg)
    d1, d2, d3 = st.columns(3)
    d1.metric("调度器", st_state)
    d2.metric("暂停状态", "暂停中" if is_paused(store) else "运行中")
    d3.metric("周期频率", f"{len(times)} 轮/日", help="、".join(times) or "—")
    b1, b2 = st.columns(2)
    if st_state == "运行中":
        if b1.button("■ 停止调度器"):
            st.session_state["confirm"] = "stop_sched"
        ok, no = _confirm("stop_sched", "确认停止调度器？停止后不再自动跑周期与推送。",
                          "✅ 确认停止")
        if ok:
            sched.stop_scheduler(data_dir)
            st.success("已停止")
            st.rerun()
        if no:
            st.rerun()
    else:
        if b1.button("▶ 启动调度器（后台）"):
            pid = sched.start_scheduler(data_dir)
            st.success(f"已启动（PID {pid}）")
    with st.expander("调度器日志（最近 15 行）"):
        st.code(sched.scheduler_log_tail(data_dir) or "暂无日志", language=None)

    st.subheader("分轨模型")
    for _p in SCOPES:
        m = active_model(_p)
        if not m:
            st.metric(f"{_label(_p)}", "无 active 模型")
            continue
        mm = _metrics(m.get("metrics_json"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"{_label(_p)} 模型", str(m["model_version"])[-14:])
        c2.metric("训练截止", str(m.get("train_end_date") or "—"))
        c3.metric("IC(test)", _fnum(_first(mm, "ic_test", "ic_valid")))
        c4.metric("AUC", _fnum(_first(mm, "auc_fit", "auc_y_buy")))
    st.caption("完整指标（ic_test/icir_test/auc_fit/target_col/metrics_source）见「成本与模型」页。")

    st.subheader("立即执行")
    busy = running_tasks()
    t1, t2, t3 = st.columns(3)
    if t1.button("立即跑一个周期", disabled=busy.get("cycle", False),
                 help="已有周期在跑（防并发 OOM）" if busy.get("cycle") else "约 5-15 分钟"):
        st.success(f"周期已启动（PID {_launch(['cycle', '--force'])}）")
    if t2.button("立即训练模型", disabled=busy.get("train", False),
                 help="已有训练在跑" if busy.get("train") else "约 30-60 分钟"):
        st.success(f"训练已启动（PID {_launch(['train'])}）")
    if t3.button("运行回测", disabled=busy.get("backtest", False),
                 help="已有回测在跑" if busy.get("backtest") else "约 10-30 分钟"):
        st.success(f"回测已启动（PID {_launch(['backtest'])}）")
    for _k in ("cycle", "train", "backtest"):
        if busy.get(_k):
            st.caption(f"⏳ {_k} 运行中…")

    def _task_progress(task: str, title: str, stale_s: int = 1800) -> None:
        """任务进度。终态只显示 10 分钟；running 且陈旧/进程已死 → 只警告不轮询
        （旧实现无脑 sleep+rerun，进度残留 running 时会把整页锁死）。"""
        from aiq.pipeline.progress import read_progress
        try:
            prog = read_progress(cfg, task)
        except Exception:  # noqa: BLE001
            return
        if not prog:
            return
        age = time.time() - float(prog.get("ts") or 0)
        status = prog.get("status")
        if status != "running" and age > 600:
            return
        if status == "running":
            st.progress(min(float(prog.get("pct") or 0) / 100.0, 1.0),
                        text=f"{title}：{prog.get('phase', '')} {prog.get('msg', '')}"
                             f"（{prog.get('ts_str', '')}）")
            alive = _pid_alive(prog.get("pid")) if prog.get("pid") else False
            if age > stale_s or not alive:
                st.warning(f"⚠ {title} 进度 {int(age // 60)} 分钟未更新且进程不在——"
                           "判定为中断残留，不再轮询。")
            elif os.environ.get("AIQ_PANEL_NO_POLL") not in ("1", "true"):
                time.sleep(10)
                st.rerun()
        elif status == "done":
            st.success(f"{title}完成：{prog.get('msg', '')}（{prog.get('ts_str', '')}）")
        else:
            (st.error if status == "error" else st.info)(
                f"{title}{'失败' if status == 'error' else '跳过'}："
                f"{prog.get('error') or prog.get('msg', '')}")

    _task_progress("cycle", "周期")
    _task_progress("train", "训练")
    _task_progress("backtest", "回测")

    st.subheader("计算频率")
    cur_interval = int(cfg["schedule"].get("intraday_interval_minutes", 30))
    new_interval = st.slider("周期间隔（分钟）", 15, 60, cur_interval, 5,
                             help=f"当前生效：{'、'.join(times)}")
    if st.button("应用频率设置"):
        st.session_state["confirm"] = "interval"
        st.session_state["pending_interval"] = int(new_interval)
    ok, no = _confirm("interval",
                      "确认重写生产 `config.yaml` 的 `schedule.intraday_interval_minutes`？"
                      "（yaml 全量重写会丢失注释；重启调度器生效）", "✅ 确认写入")
    if ok:
        try:
            import yaml
            with CONFIG_PATH.open(encoding="utf-8") as f:
                y_cfg = yaml.safe_load(f) or {}
            y_cfg.setdefault("schedule", {})["intraday_interval_minutes"] = int(
                st.session_state.get("pending_interval", cur_interval))
            y_cfg["schedule"].pop("intraday_times", None)
            with CONFIG_PATH.open("w", encoding="utf-8") as f:
                yaml.safe_dump(y_cfg, f, allow_unicode=True, sort_keys=False)
            st.success("已写入，重启调度器生效。")
        except Exception as e:  # noqa: BLE001
            st.error(f"写入失败：{e}")
    if no:
        st.rerun()

    st.subheader("手动更新")
    u1, u2 = st.columns(2)
    if u1.button("更新行情数据（后台 fetch）"):
        st.success(f"已启动（PID {_launch(['fetch'])}，全市场增量 10-60 分钟）")
    if u2.button("更新新闻/公告（当前信号池）"):
        with st.spinner("抓取中…"):
            try:
                from aiq.data.provider import DataProvider
                pool: list[str] = []
                cid0 = latest_cycle() or ""
                for p in SCOPES:
                    d = cycle_signals(cid0, p)
                    if not d.empty:
                        pool.extend(d["symbol"].tolist()[:20])
                pool = list(dict.fromkeys(pool))[:30]
                prov = DataProvider()
                n = 0
                for sym in pool:
                    ndf = prov.news(sym)
                    if ndf is not None and not ndf.empty:
                        n += len(store.upsert_news(ndf.to_dict("records")))
                st.success(f"新增 {n} 条（{len(pool)} 只）")
            except Exception as e:  # noqa: BLE001
                st.error(f"抓取失败：{e}")

    st.subheader("暂停 / 恢复")
    st.caption("暂停 = 跳过周期与推送，进程保留（同时写 `data\\.aiq_paused` 供巡检脚本识别）。")
    if st.button("⏸ 暂停程序" if not is_paused(store) else "▶ 恢复程序"):
        st.session_state["confirm"] = "toggle_pause"
    _to = not is_paused(store)
    ok, no = _confirm("toggle_pause", "确认" + ("暂停" if _to else "恢复") + "程序？")
    if ok:
        set_paused(store, _to)
        st.success("已暂停" if _to else "已恢复")
        st.rerun()
    if no:
        st.rerun()

    st.subheader("微信扫码登录")
    st.caption("会话失效（-14）时重扫；**扫码后还需在微信里给机器人发一条消息**"
               "生成 context_token，否则主动推送仍发不出。")
    if st.button("生成登录二维码"):
        try:
            from aiq.notify.weixin_login import get_qrcode
            st.session_state["qr"] = get_qrcode()
        except Exception as e:  # noqa: BLE001
            st.error(f"获取二维码失败：{e}")
    if st.session_state.get("qr"):
        _q, _url, _base = st.session_state["qr"]
        st.code(_url, language=None)
        if st.button("我已扫码，确认登录"):
            try:
                from aiq.notify.weixin_login import _update_env_token, check_qrcode_status
                res = check_qrcode_status(_q, _base)
                token = (res.get("credentials") or {}).get("bot_token")
                if res.get("status") == "confirmed" and token:
                    _update_env_token(token)
                    st.success("登录成功，WEIXIN_TOKEN 已写入 .env")
                else:
                    st.info(f"当前状态：{res.get('status')}")
            except Exception as e:  # noqa: BLE001
                st.error(f"确认失败：{e}")

# ---------------------------------------------------------------------------
# 5.5 回测
# ---------------------------------------------------------------------------
with _TabSafe(tab_bt, "回测"):
    with st.expander("运行新回测", expanded=False):
        st.caption("walk-forward：每个决策日用当时已训练完成的模型。"
                   "分轨后建议按轨分别回测（当前引擎按合并池跑）。")
        with st.form("bt_form"):
            c1, c2, c3, c4 = st.columns(4)
            bt_start = c1.date_input("开始", value=pd.Timestamp.now() - pd.Timedelta(days=400))
            bt_end = c2.date_input("结束", value=pd.Timestamp.now())
            bt_k = c3.number_input("top_k", 1, 20, 5)
            bt_min = c4.number_input("min_score", 0.0, 1.0, 0.0, 0.05)
            if st.form_submit_button("运行回测（10-30 分钟）"):
                args = ["backtest", "--start", bt_start.strftime("%Y-%m-%d"),
                        "--end", bt_end.strftime("%Y-%m-%d"), "--top-k", str(int(bt_k))]
                if bt_min:
                    args += ["--min-score", str(float(bt_min))]
                st.info(f"已启动（PID {_launch(args)}）")
    try:
        if _has_profile("backtest_run"):
            bt = pd.DataFrame(store.query(
                "SELECT run_id, start, end, profile, status, metrics_json, model_version, note "
                "FROM backtest_run ORDER BY start DESC LIMIT 10"))
        else:
            bt = pd.DataFrame(store.query(
                "SELECT run_id, start, end, NULL AS profile, status, metrics_json, "
                "model_version, note FROM backtest_run ORDER BY start DESC LIMIT 10"))
    except Exception:  # noqa: BLE001
        bt = pd.DataFrame()
    if bt.empty:
        st.info("暂无回测结果")
    else:
        if SEL != ALL:
            bt = bt[bt["profile"].fillna("legacy").isin([SEL, "legacy"])]
        for i, r in bt.reset_index(drop=True).iterrows():
            met = _metrics(r.get("metrics_json"))
            tr = met.get("total_return")
            head = (f"{'🟢' if isinstance(tr, (int, float)) and tr > 0 else '🔴' if isinstance(tr, (int, float)) else '⚪'} "
                    f"{r['start']} ~ {r['end']}　{_tags(r.get('profile'))}"
                    + (f"　总收益 {float(tr):+.1%}" if isinstance(tr, (int, float)) else "")
                    + (f"　夏普 {float(met['sharpe']):.2f}"
                       if met.get("sharpe") is not None else ""))
            with st.expander(head, expanded=(i == 0)):
                if r.get("note"):
                    st.caption(f"备注：{r['note']}")
                keys = [k for k in ("total_return", "annual_return", "sharpe", "max_drawdown",
                                    "win_rate", "profit_factor", "n_trades",
                                    "benchmark_return", "excess_return") if k in met]
                cols = st.columns(max(len(keys), 1))
                for col, k in zip(cols, keys):
                    v = met[k]
                    col.metric(k, f"{float(v):+.2%}" if isinstance(v, float) and (
                        "return" in k or k == "max_drawdown") else
                               f"{float(v):.3f}" if isinstance(v, float) else str(v))
                try:
                    tdf = pd.DataFrame(store.query(
                        "SELECT ts, symbol, side, price, qty, fee, pnl FROM backtest_trade "
                        "WHERE run_id=? ORDER BY ts", (r["run_id"],)))
                    if not tdf.empty:
                        st.caption(f"成交 {len(tdf)} 笔")
                        st.dataframe(tdf, width="stretch", hide_index=True, height=220)
                except Exception:  # noqa: BLE001
                    pass

# ---------------------------------------------------------------------------
# 5.6 模拟盘（账本）——两本账并列 + 分轨权益曲线
# ---------------------------------------------------------------------------
with _TabSafe(tab_paper, "模拟盘（账本）"):
    st.caption("两本独立账本，**不做加总**。权益曲线按轨分别绘制：`paper_equity` 主键 "
               "(ts, profile)，同一时刻两行，混画会把两条序列连成锯齿。")
    accts = accounts()
    for _pi, _p in enumerate(SCOPES):
        pc = _pcfg(_p)
        cap = _initial_capital(_p)
        _pc_limit = pc["risk_rules"].get("max_positions", "—")
        acct = accts.get(_p) or {}
        total = float(acct.get("total_asset") or 0.0)
        cash = float(acct.get("cash") or 0.0)
        mv = float(acct.get("market_value") or 0.0)
        pos = positions(_p)
        a, b, c, d, e = st.columns(5)
        a.metric(f"{_label(_p)} 总资产", _f(total))
        b.metric("累计收益", f"{(total / cap - 1) * 100:+.2f}%" if cap else "—",
                 help=f"初始 {cap:,.0f} 元")
        c.metric("现金", _f(cash))
        d.metric("市值", _f(mv), help=f"仓位 {(mv / total * 100 if total else 0):.0f}%")
        e.metric("持仓 / 上限", f"{len(pos)} / {_pc_limit}")
        if pos.empty:
            st.caption("本轨暂无持仓。")
        else:
            lp = live_prices(tuple(sorted(pos["symbol"])))
            snap, _ = snapshot_prices()
            pos = pos.copy().reset_index(drop=True)
            pos["现价"] = [lp.get(s) or snap.get(s) or l
                         for s, l in zip(pos["symbol"], pos["last_price"])]
            qty = pd.to_numeric(pos["qty"], errors="coerce").fillna(0.0)
            cost = pd.to_numeric(pos["avg_cost"], errors="coerce")
            px = pd.to_numeric(pos["现价"], errors="coerce")
            peak = pd.to_numeric(pos["peak_price"], errors="coerce")
            pos["市值"] = qty * px
            pos["盈亏"] = (px - cost) * qty
            pos["盈亏%"] = np.where(cost > 0, (px / cost - 1) * 100, np.nan)
            pos["峰值回撤%"] = np.where(peak > 0, (px / peak - 1) * 100, np.nan)
            sl = float(pc["risk_rules"].get("stop_loss_pct", 0.08))
            trail = float(pc["risk_rules"].get("trailing_stop_pct", 0.10))
            pos["止盈线"] = (peak * (1 - trail)).map(
                lambda v: f"{v:,.2f}" if pd.notna(v) else "—")
            pos["止损线"] = (cost * (1 - sl)).map(
                lambda v: f"⚠ {v:,.2f}" if pd.notna(v) else "—")
            now_d = datetime.now().date()
            pos["持有天数"] = [
                (now_d - datetime.strptime(str(x)[:10], "%Y-%m-%d").date()).days if x else None
                for x in pos["buy_date"]]
            show = pd.DataFrame({
                "代码": pos["symbol"], "数量": pos["qty"].astype("Int64"),
                "成本": cost.map(lambda v: f"{v:,.3f}" if pd.notna(v) else "—"),
                "现价": px.map(lambda v: f"{v:,.2f}" if pd.notna(v) else "—"),
                "市值": pos["市值"].map(lambda v: f"{v:,.0f}" if pd.notna(v) else "—"),
                "盈亏": pos["盈亏"].map(lambda v: f"{v:+,.0f}" if pd.notna(v) else "—"),
                "盈亏%": pd.Series(pos["盈亏%"]).map(
                    lambda v: f"{v:+.2f}%" if pd.notna(v) else "—"),
                "峰值回撤%": pd.Series(pos["峰值回撤%"]).map(
                    lambda v: f"{v:+.2f}%" if pd.notna(v) else "—"),
                "止盈线": pos["止盈线"], "止损线": pos["止损线"],
                "持有天数": pos["持有天数"]})
            st.dataframe(_style_pnl(show, ["盈亏%", "峰值回撤%"]), width="stretch",
                         hide_index=True)
            st.caption(f"止损线 = 成本×(1-{sl:.0%})；止盈线 = 峰值×(1-{trail:.0%})"
                       f"（取 `profiles.{_p}.risk_rules`）")
        eq = equity(_p)
        if eq.empty:
            st.info("本轨暂无权益历史（`paper_equity` 每周期落一行，重启后首轮周期开始累积）。")
        else:
            e = eq.copy()
            e["_ts"] = _ts(e["ts"])
            e = e.dropna(subset=["_ts"]).set_index("_ts")
            st.line_chart(e[["total_asset"]], height=230)
            st.caption(f"{_label(_p)} 权益曲线（{e.index[0]:%Y-%m-%d} ~ {e.index[-1]:%Y-%m-%d}，"
                       f"{len(e)} 点）")
        tr = trades(_p, 20)
        if not tr.empty:
            with st.expander(f"{_label(_p)} 最近成交（{len(tr)} 笔）"):
                st.dataframe(tr[["ts", "symbol", "side", "price", "qty", "fee",
                                 "realized_pnl", "cycle_id"]],
                             width="stretch", hide_index=True)
        with st.expander(f"⚙️ {_label(_p)} 账本管理（危险操作需二次确认）"):
            st.caption(f"当前总资产 {total:,.0f} 元。重置只影响**{_label(_p)}**："
                       "清空本轨持仓/成交/权益，现金回到初始资金。")
            if st.button(f"🔄 重置{_label(_p)}账本", key=f"reset_{_p}",
                         disabled=not _write_enabled()):
                st.session_state["confirm"] = f"reset:{_p}"
            ok, no = _confirm(f"reset:{_p}",
                              f"⚠ 确认清空 **{_label(_p)}** 的全部持仓与成交记录？此操作不可撤销"
                              f"（现金回到 {cap:,.0f} 元）。", "✅ 确认重置")
            if ok:
                good, msg = reset_paper(_p, cap)
                (st.success if good else st.error)(msg)
                st.cache_data.clear()
                st.rerun()
            if no:
                st.rerun()
        if _pi < len(SCOPES) - 1:
            st.divider()
    if SEL == ALL and len(SCOPES) > 1:
        st.subheader("两轨归一化对比（起点 = 1）")
        ser: dict[str, pd.Series] = {}
        for p in SCOPES:
            e = equity(p)
            if e.empty:
                continue
            e = e.copy()
            e["_ts"] = _ts(e["ts"])
            e = e.dropna(subset=["_ts"]).sort_values("_ts")
            base = float(e["total_asset"].iloc[0]) or 1.0
            ser[_label(p)] = pd.Series(e["total_asset"].to_numpy() / base, index=e["_ts"])
        if len(ser) >= 2:
            st.line_chart(pd.DataFrame(ser), height=250)
        else:
            st.caption("两轨权益历史尚不完整，暂不对比。")

# ---------------------------------------------------------------------------
# 5.7 手动交易（记到指定轨，二次确认）
# ---------------------------------------------------------------------------
with _TabSafe(tab_manual, "手动交易"):
    st.caption("记账写入**所选轨道**的 paper_position / paper_trade / paper_account，"
               "用于把真实持仓纳入系统风控监控（止盈/止损/MA/事件）。")
    if SEL == ALL:
        st.warning("当前为「全部」：手动记账必须指定轨道（否则会串账）。")
    trade_profile = SEL if SEL != ALL else st.selectbox(
        "记账轨道", PROFILE_KEYS, format_func=_label, key="manual_profile")
    names = instrument_names()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 记录买入")
        with st.form("manual_buy"):
            sym_in = st.text_input("代码（6 位）", "", max_chars=6)
            sym = sym_in.strip().zfill(6) if sym_in.strip() else ""
            if sym:
                if sym not in names:
                    st.warning("代码不在 instrument 表")
                else:
                    st.caption(f"{sym} {names.get(sym, '')}")
                    try:
                        belongs = profile_of_symbol(sym, cfg)
                        if belongs != trade_profile:
                            st.warning(f"该代码属「{_label(belongs)}」轨，"
                                       f"记到「{_label(trade_profile)}」会造成轨归属错乱。")
                    except Exception:  # noqa: BLE001
                        pass
            qty = st.number_input("数量（股）", min_value=100, step=100, value=100)
            price = st.number_input("价格（元）", min_value=0.01, step=0.01, value=10.0)
            fee = st.number_input("费用（元）", min_value=0.0, step=1.0, value=0.0)
            bdate = st.date_input("买入日期", value=None)
            if st.form_submit_button("记录买入", disabled=not _write_enabled()):
                if not sym or sym not in names:
                    st.error("请输入有效的 6 位代码")
                else:
                    ok_, msg = record_manual_trade(
                        trade_profile, "buy", sym, int(qty), float(price), float(fee),
                        (bdate or datetime.now().date()).isoformat())
                    (st.success if ok_ else st.error)(msg)
                    if ok_:
                        st.cache_data.clear()
                        st.rerun()
    with c2:
        st.markdown("#### 记录卖出")
        pos = positions(trade_profile)
        if pos.empty:
            st.info("本轨无持仓")
        else:
            with st.form("manual_sell"):
                opts = {f"{r['symbol']} {names.get(r['symbol'], '')} (持仓 {int(r['qty'])})":
                        dict(r) for _, r in pos.iterrows()}
                pick = st.selectbox("选择持仓", list(opts))
                row = opts[pick]
                _q = int(row["qty"])
                sq = st.number_input("卖出数量", min_value=min(100, _q), max_value=_q,
                                     step=100, value=_q)
                sp = st.number_input("卖出价格（元）", min_value=0.01, step=0.01,
                                     value=round(float(row["avg_cost"]), 2))
                sf = st.number_input("卖出费用（元）", min_value=0.0, step=1.0, value=0.0)
                sdate = st.date_input("卖出日期", value=None)
                if st.form_submit_button("记录卖出", disabled=not _write_enabled()):
                    ok_, msg = record_manual_trade(
                        trade_profile, "sell", row["symbol"], int(sq), float(sp), float(sf),
                        (sdate or datetime.now().date()).isoformat())
                    (st.success if ok_ else st.error)(msg)
                    if ok_:
                        st.cache_data.clear()
                        st.rerun()

    st.markdown("#### 手动交易历史")
    hist = []
    for p in ([trade_profile] if trade_profile else SCOPES):
        h = trades(p, 40)
        if not h.empty:
            h = h.copy()
            h["轨道"] = _label(p)
            hist.append(h)
    if hist:
        h = pd.concat(hist).sort_values("ts", ascending=False)
        h = h[h["cycle_id"].astype(str).str.startswith("manual", na=False)].head(50)
        if h.empty:
            st.caption("暂无手动交易记录")
        else:
            h["方向"] = h["side"].map({"buy": "买入", "sell": "卖出"})
            st.dataframe(h[["ts", "轨道", "symbol", "方向", "price", "qty", "fee",
                            "realized_pnl"]], width="stretch", hide_index=True)
    else:
        st.caption("暂无手动交易记录")

# ---------------------------------------------------------------------------
# 5.8 成本与模型（LLM 成本全局 + 模型时间线分轨）
# ---------------------------------------------------------------------------
with _TabSafe(tab_cost, "成本与模型"):
    st.subheader("LLM 成本（全局；`llm_cost_daily` 无 profile 列）")
    costs = pd.DataFrame()
    try:
        costs = pd.DataFrame(store.query(
            "SELECT date, model, prompt_tokens, completion_tokens, cost_rmb, calls "
            "FROM llm_cost_daily ORDER BY date DESC LIMIT 30"))
    except Exception:  # noqa: BLE001
        pass
    if costs.empty:
        st.info("暂无成本记录（DeepSeek 调用后自动统计）")
    else:
        budget = float((cfg.get("llm") or {}).get("daily_budget_rmb", 0.0))
        today = datetime.now().strftime("%Y-%m-%d")
        t_cost = float(costs.loc[costs["date"] == today, "cost_rmb"].sum())
        last_date = costs["date"].max()
        last_cost = float(costs.loc[costs["date"] == last_date, "cost_rmb"].sum())
        a, b, c = st.columns(3)
        a.metric("今日花费", f"{t_cost:.3f} 元" if t_cost else "今日无调用",
                 help="按今日日期精确匹配（旧实现取 max(date)，停摆期会把旧日期当今日）")
        b.metric(f"最近有数据日（{last_date}）", f"{last_cost:.3f} 元")
        c.metric("近 30 天累计", f"{costs['cost_rmb'].sum():.2f} 元",
                 help=f"每日预算 {budget:.1f} 元" if budget > 0 else "未设预算")
        st.dataframe(costs, width="stretch", hide_index=True)

    st.subheader("模型时间线（分轨）")
    st.caption("`profile` 空 = 分轨前的并集/legacy 模型。`ic_test/icir_test/auc_fit` 来自"
               "离线评估段；`metrics_source=offline_eval_fast_lower_bound` 表示 fast 路径"
               "缺上下文特征，为**保守下界**。")
    md = models("lgb")
    if md.empty:
        st.info("暂无模型")
    else:
        rows = []
        for _, r in md.iterrows():
            met = _metrics(r.get("metrics_json"))
            rows.append({
                "轨道": _tags(r.get("profile")),
                "模型": r["model_version"],
                "regime": r.get("regime") or "—",
                "状态": r.get("status") or "—",
                "训练时间": str(r.get("trained_at"))[:16],
                "训练截止": r.get("train_end_date") or "—",
                "ic_test": _first(met, "ic_test", "ic_valid"),
                "icir_test": _first(met, "icir_test", "icir_valid"),
                "auc_fit": _first(met, "auc_fit", "auc_y_buy"),
                "target_col": met.get("target_col") or "—",
                "metrics_source": met.get("metrics_source") or "—",
                "test_days": met.get("test_days"),
                "备注": (met.get("note") or "")[:70],
            })
        mdf = pd.DataFrame(rows)
        if SEL != ALL:
            mdf = mdf[(mdf["轨道"] == _label(SEL)) | (mdf["轨道"].str.startswith("—"))]
        st.dataframe(mdf, width="stretch", hide_index=True, height=400)

    st.subheader("样本外 IC（按需计算，不进首屏）")
    st.caption("旧实现在首屏重算 IC（7 秒/帧，且看的是 legacy 并集模型）。"
               "现在改为按钮触发 + 会话缓存，默认显示离线评估值。")
    for _p in SCOPES:
        m = active_model(_p)
        if not m:
            continue
        mm = _metrics(m.get("metrics_json"))
        key = f"ic:{m['model_version']}"
        cc1, cc2 = st.columns([1, 3])
        if cc1.button(f"计算 {_label(_p)} 实时 IC", key=f"icbtn:{_p}"):
            with st.spinner("计算中（约 5-10 秒）…"):
                try:
                    from aiq.pipeline.auto import compute_ic
                    st.session_state[key] = compute_ic(
                        store, m["model_version"], int(cfg["ml"]["label_h"]))
                except Exception as e:  # noqa: BLE001
                    st.session_state[key] = {"error": str(e)}
        ic = st.session_state.get(key)
        if ic:
            if ic.get("error"):
                cc2.warning(f"计算失败：{ic['error']}")
            else:
                cc2.info(f"实时 IC={ic.get('ic_mean', float('nan')):.4f}　"
                         f"ICIR={ic.get('icir', float('nan')):.2f}　"
                         f"（{ic.get('n_days', '?')} 天）")
        else:
            cc2.caption(f"离线评估：ic_test={_fnum(_first(mm, 'ic_test', 'ic_valid'), 4)}　"
                        f"icir_test={_fnum(_first(mm, 'icir_test', 'icir_valid'), 2)}　"
                        f"auc_fit={_fnum(_first(mm, 'auc_fit', 'auc_y_buy'), 4)}")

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
            st.json({k: v for k, v in res.items() if k not in ("errors", "warnings")})
        except Exception as e:  # noqa: BLE001
            st.error(f"自检失败：{e}")

# ---------------------------------------------------------------------------
# 5.9 运行日志
# ---------------------------------------------------------------------------
with _TabSafe(tab_log, "运行日志"):
    cyc = pd.DataFrame()
    try:
        if _has_profile("cycle_log"):
            cyc = pd.DataFrame(store.query(
                "SELECT cycle_id, ts, duration_ms, n_universe, n_recs, status, error, profile "
                "FROM cycle_log ORDER BY ts DESC LIMIT 200"))
        else:
            cyc = pd.DataFrame(store.query(
                "SELECT cycle_id, ts, duration_ms, n_universe, n_recs, status, error "
                "FROM cycle_log ORDER BY ts DESC LIMIT 200"))
            cyc["profile"] = None
    except Exception:  # noqa: BLE001
        pass
    err_only = st.toggle("只看异常（error / skip）", value=False)
    if not cyc.empty:
        cyc["轨道"] = cyc["profile"].map(_tags)
        if _has_profile("signal") and cyc["profile"].isna().all():
            ids = cyc["cycle_id"].head(40).tolist()
            try:
                ph = ",".join("?" * len(ids))
                got = store.query(
                    f"SELECT cycle_id, GROUP_CONCAT(DISTINCT profile) AS ps FROM signal "
                    f"WHERE cycle_id IN ({ph}) GROUP BY cycle_id", tuple(ids))
                m = {r["cycle_id"]: (r["ps"] or "") for r in got}
                cyc["轨道"] = cyc["cycle_id"].map(
                    lambda c: (m.get(c) or "").replace("star", "科创板").replace(
                        "main", "普通A股") or "—（cycle_log.profile 未写）")
            except Exception:  # noqa: BLE001
                pass
        cyc["状态"] = cyc["status"].astype(str).map(
            {"ok": "✅ ok", "error": "❌ error", "skip": "⚠ skip"}).fillna(cyc["status"])
        if err_only:
            cyc = cyc[cyc["status"].astype(str) != "ok"]
        if SEL != ALL:
            lab = _label(SEL)
            keep = cyc["轨道"].astype(str).str.contains(lab, regex=False) | \
                ~cyc["轨道"].astype(str).str.contains("科创板|普通A股", regex=True)
            cyc = cyc[keep]
    st.subheader("周期日志（最近 200 条）")
    if cyc.empty:
        st.caption("暂无周期日志")
    else:
        cols = [c for c in ("ts", "轨道", "状态", "n_universe", "n_recs", "duration_ms",
                            "cycle_id", "error") if c in cyc.columns]
        st.dataframe(cyc[cols], width="stretch", height=380, hide_index=True)
        st.caption("注：`cycle_log.profile` 目前由 aiq 侧写 NULL（已知缺口），"
                   "表中「轨道」列由上表 `signal.profile` 反推。")
    pl = pd.DataFrame()
    try:
        pl = pd.DataFrame(store.query(
            "SELECT ts, channel, status, title FROM push_log ORDER BY ts DESC LIMIT 20"))
    except Exception:  # noqa: BLE001
        pass
    if not pl.empty:
        st.subheader("推送记录（全局；`push_log` 无 profile 列）")
        st.dataframe(pl, width="stretch", hide_index=True)

# 自动刷新（放最后，避免打断渲染）
if auto_refresh:
    time.sleep(60)
    st.rerun()
