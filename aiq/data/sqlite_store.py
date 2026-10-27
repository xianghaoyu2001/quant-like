"""SQLite 存储层（WAL 模式）。全部数据读写经此模块，便于统一版本与事务。"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 数据源「价格基」分类（日线覆盖闸门用；**显式集合，不做字符串启发式**）
# ---------------------------------------------------------------------------
# 前复权（调整版）：eastmoney=akshare 东财 qfq；sina=akshare 新浪 qfq；
# tencent=ifzq qfq；baostock/baostock_qfq=baostock adjustflag=2（前复权）。
# 不复权（原始版）：sina_raw=quotes.sina.cn 直连，**无复权**（provider 里显式标注）。
# 未登记的源（未来新增）→ 两类都不属于，只允许"同源更新"，即安全默认。
ADJUSTED_SOURCES = frozenset({"eastmoney", "sina", "tencent", "baostock", "baostock_qfq"})
RAW_SOURCES = frozenset({"sina_raw"})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS instrument(
    symbol TEXT PRIMARY KEY,
    name TEXT, board TEXT, list_date TEXT, delist_date TEXT NULL,
    is_st INTEGER DEFAULT 0, status TEXT DEFAULT 'active'
);
CREATE TABLE IF NOT EXISTS daily_bar(
    symbol TEXT NOT NULL, trade_date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL,
    volume REAL, amount REAL,
    limit_up REAL, limit_down REAL, suspended INTEGER DEFAULT 0,
    data_version TEXT NOT NULL,
    source TEXT DEFAULT 'eastmoney',
    PRIMARY KEY(symbol, trade_date, data_version)
);
CREATE INDEX IF NOT EXISTS idx_daily_bar_sym_date ON daily_bar(symbol, trade_date);
CREATE TABLE IF NOT EXISTS realtime_snapshot(
    symbol TEXT NOT NULL, ts TEXT NOT NULL,
    price REAL, change_pct REAL, volume REAL, amount REAL,
    pe REAL, pb REAL, turnover_rate REAL, market_cap REAL, total_cap REAL,
    PRIMARY KEY(symbol, ts)
);
CREATE TABLE IF NOT EXISTS feature_table(
    symbol TEXT NOT NULL, date TEXT NOT NULL,
    feature_version TEXT NOT NULL, features_json TEXT NOT NULL,
    PRIMARY KEY(symbol, date, feature_version)
);
CREATE TABLE IF NOT EXISTS prediction(
    symbol TEXT NOT NULL, date TEXT NOT NULL,
    model_version TEXT NOT NULL, prob_buy REAL, score REAL, rank INTEGER, ts TEXT,
    PRIMARY KEY(symbol, date, model_version)
);
CREATE TABLE IF NOT EXISTS news(
    news_id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL, title TEXT, content TEXT,
    publish_time TEXT NOT NULL, source TEXT, url TEXT,
    UNIQUE(symbol, url)
);
CREATE TABLE IF NOT EXISTS news_sentiment(
    news_id INTEGER NOT NULL, model_version TEXT NOT NULL,
    label TEXT, score REAL, reason TEXT, llm_tokens INTEGER, latency_ms REAL,
    PRIMARY KEY(news_id, model_version)
);
CREATE TABLE IF NOT EXISTS fundamental(
    symbol TEXT NOT NULL, announce_date TEXT NOT NULL, report_date TEXT,
    pe REAL, pb REAL, market_cap REAL, total_cap REAL, turnover_rate REAL,
    roe REAL, net_profit_yoy REAL, revenue_yoy REAL, dividend_yield REAL,
    data_version TEXT NOT NULL,
    PRIMARY KEY(symbol, announce_date, data_version)
);
CREATE TABLE IF NOT EXISTS signal(
    cycle_id TEXT NOT NULL, ts TEXT NOT NULL, symbol TEXT NOT NULL,
    ml_score REAL, news_score REAL, rl_weight REAL,
    final_score REAL, action TEXT, confidence REAL,
    is_candidate INTEGER DEFAULT 0, raw_score REAL,
    reasons TEXT, profile TEXT
);
CREATE TABLE IF NOT EXISTS recommendation(
    cycle_id TEXT NOT NULL, ts TEXT NOT NULL, symbol TEXT NOT NULL,
    action TEXT, ref_price REAL, target_qty REAL,
    confidence REAL, reasons_json TEXT,
    pushed_flag INTEGER DEFAULT 0, push_channel TEXT, profile TEXT
);
CREATE TABLE IF NOT EXISTS agent_verdict(
    cycle_id TEXT NOT NULL, ts TEXT NOT NULL, symbol TEXT NOT NULL,
    action TEXT, conviction REAL, reasoning TEXT,
    analyst_note TEXT, researcher_note TEXT, trader_note TEXT, risk_note TEXT,
    context TEXT,
    PRIMARY KEY(cycle_id, symbol)
);
CREATE TABLE IF NOT EXISTS paper_account(
    id INTEGER PRIMARY KEY, name TEXT, cash REAL, market_value REAL,
    total_asset REAL, updated_at TEXT, profile TEXT
);
-- P0（2026-10-23）：主键必须含 profile —— 板块双轨下两本账在同一时刻各写一行，
-- 旧主键 PRIMARY KEY(ts) 会让后写的轨覆盖先写的轨（新建库实测 6 行只剩 3 行）。
CREATE TABLE IF NOT EXISTS paper_equity(
    ts TEXT NOT NULL, cash REAL, market_value REAL, total_asset REAL,
    profile TEXT NOT NULL DEFAULT 'legacy',
    PRIMARY KEY(ts, profile)
);
-- P0（2026-10-24 生产实证）：主键必须含 profile。旧定义 `symbol TEXT PRIMARY KEY`
-- 让两轨持有同一只股票时 INSERT 撞主键 → _persist_positions 的事务整体回滚 →
-- **持仓静默丢失**，而 record_trade 的成交已提交 → 现金扣了、持仓没了。
-- 实测：paper_trade 有 1 笔买入(300979)、cash 从 70 万减到 61.8 万，
-- 但 paper_position 是 0 行。
CREATE TABLE IF NOT EXISTS paper_position(
    symbol TEXT, qty INTEGER, available_qty INTEGER,
    avg_cost REAL, last_price REAL, realized_pnl REAL,
    buy_date TEXT, peak_price REAL, profile TEXT,
    PRIMARY KEY(symbol, profile)
);
CREATE TABLE IF NOT EXISTS paper_trade(
    trade_id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
    symbol TEXT NOT NULL, side TEXT, price REAL, qty INTEGER,
    fee REAL, cash_after REAL, realized_pnl REAL, cycle_id TEXT, profile TEXT
);
-- P（2026-08-05）：手动交易峰值存档——卖出清仓时保留 peak_price/buy_date，
-- 重买（记账还原）时恢复，避免"卖→买回"丢失持仓期峰值（止盈线失真）
-- 同上：双轨下同一 symbol 可能两轨都有持仓，主键必须含 profile
CREATE TABLE IF NOT EXISTS position_archive(
    symbol TEXT, peak_price REAL, buy_date TEXT, closed_at TEXT, profile TEXT,
    PRIMARY KEY(symbol, profile)
);
CREATE TABLE IF NOT EXISTS backtest_run(
    run_id TEXT PRIMARY KEY, config_json TEXT,
    data_version TEXT, feature_version TEXT, model_version TEXT,
    start TEXT, end TEXT, metrics_json TEXT, status TEXT,
    curve_json TEXT
);
CREATE TABLE IF NOT EXISTS backtest_trade(
    run_id TEXT NOT NULL, ts TEXT NOT NULL, symbol TEXT NOT NULL,
    side TEXT, price REAL, qty INTEGER, fee REAL, pnl REAL
);
CREATE TABLE IF NOT EXISTS backtest_position(
    run_id TEXT NOT NULL, ts TEXT NOT NULL, symbol TEXT NOT NULL,
    qty INTEGER, price REAL, market_value REAL
);
CREATE TABLE IF NOT EXISTS model_registry(
    model_version TEXT PRIMARY KEY, kind TEXT, path TEXT,
    trained_at TEXT, params_json TEXT, metrics_json TEXT, train_end_date TEXT
);
CREATE TABLE IF NOT EXISTS push_log(
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
    channel TEXT, title TEXT, text_hash TEXT, status TEXT, quota_used INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS cycle_log(
    cycle_id TEXT PRIMARY KEY, ts TEXT NOT NULL, duration_ms REAL,
    n_universe INTEGER, n_recs INTEGER, status TEXT, error TEXT
);
CREATE TABLE IF NOT EXISTS app_state(
    k TEXT PRIMARY KEY, v TEXT
);
CREATE TABLE IF NOT EXISTS fund_flow_daily(
    trade_date TEXT NOT NULL, symbol TEXT NOT NULL,
    main_net REAL, super_large_net REAL, large_net REAL,
    change_pct REAL, turnover_rate REAL, amount REAL,
    source TEXT DEFAULT 'sina',
    PRIMARY KEY(trade_date, symbol)
);
CREATE TABLE IF NOT EXISTS limit_up_pool(
    trade_date TEXT NOT NULL, symbol TEXT NOT NULL,
    change_pct REAL, latest_price REAL, turnover_rate REAL,
    first_limit_time TEXT, last_limit_time TEXT, open_times INTEGER,
    limit_stat TEXT, flow_amt REAL, is_zt INTEGER DEFAULT 0,
    PRIMARY KEY(trade_date, symbol)
);
CREATE TABLE IF NOT EXISTS lhb_record(
    trade_date TEXT NOT NULL, symbol TEXT NOT NULL,
    name TEXT, change_pct REAL, close_price REAL,
    net_buy REAL, buy_amt REAL, sell_amt REAL,
    PRIMARY KEY(trade_date, symbol)
);
CREATE TABLE IF NOT EXISTS llm_cost_daily(
    date TEXT NOT NULL, model TEXT NOT NULL,
    prompt_tokens INTEGER DEFAULT 0, completion_tokens INTEGER DEFAULT 0,
    cost_rmb REAL DEFAULT 0, calls INTEGER DEFAULT 0,
    PRIMARY KEY(date, model)
);
CREATE TABLE IF NOT EXISTS alert_log(
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
    kind TEXT, symbol TEXT, title TEXT, text TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS snapshot_daily_agg(
    trade_date TEXT NOT NULL, symbol TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL,
    avg_price REAL, volume REAL, amount REAL,
    n_snapshots INTEGER, PRIMARY KEY(trade_date, symbol)
);
CREATE TABLE IF NOT EXISTS forecast_event(
    symbol TEXT NOT NULL, announce_date TEXT NOT NULL, report_date TEXT,
    forecast_type TEXT, net_profit_min REAL, net_profit_max REAL,
    change_pct_min REAL, change_pct_max REAL, summary TEXT,
    PRIMARY KEY(symbol, announce_date, report_date)
);
CREATE TABLE IF NOT EXISTS unlock_event(
    symbol TEXT NOT NULL, unlock_date TEXT NOT NULL,
    shares REAL, ratio REAL, market_value REAL,
    PRIMARY KEY(symbol, unlock_date)
);
CREATE TABLE IF NOT EXISTS reduce_event(
    symbol TEXT NOT NULL, announce_date TEXT NOT NULL,
    holder TEXT, shares REAL, ratio REAL, price REAL,
    PRIMARY KEY(symbol, announce_date, holder)
);
CREATE TABLE IF NOT EXISTS daily_valuation(
    symbol TEXT NOT NULL, trade_date TEXT NOT NULL,
    pe_ttm REAL, pb_mrq REAL, ps_ttm REAL, turnover_rate REAL,
    market_cap REAL,
    data_version TEXT NOT NULL,
    PRIMARY KEY(symbol, trade_date, data_version)
);
"""


class SqliteStore:
    """线程安全的 SQLite 封装。所有表读写走这里。"""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        # P：并发读（面板）与写（调度器）并存时的吞吐/锁优化
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA cache_size=-65536")        # 64MB 页缓存
        self._conn.execute("PRAGMA mmap_size=268435456")      # 256MB mmap 读
        self._conn.execute("PRAGMA temp_store=MEMORY")
        with self._lock:
            self._conn.executescript(_SCHEMA)
            # 旧库迁移：signal.is_candidate（相对排名兜底候选标记）
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(signal)")}
            if "is_candidate" not in cols:
                self._conn.execute(
                    "ALTER TABLE signal ADD COLUMN is_candidate INTEGER DEFAULT 0")
            # 旧库迁移：signal.reasons（候选被拒原因展示，面板 A+B）
            if "reasons" not in cols:
                try:
                    self._conn.execute("ALTER TABLE signal ADD COLUMN reasons TEXT")
                except sqlite3.OperationalError:
                    pass  # 并发竞态已存在
            # 兼容旧库：backtest_run 补 curve_json 列（保存净值曲线）
            try:
                self._conn.execute("ALTER TABLE backtest_run ADD COLUMN curve_json TEXT")
            except sqlite3.OperationalError:
                pass  # 列已存在
            # 兼容旧库：daily_bar 补 source 列（数据源标记，防不同源混写）
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(daily_bar)")}
            if "source" not in cols:
                self._conn.execute(
                    "ALTER TABLE daily_bar ADD COLUMN source TEXT DEFAULT 'eastmoney'")
            # 兼容旧库：instrument 补 industry 列（行业中性化，P1-7）
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(instrument)")}
            if "industry" not in cols:
                self._conn.execute("ALTER TABLE instrument ADD COLUMN industry TEXT")
            # 兼容旧库：paper_position 补 buy_date/peak_price（持仓生命周期规则，P0-4）
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(paper_position)")}
            if "buy_date" not in cols:
                self._conn.execute("ALTER TABLE paper_position ADD COLUMN buy_date TEXT")
            if "peak_price" not in cols:
                self._conn.execute("ALTER TABLE paper_position ADD COLUMN peak_price REAL")
            # P0（2026-10-24 生产实证）：主键缺 profile → 双轨撞键丢持仓。
            # SQLite 不能 ALTER 主键 → 重建表（保留数据，profile 缺失填 legacy）。
            self._migrate_pos_pk()
            # 兼容旧库：signal 补 raw_score 列（模型原始分——绝对阈值防归一化漂移误判）
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(signal)")}
            if "raw_score" not in cols:
                self._conn.execute("ALTER TABLE signal ADD COLUMN raw_score REAL")
            # 兼容旧库：agent_verdict 补 context 列（辩论输入上下文，P 需求）
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(agent_verdict)")}
            if "context" not in cols:
                self._conn.execute("ALTER TABLE agent_verdict ADD COLUMN context TEXT")
            # 兼容旧库：model_registry 补 status 列（active/retired——退役机制，
            # 2026-08-04 三路审计 H4：退化校准器模型须退出实盘但保留 artifact 供
            # walk-forward 历史回放；latest_model 过滤 retired）
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(model_registry)")}
            if "status" not in cols:
                self._conn.execute(
                    "ALTER TABLE model_registry ADD COLUMN status TEXT DEFAULT 'active'")
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(prediction)")}
            if "ts" not in cols:
                self._conn.execute("ALTER TABLE prediction ADD COLUMN ts TEXT")
            # 兼容旧库：model_registry 补 regime 列（分 regime 训练——牛/熊/震荡各训
            # 一个模型，推理按 regime 选；旧库无列视为 None=全市场单模型）
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(model_registry)")}
            if "regime" not in cols:
                self._conn.execute(
                    "ALTER TABLE model_registry ADD COLUMN regime TEXT")
            # 兼容旧库：model_registry 补 profile 列（分轨模型注册，2026-10-22：
            # 普通 A 股 / 科创板等轨道各一套模型）。迁移脚本由另一任务负责，
            # 此处按本仓库 status/regime 的既有惯例做幂等兜底（列已存在则跳过），
            # 保证写入/读取代码在新旧库上都能工作。
            if "profile" not in cols:
                try:
                    self._conn.execute(
                        "ALTER TABLE model_registry ADD COLUMN profile TEXT")
                except sqlite3.OperationalError:
                    pass  # 并发已加列 / 表被重建
            # 兼容旧库：daily_valuation 补 market_cap 列（流通市值 = close ×
            # outstanding_share，新浪日线接口提供；fundamental.market_cap 全 NULL 的替代）
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(daily_valuation)")}
            if "market_cap" not in cols:
                try:
                    self._conn.execute(
                        "ALTER TABLE daily_valuation ADD COLUMN market_cap REAL")
                except sqlite3.OperationalError:
                    pass  # 表尚不存在或并发已加
            # 兼容旧库：fund_flow_daily 补 source 列（口径来源标记：'sina'=新浪主力净额
            # r0+r1 / 'ths'=同花顺总净额）。
            # P（2026-10-23 A 审计 P1-3）：两个口径曾混写同一列 main_net 且无任何标记 ——
            # 2026-09-14 日更切到同花顺后，super_large_net 覆盖率从 100% 掉到 0%，
            # 跨期口径断裂只能靠翻代码猜。加列后写入方必须显式标注来源。
            # DEFAULT 'sina'：截至 2026-10-23 全表已统一为新浪口径（见 A_fixes.md §5），
            # `ADD COLUMN ... DEFAULT` 在 SQLite 里是纯元数据操作（630 万行也秒级，不重写行）。
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(fund_flow_daily)")}
            if "source" not in cols:
                try:
                    self._conn.execute(
                        "ALTER TABLE fund_flow_daily ADD COLUMN source TEXT DEFAULT 'sina'")
                except sqlite3.OperationalError:
                    pass  # 表尚不存在或并发已加
            # ---- P0（2026-10-23 面板 team 反馈）板块双轨的库级迁移 ----
            # 根因：生产库是脚本手工迁移成"各表带 profile 列 + paper_equity
            # PK(ts,profile)"的，但 `_SCHEMA` 里没有 → **新建库**（aiq init /
            # 新机便携包）上两轨同一时刻的权益行会互相覆盖（实测插 6 行只剩 3 行）。
            # 这里做成与 status/regime 同款幂等兜底：旧库自动升级、新库直接由
            # _SCHEMA 建好，两条路径收敛。
            for _t in ("signal", "recommendation", "prediction", "paper_account",
                       "paper_position", "paper_trade", "cycle_log",
                       "backtest_run", "model_registry"):
                try:
                    _c = {r[1] for r in self._conn.execute(f"PRAGMA table_info({_t})")}
                except sqlite3.OperationalError:
                    continue
                if _c and "profile" not in _c:
                    try:
                        self._conn.execute(f"ALTER TABLE {_t} ADD COLUMN profile TEXT")
                    except sqlite3.OperationalError:
                        pass
            # paper_equity 主键无法 ALTER，必须重建（仅在仍是 PK(ts) 时执行一次）
            try:
                _info = list(self._conn.execute("PRAGMA table_info(paper_equity)"))
                _pk = [r[1] for r in _info if r[5] > 0]
                if _pk == ["ts"]:
                    self._conn.execute("ALTER TABLE paper_equity RENAME TO _pe_old")
                    self._conn.execute(
                        "CREATE TABLE paper_equity(ts TEXT NOT NULL, cash REAL, "
                        "market_value REAL, total_asset REAL, "
                        "profile TEXT NOT NULL DEFAULT 'legacy', "
                        "PRIMARY KEY(ts, profile))")
                    self._conn.execute(
                        "INSERT INTO paper_equity(ts,cash,market_value,total_asset,profile) "
                        "SELECT ts,cash,market_value,total_asset,"
                        "COALESCE(profile,'legacy') FROM _pe_old")
                    self._conn.execute("DROP TABLE _pe_old")
            except sqlite3.OperationalError:
                pass
            # 分轨/as-of 查询索引：现有索引都是 symbol 前缀，`MAX(trade_date)` 与
            # `WHERE trade_date=?`（FeatureStage 的数据末日判定，审计 A 实测 841ms
            # 全表扫）用不上。首次创建约 30~60s，之后 IF NOT EXISTS 秒回。
            for _ddl in (
                "CREATE INDEX IF NOT EXISTS idx_daily_bar_date ON daily_bar(trade_date)",
                "CREATE INDEX IF NOT EXISTS idx_daily_val_date ON daily_valuation(trade_date)",
            # P2-3（2026-10-25 审查）：估值新鲜度自检要 `MAX(trade_date) WHERE
            # data_version=? AND pe_ttm IS NOT NULL`。普通索引无法同时服务
            # data_version + pe_ttm IS NOT NULL → 退化成 666 万行全表 SCAN（实测
            # 8.2s，期间持全局 RLock 阻塞所有读写）。部分索引把索引本身限定在
            # 有 pe_ttm 的行上，MAX 变成一次索引尾部 seek。
            "CREATE INDEX IF NOT EXISTS idx_daily_val_pe_date "
            "ON daily_valuation(data_version, trade_date) WHERE pe_ttm IS NOT NULL",
                "CREATE INDEX IF NOT EXISTS idx_signal_profile_ts ON signal(profile, ts)",
                "CREATE INDEX IF NOT EXISTS idx_reco_profile_ts ON recommendation(profile, ts)",
                "CREATE INDEX IF NOT EXISTS idx_model_profile ON model_registry(profile, kind, trained_at)",
            ):
                try:
                    self._conn.execute(_ddl)
                except sqlite3.OperationalError:
                    pass
            # P（2026-08-04 审计 DL#3）：fundamental 主键缺 report_date——announce_date
            # 是推导值（报告期+2/4 个月），同报表重复行 1106 组。重建表：主键改
            # (symbol, report_date, data_version)，announce_date 保留普通列（as-of 过滤用）。
            try:
                _pk = [r[1] for r in self._conn.execute("PRAGMA table_info(fundamental)")
                       if r[5] > 0]
                _has_rd = "report_date" in {r[1] for r in self._conn.execute(
                    "PRAGMA table_info(fundamental)")}
                if _has_rd and _pk == ["symbol", "announce_date", "data_version"]:
                    self._conn.execute("ALTER TABLE fundamental RENAME TO fundamental_old")
                    self._conn.execute(
                        "CREATE TABLE fundamental("
                        "symbol TEXT NOT NULL, announce_date TEXT NOT NULL,"
                        "report_date TEXT, pe REAL, pb REAL, roe REAL,"
                        "net_profit_yoy REAL, revenue_yoy REAL, dividend_yield REAL,"
                        "market_cap REAL, total_cap REAL, turnover_rate REAL,"
                        "data_version TEXT NOT NULL,"
                        "PRIMARY KEY(symbol, report_date, data_version))")
                    self._conn.execute(
                        "INSERT INTO fundamental(symbol, announce_date, report_date, pe, pb, "
                        "roe, net_profit_yoy, revenue_yoy, dividend_yield, market_cap, "
                        "total_cap, turnover_rate, data_version) "
                        "SELECT symbol, MAX(announce_date), report_date, "
                        "MAX(pe), MAX(pb), MAX(roe), MAX(net_profit_yoy), MAX(revenue_yoy), "
                        "MAX(dividend_yield), MAX(market_cap), MAX(total_cap), "
                        "MAX(turnover_rate), data_version FROM fundamental_old "
                        "WHERE report_date IS NOT NULL "
                        "GROUP BY symbol, report_date, data_version")
                    self._conn.execute("DROP TABLE fundamental_old")
                    print("fundamental 表已重建：主键含 report_date（去重）")
            except Exception as _e:  # noqa: BLE001
                print(f"fundamental 主键迁移失败（跳过）: {_e}")
            # P：面板/调度高频查询索引（signal 全表扫、回测明细、快照 MAX(ts)、
            # 预测按模型+日期过滤、新闻/裁定按时间范围）
            for _idx in (
                "CREATE INDEX IF NOT EXISTS idx_signal_cycle ON signal(cycle_id)",
                "CREATE INDEX IF NOT EXISTS idx_signal_sym_cycle ON signal(symbol, cycle_id)",
                "CREATE INDEX IF NOT EXISTS idx_paper_trade_ts ON paper_trade(ts)",
                "CREATE INDEX IF NOT EXISTS idx_bt_trade_run ON backtest_trade(run_id)",
                "CREATE INDEX IF NOT EXISTS idx_bt_pos_run ON backtest_position(run_id)",
                "CREATE INDEX IF NOT EXISTS idx_snapshot_ts ON realtime_snapshot(ts)",
                "CREATE INDEX IF NOT EXISTS idx_prediction_model_date ON prediction(model_version, date)",
                "CREATE INDEX IF NOT EXISTS idx_news_pubtime ON news(publish_time)",
                "CREATE INDEX IF NOT EXISTS idx_agent_verdict_ts ON agent_verdict(ts)",
            ):
                try:
                    self._conn.execute(_idx)
                except sqlite3.OperationalError as _e:  # 表缺失时跳过
                    logger = __import__("logging").getLogger(__name__)
                    logger.warning("索引创建跳过 %s: %s", _idx[-40:], _e)
            self._conn.commit()

    # ---------- 通用 ----------
    @contextmanager
    def transaction(self) -> Iterator[None]:
        """事务上下文（P3-1）：进入 BEGIN，正常退出 COMMIT，异常 ROLLBACK。

        支持嵌套（深度计数）：外层退出时才真正 COMMIT/ROLLBACK。
        事务期间持有连接锁（RLock 可重入）：其他线程的 execute 阻塞到事务结束，
        防止跨线程写入被误并入事务/随 ROLLBACK 丢失（codex 审查 P2-5）。
        """
        with self._lock:
            if self._tx_depth == 0:
                self._conn.execute("BEGIN")
            self._tx_depth += 1
            try:
                yield
            except BaseException:
                self._tx_depth -= 1
                if self._tx_depth == 0:
                    self._conn.execute("ROLLBACK")
                raise
            else:
                self._tx_depth -= 1
                if self._tx_depth == 0:
                    self._conn.execute("COMMIT")

    def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        with self._lock:
            self._conn.execute(sql, params)
            if self._tx_depth == 0:
                self._conn.commit()

    def executemany(self, sql: str, rows: Iterable[Sequence[Any]]) -> None:
        with self._lock:
            self._conn.executemany(sql, rows)
            if self._tx_depth == 0:
                self._conn.commit()

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def columns(self, table: str) -> set[str]:
        """表列名集合（用于兼容旧库缺列：status/regime/profile 等由迁移补齐）。"""
        try:
            with self._lock:
                return {r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")}
        except sqlite3.OperationalError:
            return set()

    # ---------- 日线 ----------
    def upsert_bars(self, rows: list[dict], data_version: str,
                    source: str = "eastmoney") -> None:
        """写入日线。`source` 标记数据来源，「调整版优先」闸门决定能否覆盖已存在行。

        **闸门规则（P0-2 修复，2026-10-23）**

        原实现 `WHERE daily_bar.source = excluded.source` 让**任何**跨源写入都失败 ——
        包括"用前复权覆盖不复权"。结果 2026-08-07 东财封锁后，新浪直连（不复权，
        `sina_raw`）成了日更主力源并把自己写死：每天约 5,520 行不复权价，与 ≤08-06 的
        前复权价混在同一条 close 序列里，且**永远无法被后来的前复权数据纠正**
        （实测：跨源切换点承载了全库 66% 的 |日收益|>21% 跳变）。

        新规则（三档、显式集合，不做字符串启发式）：

        | 写入源类别 | 已存在行类别 | 是否覆盖 |
        |---|---|---|
        | 同源（source 相同） | 同源 | ✅ 正常更新（原语义） |
        | 前复权 `ADJUSTED_SOURCES` | 不复权 `RAW_SOURCES` | ✅ **本次修复的核心** |
        | 前复权 | 前复权（不同源） | ❌ 拦住 —— 不同源的复权基准日不同，
        |            |              |    互相覆盖会在序列里制造新的假跳变 |
        | 不复权 | 前复权 | ❌ 拦住（不可用劣质口径降级覆盖） |
        | 不复权 | 不复权（不同源） | ❌ 拦住（原语义：不复权源之间不互相覆盖） |
        | 任何 | 行不存在 | ✅ INSERT（补缺失窗口，不变） |

        `limit_up`/`limit_down` 的 COALESCE（未知不得覆盖已知）保持不变。
        """
        if not rows:
            return
        adjusted = ",".join(f"'{s}'" for s in sorted(ADJUSTED_SOURCES))
        raw = ",".join(f"'{s}'" for s in sorted(RAW_SOURCES))
        sql = (
            "INSERT INTO daily_bar(symbol, trade_date, open, high, low, close, "
            "volume, amount, limit_up, limit_down, suspended, data_version, source) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(symbol, trade_date, data_version) DO UPDATE SET "
            "open=excluded.open, high=excluded.high, low=excluded.low, close=excluded.close, "
            "volume=excluded.volume, amount=excluded.amount, "
            # P（2026-08-16）：涨跌停参考价 NULL=未知——未知不得覆盖已知
            # （增量窗口首根 shift NaN 曾把最新交易日的参考价整体清成 NULL）
            "limit_up=COALESCE(excluded.limit_up, daily_bar.limit_up), "
            "limit_down=COALESCE(excluded.limit_down, daily_bar.limit_down), "
            # P2-4（2026-10-25 审查）：与涨跌停价同一语义 —— **未知不得覆盖已知**。
            # 旧实现无条件覆盖，而 :534 又把"未提供 suspended"变成 0，于是一个
            # 不带停牌信息的源（如 sina_raw）会把它行清零：实测有 8,006 行真停牌
            # 被 derive_suspended_series 修正后又被同源重写清零，直接影响停牌过滤
            # 与 ST 5% 涨跌停档位判定。
            "suspended=COALESCE(excluded.suspended, daily_bar.suspended), "
            # 覆盖后 source 必须跟着变成新源（否则闸门下次判断用的是旧标签）
            "source=excluded.source "
            "WHERE daily_bar.source = excluded.source "
            f"   OR (excluded.source IN ({adjusted}) AND daily_bar.source IN ({raw}))"
        )
        self.executemany(sql, [
            (r["symbol"], r["trade_date"], r.get("open"), r.get("high"), r.get("low"),
             r.get("close"), r.get("volume"), r.get("amount"),
             r.get("limit_up"), r.get("limit_down"),
             # P2-4：缺失 → None（交给 COALESCE 保留旧值），而不是变成 0
             (None if r.get("suspended") is None
              else int(bool(r.get("suspended")))),
             data_version, source)
            for r in rows
        ])

    def load_bars(self, symbol: str, data_version: str,
                  start: str | None = None, end: str | None = None) -> list[dict]:
        sql = "SELECT * FROM daily_bar WHERE symbol=? AND data_version=?"
        params: list[Any] = [symbol, data_version]
        if start:
            sql += " AND trade_date>=?"
            params.append(start)
        if end:
            sql += " AND trade_date<=?"
            params.append(end)
        sql += " ORDER BY trade_date"
        return self.query(sql, params)

    def load_bars_many(self, symbols: Sequence[str], data_version: str,
                       start: str | None = None, end: str | None = None) -> dict[str, list[dict]]:
        """批量加载多只股票日线（一次 SQL IN 查询），返回 {symbol: rows}。

        消除 compute_features 逐股查询造成的数千次 SQL 往返，大幅缩短周期耗时。
        """
        if not symbols:
            return {}
        placeholders = ",".join("?" * len(symbols))
        sql = f"SELECT * FROM daily_bar WHERE symbol IN ({placeholders}) AND data_version=?"
        params: list[Any] = list(symbols) + [data_version]
        if start:
            sql += " AND trade_date>=?"
            params.append(start)
        if end:
            sql += " AND trade_date<=?"
            params.append(end)
        out: dict[str, list[dict]] = {s: [] for s in symbols}
        for r in self.query(sql, params):
            out.setdefault(r["symbol"], []).append(r)
        for sym in out:
            out[sym].sort(key=lambda x: x["trade_date"])
        return out

    def load_fundamentals_many(self, symbols: Sequence[str],
                               data_version: str) -> dict[str, list[dict]]:
        """批量加载多只股票基本面（一次 SQL IN 查询），返回 {symbol: rows}。"""
        if not symbols:
            return {}
        placeholders = ",".join("?" * len(symbols))
        sql = f"SELECT * FROM fundamental WHERE symbol IN ({placeholders}) AND data_version=?"
        out: dict[str, list[dict]] = {s: [] for s in symbols}
        for r in self.query(sql, list(symbols) + [data_version]):
            out.setdefault(r["symbol"], []).append(r)
        return out

    # ---------- 逐日估值 ----------
    @staticmethod
    def _normalize_turnover_units(rows: list[dict]) -> list[dict]:
        """A1 单位守卫（2026-10-27 t1 数据审计 P0-1）：把百分数批次归一到小数。

        DB 口径是小数（0.0079 = 0.79%）；历史上 baostock 回填/东财快照路径曾整批
        写百分数（0.79），导致 f_turnover 实盘与训练差 100 倍且静默两个月。
        判据：整批 turnover_rate 的**中位数 > 0.5**（正常 A 股日换手率小数中位
        约 0.01~0.05，百分数中位约 1~5）→ 全批 /100 并 WARNING；有效值 <3 个时
        不猜（避免把单只高换手股 60% 的合法值误判）。
        """
        vals: list[float] = []
        for r in rows:
            v = r.get("turnover_rate")
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv == fv and abs(fv) != float("inf"):
                vals.append(fv)
        if len(vals) < 3:
            return rows
        vals.sort()
        med = vals[len(vals) // 2]
        if med <= 0.5:
            return rows
        logger.warning(
            "估值单位守卫：本批 turnover_rate 中位数 %.3f（百分数口径）→ "
            "全批 /100 归一到小数口径（A1；共 %d 行）。请检查写入源是否未登记换算",
            med, len(rows))
        out: list[dict] = []
        for r in rows:
            r2 = dict(r)
            v = r2.get("turnover_rate")
            try:
                fv = float(v)
            except (TypeError, ValueError):
                fv = None
            if fv is not None and fv == fv and abs(fv) != float("inf"):
                r2["turnover_rate"] = fv / 100.0
            out.append(r2)
        return out

    def upsert_valuation(self, rows: list[dict], data_version: str) -> None:
        """写入逐日估值（pe/pb/ps/换手率/流通市值），冲突时 COALESCE 保留非空值。

        P（2026-08-13 关键修复）：估值(pe/pb)与换手率+市值分两次抓取，共用本表。
        旧实现 ON CONFLICT 用 excluded 全覆盖，换手率行（pe/pb=None）会覆盖掉
        已抓的估值数据——后写入的批次把先写入批次的列清成 NULL。改 COALESCE
        （excluded 非空才覆盖），两批次互补合并，不会互相擦除。

        A1（2026-10-27 t1 数据审计 P0-1）：写库前过**单位守卫**（见
        `_normalize_turnover_units`）。这是最后一道防线——即使某个抓取路径忘了
        换算，也不会把百分数写进小数口径表。
        """
        if not rows:
            return
        rows = self._normalize_turnover_units(rows)
        sql = ("INSERT INTO daily_valuation(symbol, trade_date, pe_ttm, pb_mrq, "
               "ps_ttm, turnover_rate, market_cap, data_version) "
               "VALUES(?,?,?,?,?,?,?,?) "
               "ON CONFLICT(symbol, trade_date, data_version) DO UPDATE SET "
               "pe_ttm=COALESCE(excluded.pe_ttm, daily_valuation.pe_ttm), "
               "pb_mrq=COALESCE(excluded.pb_mrq, daily_valuation.pb_mrq), "
               "ps_ttm=COALESCE(excluded.ps_ttm, daily_valuation.ps_ttm), "
               "turnover_rate=COALESCE(excluded.turnover_rate, daily_valuation.turnover_rate), "
               "market_cap=COALESCE(excluded.market_cap, daily_valuation.market_cap)")
        self.executemany(sql, [
            (r["symbol"], r["trade_date"], r.get("pe_ttm"), r.get("pb_mrq"),
             r.get("ps_ttm"), r.get("turnover_rate"), r.get("market_cap"), data_version)
            for r in rows
        ])

    def load_valuation_many(self, symbols: Sequence[str], data_version: str,
                            start: Any = None, end: Any = None) -> dict[str, list[dict]]:
        """批量加载逐日估值，返回 {symbol: rows}。

        P（2026-10-22）：新增可选时间窗口 start/end（trade_date 闭区间）。
        旧签名无窗口时对全市场返回 656 万行（生产 OOM 的直接原因）；调用方按
        训练/推理窗口传 start/end 即可把返回量压到窗口内。传 None 不加条件，
        保持向后兼容（bt_data 等只取全量历史的调用方无需改动）。
        """
        if not symbols:
            return {}
        placeholders = ",".join("?" * len(symbols))
        sql = f"SELECT * FROM daily_valuation WHERE symbol IN ({placeholders}) AND data_version=?"
        params: list[Any] = list(symbols) + [data_version]
        if start is not None:
            sql += " AND trade_date>=?"
            params.append(str(start)[:10])
        if end is not None:
            sql += " AND trade_date<=?"
            params.append(str(end)[:10])
        out: dict[str, list[dict]] = {s: [] for s in symbols}
        for r in self.query(sql, params):
            out.setdefault(r["symbol"], []).append(r)
        return out

    # ---------- 快照 ----------
    def upsert_snapshot(self, rows: list[dict], ts: str) -> None:
        if not rows:
            return
        sql = (
            "INSERT OR REPLACE INTO realtime_snapshot(symbol, ts, price, change_pct, volume, "
            "amount, pe, pb, turnover_rate, market_cap, total_cap) VALUES(?,?,?,?,?,?,?,?,?,?,?)"
        )
        self.executemany(sql, [
            (r["symbol"], ts, r.get("price"), r.get("change_pct"), r.get("volume"),
             r.get("amount"), r.get("pe"), r.get("pb"), r.get("turnover_rate"),
             r.get("market_cap"), r.get("total_cap"))
            for r in rows
        ])

    # ---------- 新闻 ----------
    @staticmethod
    def _norm_news_time(t: Any) -> str:
        """统一 publish_time 为 ISO T 分隔（防 as-of 字符串比较泄漏）。"""
        if t is None:
            return ""
        s = str(t).strip()
        return s[:19].replace(" ", "T")

    def upsert_news(self, rows: list[dict]) -> list[int]:
        """返回每条的 news_id（含已存在的）。"""
        ids: list[int] = []
        with self._lock:
            for r in rows:
                pt = self._norm_news_time(r.get("publish_time"))
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO news(symbol, title, content, publish_time, source, url) "
                    "VALUES(?,?,?,?,?,?)",
                    (r["symbol"], r.get("title", ""), r.get("content", ""),
                     pt, r.get("source", ""), r.get("url", "")))
                row = self._conn.execute(
                    "SELECT news_id FROM news WHERE symbol=? AND url=?",
                    (r["symbol"], r.get("url", ""))).fetchone()
                ids.append(row["news_id"] if row else cur.lastrowid)
            self._conn.commit()
        return ids

    def load_news(self, symbols: Sequence[str] | None = None,
                  up_to: str | None = None) -> list[dict]:
        sql = "SELECT * FROM news WHERE 1=1"
        params: list[Any] = []
        if symbols:
            placeholders = ",".join("?" * len(symbols))
            sql += f" AND symbol IN ({placeholders})"
            params.extend(symbols)
        if up_to:
            # REPLACE 兼容历史空格格式；与 up_to（T 分隔）做一致的字符串比较。
            # P（2026-08-16 P1-5）：无发布时间的新闻在 as-of 视图不可见——
            # 空 publish_time 是最小字符串、恒 <= 任意上界，历史回放会泄漏
            # "任意 as-of 窗口都可见"的未来新闻
            sql += " AND publish_time!='' AND REPLACE(publish_time, ' ', 'T')<=?"
            params.append(str(up_to)[:19])
        sql += " ORDER BY publish_time DESC"
        return self.query(sql, params)

    def upsert_sentiment(self, rows: list[dict]) -> None:
        """落库逐条新闻情绪分（按 news_id+model_version 覆盖），供回测复用不重复烧 LLM。"""
        if not rows:
            return
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO news_sentiment("
                "news_id, model_version, label, score, reason) VALUES(?,?,?,?,?)",
                [(r["news_id"], r["model_version"], r.get("label"),
                  r.get("score"), r.get("reason")) for r in rows])
            self._conn.commit()

    def load_sentiment(self, news_ids: Sequence[int],
                       model_version: str | None = None) -> dict[int, dict]:
        """按 news_id 批量读情绪（供回测复用；无缓存时返回空，调用方回退实时打分）。"""
        if not news_ids:
            return {}
        placeholders = ",".join("?" * len(news_ids))
        sql = f"SELECT news_id, label, score, reason FROM news_sentiment WHERE news_id IN ({placeholders})"
        params: list[Any] = list(news_ids)
        if model_version:
            sql += " AND model_version=?"
            params.append(model_version)
        return {r["news_id"]: {"label": r["label"], "score": r["score"], "reason": r["reason"]}
                for r in self.query(sql, params)}

    # ---------- 特征/预测 ----------
    def save_features(self, df_rows: list[dict], feature_version: str) -> None:
        if not df_rows:
            return
        sql = ("INSERT OR REPLACE INTO feature_table(symbol, date, feature_version, features_json) "
               "VALUES(?,?,?,?)")
        self.executemany(sql, [
            (r["symbol"], r["date"], feature_version, json.dumps(r["features"], ensure_ascii=False))
            for r in df_rows
        ])

    def load_features(self, symbols: Sequence[str] | None = None,
                      feature_version: str | None = None,
                      start: str | None = None, end: str | None = None) -> list[dict]:
        sql = "SELECT * FROM feature_table WHERE 1=1"
        params: list[Any] = []
        if symbols:
            placeholders = ",".join("?" * len(symbols))
            sql += f" AND symbol IN ({placeholders})"
            params.extend(symbols)
        if feature_version:
            sql += " AND feature_version=?"
            params.append(feature_version)
        if start:
            sql += " AND date>=?"
            params.append(start)
        if end:
            sql += " AND date<=?"
            params.append(end)
        return self.query(sql, params)

    def save_prediction(self, rows: list[dict], model_version: str, ts: str,
                        profile: str | None = None) -> None:
        """落库预测分。

        profile（2026-10-23 板块双轨）：非空且表有该列时一并写入，使 `prediction`
        可按轨查询（否则只能靠 model_version 的 `_star`/`_main` 后缀推断）。
        """
        if not rows:
            return
        _has_pf = False
        if profile:
            try:
                _has_pf = any((r.get("name") if isinstance(r, dict) else r[1]) == "profile"
                              for r in self.query('PRAGMA table_info("prediction")'))
            except Exception:  # noqa: BLE001
                _has_pf = False
        if profile and _has_pf:
            self.executemany(
                "INSERT OR REPLACE INTO prediction(symbol, date, model_version, prob_buy, "
                "score, rank, ts, profile) VALUES(?,?,?,?,?,?,?,?)",
                [(r["symbol"], r["date"], model_version, r.get("prob_buy"), r.get("score"),
                  r.get("rank"), ts, profile) for r in rows])
            return
        sql = ("INSERT OR REPLACE INTO prediction(symbol, date, model_version, prob_buy, "
               "score, rank, ts) VALUES(?,?,?,?,?,?,?)")
        self.executemany(sql, [
            (r["symbol"], r["date"], model_version, r.get("prob_buy"), r.get("score"),
             r.get("rank"), ts)
            for r in rows
        ])

    # ---------- 模型注册 ----------
    def register_model(self, m: dict, keep_active: int = 1) -> None:
        """注册模型（含分轨 profile 与退役机制）。

        P0-5（2026-10-22）：
        - 可选 `profile`（分轨：普通 A 股 / 科创板…）写入 model_registry.profile；
          列缺失的旧库自动降级（不写 profile，保持可用）。
        - 注册新模型时把**同 kind + profile + regime** 的旧模型置 `retired`：
          旧实现 status 从不置 retired（42 条 lgb 里 36 条 active），下游
          latest_model 靠 trained_at 排序碰运气，历史退化模型永远"可被选中"。
        """
        profile = m.get("profile")
        cols = self.columns("model_registry")
        has_profile = "profile" in cols
        kind = m.get("kind", "lgb")
        regime = m.get("regime")
        # ① 退役同轨道旧模型（只动同 kind+profile+regime，不误伤其它轨道/桶）
        # P1-6（2026-10-25 审查，已复核·证实）：**不能只留 1 代**。实盘
        # `ml.auto_ensemble_k`（默认 3）要取"最近 K 个非 retired"做时序集成；
        # 只留最新 1 代会让集成凑不齐成员并静默退回单模型——当前集成能工作，
        # 恰恰是因为这套退役 SQL 一直没被真正执行过（库里每轨躺着 3 代 active）。
        # 现改为保留最近 K 代（含本次新注册者），其余置 retired。
        _keep = max(1, int(keep_active))
        if has_profile and profile is not None:
            _where, _wargs = ("kind=? AND regime IS ? AND profile=?",
                              (kind, regime, profile))
        else:
            _where, _wargs = ("kind=? AND regime IS ? AND profile IS NULL",
                              (kind, regime))
        _rows = self.query(
            f"SELECT model_version FROM model_registry WHERE {_where} "
            "AND model_version!=? AND (status IS NULL OR status!='retired') "
            "ORDER BY trained_at DESC LIMIT ?",
            (*_wargs, m["model_version"], _keep - 1))
        _keep_vers = [r["model_version"] for r in _rows]
        _sql = (f"UPDATE model_registry SET status='retired' WHERE {_where} "
                "AND model_version!=? AND (status IS NULL OR status!='retired')")
        _sql_args: list = [*_wargs, m["model_version"]]
        if _keep_vers:
            _sql += " AND model_version NOT IN (" + ",".join("?" * len(_keep_vers)) + ")"
            _sql_args += _keep_vers
        self.execute(_sql, tuple(_sql_args))
        # ② 写入（新模型恒为 active；INSERT OR REPLACE 对同版本重注册会重置状态）
        if has_profile:
            sql = ("INSERT OR REPLACE INTO model_registry(model_version, kind, path, "
                   "trained_at, params_json, metrics_json, train_end_date, regime, "
                   "profile, status) VALUES(?,?,?,?,?,?,?,?,?,'active')")
            self.execute(sql, (m["model_version"], kind, m.get("path", ""),
                               m.get("trained_at", ""), m.get("params_json", "{}"),
                               m.get("metrics_json", "{}"), m.get("train_end_date", ""),
                               regime, profile))
        else:
            sql = ("INSERT OR REPLACE INTO model_registry(model_version, kind, path, "
                   "trained_at, params_json, metrics_json, train_end_date, regime, "
                   "status) VALUES(?,?,?,?,?,?,?,?,'active')")
            self.execute(sql, (m["model_version"], kind, m.get("path", ""),
                               m.get("trained_at", ""), m.get("params_json", "{}"),
                               m.get("metrics_json", "{}"), m.get("train_end_date", ""),
                               regime))

    def latest_model(self, kind: str = "lgb", regime: str | None = None,
                     profile: str | None = None) -> dict | None:
        # P（2026-08-04 H4）：过滤退役模型（退化校准器/质量门淘汰），
        # 旧库无 status 列时（status IS NULL）视为 active。
        # P（2026-08-13 分 regime）：regime 参数按牛/熊/震荡选对应子模型。
        # P（2026-08-13 修复）：regime=None 时**优先返回全量单模型（regime IS NULL）**
        # ——旧实现直接取最新模型，会误取 bull/bear 子模型当全市场用；全量单模型
        # 才是 neutral（震荡市）的保底选择。无全量单模型时回退最新任意模型（旧库兼容）。
        # P0-5（2026-10-22）：profile 非空时按 `profile=?` 过滤（分轨模型互不串用）；
        # 不传 profile（None）= 旧行为，不加 profile 条件（向后兼容）。
        sql = "SELECT * FROM model_registry WHERE kind=?"
        params: list[Any] = [kind]
        if profile is not None:
            if "profile" not in self.columns("model_registry"):
                # 旧库尚未迁移 profile 列：分轨模型不可能存在
                return None
            sql += " AND profile=?"
            params.append(profile)
        sql += " AND (status IS NULL OR status!='retired')"
        if regime is not None:
            rows = self.query(sql + " AND regime=? ORDER BY trained_at DESC LIMIT 1",
                              params + [regime])
        else:
            rows = self.query(sql + " AND regime IS NULL "
                              "ORDER BY trained_at DESC LIMIT 1", params)
            if not rows:
                rows = self.query(sql + " ORDER BY trained_at DESC LIMIT 1", params)
        return rows[0] if rows else None

    def models_timeline(self, kind: str = "lgb", regime: str | None = None,
                        profile: str | None = None,
                        include_retired: bool = False,
                        include_null_profile_fallback: bool = False) -> list[dict]:
        """全部模型按训练时间升序（walk-forward 回测用）；regime 可选过滤。

        P0-5（2026-10-22）：默认**过滤 retired**——退役模型不再作为"当前代模型"
        进入模型时间线（旧实现 status 从未置 retired，靠 trained_at 排序碰运气）。
        `include_retired=True` 时保留退役模型：walk-forward/回测回放需要**历史各代
        模型**（否则回放会退化成"用最新一代模型回放全历史"，引入前视偏差）。
        `profile` 可选过滤（不传=全轨道，向后兼容）。

        C7（2026-10-27 审计，已复核·证实）：**profile 标记 2026-10-23 才开始写入**，
        更早的历史各代模型 profile 全为 NULL。按轨回放若严格 `WHERE profile=?`，
        近 1 年窗口只剩 2 个交易日有模型（生产库实测 signal_days=2/223）→
        "按轨回放"实际上无法回测历史。`include_null_profile_fallback=True`
        （回放专用）时：该轨模型 + profile IS NULL 的旧代模型取并集（trained_at 升序），
        并在"该轨无模型"（WARNING）/"用 NULL 旧代补齐历史段"（INFO）时打日志，
        避免静默退化成空回测。
        """
        where = ["kind=?"]
        params: list[Any] = [kind]
        if not include_retired:
            where.append("(status IS NULL OR status!='retired')")
        if regime is not None:
            where.append("regime=?")
            params.append(regime)
        _base = ("SELECT * FROM model_registry WHERE " + " AND ".join(where))
        if profile is None:
            return self.query(_base + " ORDER BY trained_at ASC", params)
        if "profile" not in self.columns("model_registry"):
            return []
        rows = self.query(_base + " AND profile=? ORDER BY trained_at ASC",
                          params + [profile])
        if not include_null_profile_fallback:
            return rows
        # ---- C7：profile IS NULL 的旧代模型回退/补齐 ----
        legacy = self.query(_base + " AND profile IS NULL ORDER BY trained_at ASC",
                            params)
        if not rows:
            logger.warning(
                "模型时间线：profile=%s 无任何模型（profile 标记 2026-10-23 才启用）"
                "→ 回退 profile IS NULL 旧代模型 %d 个；该回放结果须标注口径",
                profile, len(legacy))
            return legacy
        if legacy:
            _first_at = str(rows[0].get("trained_at") or "")[:10]
            _n_fill = sum(1 for m in legacy
                          if str(m.get("trained_at") or "")[:10] < _first_at)
            if _n_fill:
                logger.info(
                    "模型时间线：profile=%s 首个模型 %s；用 %d 个 profile IS NULL "
                    "旧代模型补齐更早历史段（C7 回放回退）", profile, _first_at, _n_fill)
        _merged = {str(m.get("model_version")): m for m in legacy}
        for m in rows:
            _merged[str(m.get("model_version"))] = m
        return sorted(_merged.values(),
                      key=lambda m: str(m.get("trained_at") or ""))

    # ---------- 回测 ----------
    def insert_backtest_run(self, run: dict) -> None:
        sql = ("INSERT INTO backtest_run(run_id, config_json, data_version, feature_version, "
               "model_version, start, end, metrics_json, status, curve_json) "
               "VALUES(?,?,?,?,?,?,?,?,?,?)")
        self.execute(sql, (run["run_id"], run.get("config_json", "{}"),
                           run.get("data_version", ""), run.get("feature_version", ""),
                           run.get("model_version", ""), run.get("start", ""),
                           run.get("end", ""), run.get("metrics_json", "{}"),
                           run.get("status", "running"), run.get("curve_json")))

    def update_backtest_run(self, run_id: str, metrics_json: str, status: str) -> None:
        self.execute("UPDATE backtest_run SET metrics_json=?, status=? WHERE run_id=?",
                     (metrics_json, status, run_id))

    def insert_backtest_trades(self, run_id: str, trades: list[dict]) -> None:
        if not trades:
            return
        sql = ("INSERT INTO backtest_trade(run_id, ts, symbol, side, price, qty, fee, pnl) "
               "VALUES(?,?,?,?,?,?,?,?)")
        self.executemany(sql, [
            (run_id, t["ts"], t["symbol"], t["side"], t["price"], t["qty"], t["fee"],
             t.get("pnl")) for t in trades
        ])

    def upsert_agent_verdicts(self, rows: list[dict]) -> None:
        if not rows:
            return
        sql = ("INSERT OR REPLACE INTO agent_verdict(cycle_id, ts, symbol, action, conviction, "
               "reasoning, analyst_note, researcher_note, trader_note, risk_note, context) "
               "VALUES(:cycle_id,:ts,:symbol,:action,:conviction,:reasoning,"
               ":analyst_note,:researcher_note,:trader_note,:risk_note,:context)")
        self.executemany(sql, rows)

    # ---------- 推送 ----------
    def insert_push_log(self, ts: str, channel: str, title: str, text_hash: str,
                        status: str, quota_used: int = 0) -> None:
        self.execute(
            "INSERT INTO push_log(ts, channel, title, text_hash, status, quota_used) "
            "VALUES(?,?,?,?,?,?)",
            (ts, channel, title, text_hash, status, quota_used))

    def push_count_since(self, since: str) -> int:
        """统计 since 以来的成功推送数（失败/错误不计入每日额度，codex 审查 P2-6）。"""
        row = self.query_one(
            "SELECT COUNT(*) AS n FROM push_log WHERE ts>=? AND status='ok'", (since,))
        return int(row["n"]) if row else 0

    # ---------- LLM 成本 ----------
    def add_llm_cost(self, date: str, model: str, prompt_tokens: int,
                     completion_tokens: int, cost_rmb: float) -> None:
        self.execute(
            "INSERT INTO llm_cost_daily(date, model, prompt_tokens, completion_tokens, "
            "cost_rmb, calls) VALUES(?,?,?,?,?,1) "
            "ON CONFLICT(date, model) DO UPDATE SET "
            "prompt_tokens=prompt_tokens+excluded.prompt_tokens, "
            "completion_tokens=completion_tokens+excluded.completion_tokens, "
            "cost_rmb=cost_rmb+excluded.cost_rmb, calls=calls+1",
            (date, model, prompt_tokens, completion_tokens, cost_rmb))

    def llm_cost_since(self, since_date: str) -> list[dict]:
        return self.query(
            "SELECT date, model, SUM(prompt_tokens) AS prompt_tokens, "
            "SUM(completion_tokens) AS completion_tokens, "
            "SUM(cost_rmb) AS cost_rmb, SUM(calls) AS calls "
            "FROM llm_cost_daily WHERE date>=? GROUP BY date, model ORDER BY date",
            (since_date,))

    # ---------- 告警 ----------
    def insert_alert(self, ts: str, kind: str, symbol: str, title: str,
                     text: str, status: str) -> None:
        self.execute(
            "INSERT INTO alert_log(ts, kind, symbol, title, text, status) "
            "VALUES(?,?,?,?,?,?)", (ts, kind, symbol, title, text, status))

    def alert_count_since(self, since: str, kind: str | None = None) -> int:
        sql = "SELECT COUNT(*) AS n FROM alert_log WHERE ts>=?"
        params: list = [since]
        if kind:
            sql += " AND kind=?"
            params.append(kind)
        row = self.query_one(sql, params)
        return int(row["n"]) if row else 0

    # ---------- 周期日志 ----------
    def log_cycle(self, cycle_id: str, ts: str, duration_ms: float,
                  n_universe: int, n_recs: int, status: str, error: str | None = None) -> None:
        self.execute(
            "INSERT INTO cycle_log(cycle_id, ts, duration_ms, n_universe, n_recs, status, error) "
            "VALUES(?,?,?,?,?,?,?)",
            (cycle_id, ts, duration_ms, n_universe, n_recs, status, error))

    def _migrate_pos_pk(self) -> None:
        """把 paper_position / position_archive 的主键迁成 (symbol, profile)。

        2026-10-24 生产实证：旧主键 `symbol TEXT PRIMARY KEY` 让两轨持有同一只股票
        时 INSERT 撞主键 → `_persist_positions` 的事务整体回滚 → **持仓静默丢失**
        （成交已提交、现金已扣、持仓表 0 行）。SQLite 不支持改主键，只能重建。
        """
        specs = (
            ("paper_position",
             "symbol TEXT, qty INTEGER, available_qty INTEGER, avg_cost REAL, "
             "last_price REAL, realized_pnl REAL, buy_date TEXT, peak_price REAL, "
             "profile TEXT, PRIMARY KEY(symbol, profile)"),
            ("position_archive",
             "symbol TEXT, peak_price REAL, buy_date TEXT, closed_at TEXT, "
             "profile TEXT, PRIMARY KEY(symbol, profile)"),
        )
        for tbl, ddl in specs:
            try:
                info = self._conn.execute(f"PRAGMA table_info({tbl})").fetchall()
                if not info:
                    continue
                pk = [r[1] for r in info if r[5]]
                if "profile" in pk:
                    continue                      # 已是新主键
                cols = [r[1] for r in info]
                sel = [("COALESCE(profile,'legacy')" if c == "profile" else c)
                       for c in cols]
                self._conn.execute(f"ALTER TABLE {tbl} RENAME TO {tbl}__old")
                self._conn.execute(f"CREATE TABLE {tbl}({ddl})")
                # 若旧表缺 profile 列，选择列表里就没有它 → 补常量
                if "profile" not in cols:
                    self._conn.execute(
                        f"INSERT OR REPLACE INTO {tbl}({', '.join(cols + ['profile'])}) "
                        f"SELECT {', '.join(cols)}, 'legacy' FROM {tbl}__old")
                else:
                    self._conn.execute(
                        f"INSERT OR REPLACE INTO {tbl}({', '.join(cols)}) "
                        f"SELECT {', '.join(sel)} FROM {tbl}__old")
                self._conn.execute(f"DROP TABLE {tbl}__old")
                self._conn.commit()
                _lg = __import__("logging").getLogger(__name__)
                _lg.info("迁移 %s 主键 → (symbol, profile)", tbl)
            except Exception as e:  # noqa: BLE001
                _lg = __import__("logging").getLogger(__name__)
                _lg.warning("迁移 %s 主键失败（不影响启动）: %s", tbl, e)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
