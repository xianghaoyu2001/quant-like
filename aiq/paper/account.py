"""模拟盘虚拟账户（SQLite 持久化）。与回测共用 broker 撮合规则。"""

from __future__ import annotations

from dataclasses import dataclass

from aiq.backtest.broker import BrokerAccount, BrokerConfig, Position
from aiq.common.timezone import now
from aiq.data.sqlite_store import SqliteStore


@dataclass
class PaperSnapshot:
    cash: float
    market_value: float
    total_asset: float
    positions: list[dict]


def _column_exists(store: SqliteStore, table: str, column: str) -> bool:
    """表是否有某列（分轨迁移前的旧库没有 profile 列——据此优雅降级）。

    注意：`SqliteStore.query` 返回 **dict 列表**，必须按列名取值（`r[1]` 会
    抛 KeyError 被吞掉 → 永远判 False → 分账本静默退化，2026-10-23 实测踩到）。
    """
    try:
        for r in store.query(f'PRAGMA table_info("{table}")'):
            try:
                name = r["name"]
            except (KeyError, TypeError, IndexError):
                name = r[1]
            if name == column:
                return True
        return False
    except Exception:  # noqa: BLE001
        return False


class PaperAccount:
    def __init__(self, store: SqliteStore, cfg: dict, profile: str = "legacy"):
        self.store = store
        # 板块双轨（2026-10-22）：每个轨一个独立虚拟账户。profile 缺省 "legacy"
        # → 与改造前完全一致（单账户、旧 app_state 键名），保证可回滚。
        self.profile = str(profile or "legacy")
        self._labeled = self.profile != "legacy"
        # 账户名直接取配置：profiles.<track>.account_name 已由 profile_cfg 合并进
        # paper.account_name（"模拟盘-科创" / "模拟盘-主板"）。此处不再追加轨道
        # 标签——早期实现会生成 "模拟盘-科创-科创板" 这种双重后缀。
        self.name = cfg["paper"].get("account_name") or "模拟盘"
        self.broker = BrokerAccount(BrokerConfig(**{k: cfg["backtest"][k] for k in
                                                    ("commission_rate", "min_commission",
                                                     "stamp_tax_rate", "transfer_fee_rate",
                                                     "slippage")},
                                                  initial_capital=cfg["paper"]["initial_capital"]))
        self._has_profile_col = _column_exists(store, "paper_account", "profile")
        self._load()

    # ---- 双轨辅助 ----
    def _state_key(self, base: str) -> str:
        """app_state 键名：legacy 用旧键，分轨加后缀（互不覆盖）。"""
        return base if not self._labeled else f"{base}:{self.profile}"

    def _pos_where(self) -> tuple[str, tuple]:
        """持仓查询条件。

        legacy 轨必须**同时接受 profile IS NULL**：板块双轨改造之前写入的持仓行
        profile 是 NULL，若只查 `profile='legacy'` 会把它们全部读不到 →
        持仓数=0 → 总资产算成纯现金 → 熔断误触发、减半卖出无标的
        （2026-10-23 由 test_circuit_breaker 的 2 个用例暴露，是真实兼容缺陷
        而非测试问题）。
        """
        if not self._has_profile_col:
            return ("", ())
        if self.profile == "legacy":
            return ("WHERE (profile=? OR profile IS NULL)", ("legacy",))
        return ("WHERE profile=?", (self.profile,))

    def _load(self) -> None:
        row = None
        if self._has_profile_col:
            if self.profile == "legacy":
                row = self.store.query_one(
                    "SELECT * FROM paper_account WHERE profile=? OR profile IS NULL "
                    "ORDER BY id LIMIT 1", ("legacy",))
            else:
                row = self.store.query_one(
                    "SELECT * FROM paper_account WHERE profile=?", (self.profile,))
        if row is None:
            row = self.store.query_one("SELECT * FROM paper_account WHERE id=1")
        # 列存在但该行属于另一轨 → 视为未找到（走初始化），避免串用别人的现金
        if row and self._has_profile_col and row.get("profile") not in (None, self.profile):
            row = None
        if row:
            self.broker.cash = float(row["cash"])
            where, params = self._pos_where()
            for p in self.store.query(f"SELECT * FROM paper_position {where}", params):
                self.broker.positions[p["symbol"]] = Position(
                    symbol=p["symbol"], qty=int(p["qty"]), available_qty=int(p["available_qty"]),
                    avg_cost=float(p["avg_cost"]), realized_pnl=float(p["realized_pnl"]))
        else:
            if self._has_profile_col:
                self.store.execute(
                    "INSERT INTO paper_account(profile, name, cash, market_value, "
                    "total_asset, updated_at) VALUES(?,?,?,0,?,?)",
                    (self.profile, self.name, self.broker.cash, self.broker.cash,
                     now().isoformat()))
            else:
                self.store.execute(
                    "INSERT INTO paper_account(id, name, cash, market_value, total_asset, updated_at) "
                    "VALUES(1,?,?,0,?,?)",
                    (self.name, self.broker.cash, self.broker.cash, now().isoformat()))
        self._last_settle_date = self._load_last_settle()
        self._pos_meta = {}
        # P（审计 PaperOrders F1）：从库恢复 last_price——旧实现置空后 _persist
        # 用 avg_cost 覆盖（每次构造 PaperAccount 都触发：cmd_paper/close_summary/
        # 调度器重启 → 面板浮动盈亏=0、风控止损 pnl_pct 恒 0 失明）
        if self._has_profile_col:
            self._last_prices = {
                p["symbol"]: float(p["last_price"])
                for p in self.store.query(
                    "SELECT symbol, last_price FROM paper_position "
                    "WHERE profile=? AND last_price IS NOT NULL", (self.profile,))}
        else:
            self._last_prices = {
                p["symbol"]: float(p["last_price"])
                for p in self.store.query("SELECT symbol, last_price FROM paper_position")
                if p["last_price"] is not None}
        self._load_pos_meta()
        self._persist_positions()

    def _load_last_settle(self) -> str | None:
        """读"上次结算日"。

        P0（2026-10-25 审查 P0-4，已复核·证实）：旧实现读**裸键**
        `paper_last_settle`，而 `settle()` 写的是 `_state_key(...)`（分轨后为
        `paper_last_settle:star`）——读与写键名不一致 → 分轨账户的幂等检查恒
        失效 → PaperStage 每周期新建账户、同日重跑时再次结算 → **当日买入
        30 分钟后即可卖（T+1 系统性失效）**，两轨 paper 账本偏离回测与真实规则。
        legacy 轨 `_state_key` 返回裸键，行为与旧实现完全一致（向后兼容）。
        """
        key = self._state_key("paper_last_settle")
        row = self.store.query_one("SELECT v FROM app_state WHERE k=?", (key,))
        return row["v"] if row else None

    def _persist_positions(self) -> None:
        # P（2026-08-07 HuntDataExec）：全表重写包进单事务——原实现 DELETE 与
        # INSERT 分开自动提交：并发读者（dashboard/另一进程）在窗口内读空表，
        # 进程在窗口内崩溃则持仓状态永久丢失（明细仍在但持仓错乱）。
        rows = []
        for p in self.broker.positions.values():
            meta = self._pos_meta.get(p.symbol, {})
            _row = {"symbol": p.symbol, "qty": p.qty, "available_qty": p.available_qty,
                    "avg_cost": p.avg_cost,
                    # P：last_price 用最近一次 mark_to_market 的市价（原写 avg_cost，
                    # 面板浮动盈亏恒为 0 且风控止损按成本误判）
                    "last_price": (self._last_prices.get(p.symbol) or p.avg_cost),
                    "realized_pnl": p.realized_pnl,
                    "buy_date": meta.get("buy_date"),
                    "peak_price": meta.get("peak_price")}
            if self._has_profile_col:
                _row["profile"] = self.profile
            rows.append(_row)
        with self.store.transaction():
            # 双轨：DELETE/INSERT 都必须带 profile —— 否则一个轨的"全表重写"
            # 会把另一个轨的持仓整个删掉（2026-10-23 生产实证：科创 2 只持仓
            # 被主板的持久化抹掉）。legacy 轨还要一并清掉 profile IS NULL 的
            # 历史行，否则会与即将插入的行撞 symbol 唯一键（同一天实测踩到）。
            if self._has_profile_col:
                _where, _params = self._pos_where()
                self.store.execute(f"DELETE FROM paper_position {_where}", _params)
                if rows:
                    self.store.executemany(
                        "INSERT INTO paper_position(symbol, qty, available_qty, avg_cost, "
                        "last_price, realized_pnl, buy_date, peak_price, profile) "
                        "VALUES(:symbol,:qty,:available_qty,:avg_cost,:last_price,"
                        ":realized_pnl,:buy_date,:peak_price,:profile)", rows)
            else:
                self.store.execute("DELETE FROM paper_position")
                if rows:
                    self.store.executemany(
                        "INSERT INTO paper_position(symbol, qty, available_qty, avg_cost, last_price, "
                        "realized_pnl, buy_date, peak_price) "
                        "VALUES(:symbol,:qty,:available_qty,:avg_cost,:last_price,"
                        ":realized_pnl,:buy_date,:peak_price)", rows)

    def _load_pos_meta(self) -> None:
        """持仓附加元信息（buy_date/peak_price）——风险规则（P0-4）需要。"""
        self._pos_meta: dict[str, dict] = {}
        try:
            where, params = self._pos_where()
            for r in self.store.query(
                    f"SELECT symbol, buy_date, peak_price FROM paper_position {where}",
                    params):
                self._pos_meta[r["symbol"]] = {"buy_date": r.get("buy_date"),
                                                "peak_price": r.get("peak_price")}
        except Exception:  # noqa: BLE001
            pass

    def settle(self, date: str | None = None) -> None:
        """T+1 结算：仅当日期变化时生效（当日多次调用幂等）。

        周期为 30 分钟，若每周期都 next_day()，当日买入 30 分钟后即可卖出，
        与真实 T+1 语义不符；last_settle_date 持久化到 app_state，重启不丢。
        """
        d = date or now().date().isoformat()
        if d == self._last_settle_date:
            return
        with self.store.transaction():
            self.broker.next_day()
            self._last_settle_date = d
            self.store.execute(
                "INSERT OR REPLACE INTO app_state(k, v) VALUES(?, ?)",
                (self._state_key("paper_last_settle"), d))
            self._persist_positions()

    def _save_account(self, market_value: float) -> None:
        # 双轨：必须按 profile 更新——旧实现恒 WHERE id=1，导致主板账户把数字
        # 写进科创板账户行（2026-10-23 生产实证：科创现金变成主板的 452,062）。
        if self._has_profile_col:
            self.store.execute(
                "UPDATE paper_account SET cash=?, market_value=?, total_asset=?, updated_at=? "
                "WHERE profile=?",
                (self.broker.cash, market_value, self.broker.cash + market_value,
                 now().isoformat(), self.profile))
        else:
            self.store.execute(
                "UPDATE paper_account SET cash=?, market_value=?, total_asset=?, updated_at=? WHERE id=1",
                (self.broker.cash, market_value, self.broker.cash + market_value,
                 now().isoformat()))

    def record_trade(self, trade, cycle_id: str) -> None:
        # 事务：成交记录与持仓快照一致（P3-1，中途异常不回留下半成品）
        with self.store.transaction():
            if self._has_profile_col:
                self.store.execute(
                    "INSERT INTO paper_trade(ts, symbol, side, price, qty, fee, cash_after, "
                    "realized_pnl, cycle_id, profile) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (trade.ts, trade.symbol, trade.side, trade.price, trade.qty, trade.fee,
                     trade.cash_after, trade.pnl, cycle_id, self.profile))
            else:
                self.store.execute(
                    "INSERT INTO paper_trade(ts, symbol, side, price, qty, fee, cash_after, realized_pnl, cycle_id) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    (trade.ts, trade.symbol, trade.side, trade.price, trade.qty, trade.fee,
                     trade.cash_after, trade.pnl, cycle_id))
            if trade.side == "buy":
                meta = self._pos_meta.setdefault(trade.symbol, {})
                meta["buy_date"] = meta.get("buy_date") or str(trade.ts)[:10]
                meta["peak_price"] = max(float(meta.get("peak_price") or 0.0), trade.price)
            elif trade.side == "sell":
                pos = self.broker.positions.get(trade.symbol)
                if pos is None or pos.qty <= 0:
                    self._pos_meta.pop(trade.symbol, None)
            self._persist_positions()

    def mark_to_market(self, prices: dict[str, float], ts: str) -> PaperSnapshot:
        # 更新峰值价（移动止盈需要）与最新价（last_price 持久化，P）
        self._last_prices = {str(s): float(p) for s, p in prices.items() if p}
        for sym, p in self.broker.positions.items():
            px = prices.get(sym)
            if px:
                meta = self._pos_meta.setdefault(sym, {})
                meta["peak_price"] = max(float(meta.get("peak_price") or 0.0), float(px))
        mv = self.broker.market_value(prices)
        with self.store.transaction():  # P3-1：账户/持仓/权益历史一致
            self._save_account(mv)
            self._persist_positions()
            # 双轨：paper_equity 主键已迁移为 (ts, profile)，两轨同刻各写一行
            if self._has_profile_col:
                self.store.execute(
                    "INSERT OR REPLACE INTO paper_equity(ts, cash, market_value, total_asset, profile) "
                    "VALUES(?,?,?,?,?)",
                    (ts, self.broker.cash, mv, self.broker.cash + mv, self.profile))
            else:
                self.store.execute(
                    "INSERT OR REPLACE INTO paper_equity(ts, cash, market_value, total_asset) "
                    "VALUES(?,?,?,?)",
                    (ts, self.broker.cash, mv, self.broker.cash + mv))
        return PaperSnapshot(cash=self.broker.cash, market_value=mv,
                             total_asset=self.broker.cash + mv,
                             positions=[{"symbol": p.symbol, "qty": p.qty,
                                         "available_qty": p.available_qty,
                                         "avg_cost": p.avg_cost,
                                         "buy_date": (self._pos_meta.get(p.symbol) or {}).get("buy_date"),
                                         "peak_price": (self._pos_meta.get(p.symbol) or {}).get("peak_price"),
                                         "last_price": prices.get(p.symbol, p.avg_cost)}
                                        for p in self.broker.positions.values()])
