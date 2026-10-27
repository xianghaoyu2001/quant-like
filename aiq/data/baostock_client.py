"""baostock **唯一访问入口**（2026-10-27 标注）。

================================ 先读这一段 ================================

**禁止**在其它脚本里裸写 `import baostock as bs; bs.login()`。
所有 baostock 访问都必须经过本模块的 `_query_df()` / `fetch_daily()` /
`fetch_valuation()` —— 那里封装了三件保命的事：

1. `_query_df()` 把"查询 + 取行"整段放进 `_lock`：baostock 的 ResultData 游标
   **不可并发**，同一 TCP 会话上两次 `rs.next()` 交错会读到对方的行。
2. `_ensure_login()` 接 `rate_guard.guarded_login()`（每进程登录上限、最小间隔、
   `10001011` 黑名单立即抛 `DataProviderBanned`）与
   `login_budget.consume_login()`（**跨进程**预算：6/小时、20/天）。
3. `reset_login()` 供会话失效（Broken pipe / 10002007）后重连一次。

## 为什么这条是铁律（真实事故，见 docs/FETCH_POLICY.md）

- 2026-10-24：按股票逐个 `bs.login()` → 本地 IP 被拉黑，次日才恢复
- 2026-10-25：8 worker 并发 → **2 分钟内**被封
- 2026-10-25：批量任务旁跑"只查一条验证"的探测 → 主任务速率 28→2.4 只/分
- 2026-10-25：单会话连跑 2 小时 → 速率 42→0.45 只/分（要分批重启会话）
- **2026-10-27：为补成交额临时写了两个散装脚本（各自 login），绕开全部护栏
  ——当天早些时候刚被封过。两个脚本已删除，统一为 `scripts/backfill_baostock.py`。**

## 官方规则（https://www.baostock.com/blacklist）

- 每日 API 请求 **≤ 50,000 次**；**不允许并发连接**
- 首次被封冻结 **6 小时**；同年再次被封 = **年度累计次数 × 6 小时**（累加惩罚）
- 黑名单错误码 **`10001011`** → 立即停手，**不要重试**（重试会累加罚期）

> 官方**没有**公布每秒速率上限。稀缺的是**登录次数**与**并发**，不是查询速度。
> 正解：**1 次登录 + 大量串行查询**，而不是每个任务开新脚本重新登录。

写新脚本前过一遍 `docs/FETCH_POLICY.md` 第四节的检查清单。

============================================================================

原始说明：baostock 财务数据源（免费、无 token，提供公告日 pubDate）。
东财财务接口在本机被封锁，改用 baostock 提供季度财报（ROE/净利增速/营收增速等），
按公告日（pubDate）对齐，满足防未来函数要求。
"""

from __future__ import annotations

import logging
import threading

import pandas as pd

logger = logging.getLogger(__name__)

# P（2026-10-23）：必须是 RLock —— `_query_df` 持锁后会调用 `_ensure_login()`，
# 后者也要拿同一把锁；非重入 Lock 会在**首次查询**时自死锁（实测卡死 5 分钟无输出）。
_lock = threading.RLock()
_logged_in = False


def _ensure_login() -> None:
    """确保本进程已登录 baostock（幂等）。

    P2-2（2026-10-25）：此前这里是裸 `bs.login()`，而专门为此写的
    `aiq/data/rate_guard.py` **零调用**——账本里"已加护栏"的表述不实。
    现接入护栏，三件事：① 本进程登录次数上限（默认 2，超过说明调用方把
    login 放进循环了）② 登录间隔 ≥2s ③ 识别 `10001011`（黑名单）立即抛
    `DataProviderBanned`，不再"失败后继续重试"把封禁时间拉长。
    """
    global _logged_in
    if _logged_in:
        return
    with _lock:
        if _logged_in:
            return
        # 2026-10-25：**跨进程登录预算**。rate_guard 的计数是进程内的，重启即归零；
        # 而当天的封禁正是"会话退化后反复重启"（26 分钟 3 次登录）+ 当天多次探测
        # 累计约 20 次造成的。这里在真正登录前先消费一次预算，超限直接抛错不发请求。
        try:
            from aiq.config import load_config
            from aiq.data.login_budget import consume_login

            consume_login(load_config()["paths"]["data_dir"])
        except ImportError:
            pass
        except Exception as _be:
            from aiq.data.login_budget import LoginBudgetExceeded

            if isinstance(_be, LoginBudgetExceeded):
                raise
            # 配置/文件系统异常不应阻断取数，但要在日志里留痕
            import logging as _lg
            _lg.getLogger(__name__).warning("登录预算检查失败（继续）: %s", _be)

        from aiq.data.rate_guard import DataProviderBanned, guarded_login

        # 会话被服务端断开（Broken pipe / 10002007）时**必须能重连**——否则
        # 一次网络抖动会让整批任务全灭（2026-10-25 服务器实测：8 并发被断连后
        # 护栏拒绝重登，5,202 只全部失败）。重试间隔递增，仍受最小间隔与封禁码约束。
        import time as _time

        last = ""
        for attempt in range(3):
            try:
                ok = guarded_login(min_interval_s=2.0 + 2.0 * attempt)
            except DataProviderBanned:
                raise
            if ok:
                _logged_in = True
                return
            last = "登录次数超限"
            _time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(
            f"baostock 登录失败（已重试 3 次）：{last}。若确为按实体循环登录，"
            "这正是在 10-24 把本机 IP 送进黑名单的成因——先修调用方，别加次数")


def reset_login() -> None:
    """标记"当前会话已失效"，下次 `_ensure_login` 会重新登录。

    调用时机：查询返回网络类错误码（如 10002007 网络接收错误）或抛 Broken pipe。
    不这样做的话 `_logged_in` 恒为 True，断连后每个标的都会持续失败而不再重连。
    """
    global _logged_in
    with _lock:
        _logged_in = False


def _bs_code(symbol: str) -> str:
    """A 股代码 → baostock 格式（sh./sz.；**北交所不支持**，见 supports_symbol）。"""
    return ("sh." if symbol.startswith("6") else "sz.") + symbol


def _query_df(fn, *args, **kwargs) -> pd.DataFrame:
    """执行 baostock 查询并取全部行。

    P（2026-10-23 A 审计）：baostock 的 ResultData 游标**不可并发** —— 同一 TCP
    会话上两次 `rs.next()` 交错会让两个查询读到对方的行。原先 `_lock` 只保护
    login，ThreadPoolExecutor 调用方（fetch_valuation）会静默串数据。这里把
    "查询 + 取行"整段放进锁内；代价是查询串行化（实测单只 25 日窗口 ~0.2s）。
    """
    with _lock:
        _ensure_login()
        import baostock as bs  # noqa: F401  (确保已导入)
        rs = fn(*args, **kwargs)
        fields = []
        rows = []
        while rs.error_code == "0" and rs.next():
            if not fields:
                fields = list(rs.fields)
            rows.append(rs.get_row_data())
        if rs.error_code != "0":
            logger.warning("baostock 查询失败: %s", rs.error_msg)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows, columns=fields)


def fetch_daily(symbol: str, start: str, end: str) -> pd.DataFrame:
    """日线（前复权 adjustflag=2）。独立 TCP 通道，不受 HTTP fake-IP/限流影响。

    返回列：symbol/trade_date/open/high/low/close/volume/amount。
    注意：baostock 当日数据收盘后较晚才更新（滞后一天常见），
    适合补历史与降级兜底。
    """
    import baostock as bs
    code = _bs_code(symbol)
    df = _query_df(bs.query_history_k_data_plus,
                   code=code,
                   fields="date,open,high,low,close,volume,amount",
                   start_date=str(start)[:10],
                   end_date=str(end)[:10],
                   frequency="d", adjustflag="2")
    if df.empty:
        return df
    df = df.rename(columns={"date": "trade_date"})
    df["symbol"] = symbol
    for col in ("open", "high", "low", "close", "volume", "amount"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount"]]


def supports_symbol(symbol: str) -> bool:
    """baostock 只覆盖 sh./sz. 两市 —— **不含北交所**（920/83x/87x/430）。

    实测：`bs.query_history_k_data_plus("bj.920000", ...)` 返回
    `error_code=10004011 股票代码未标识sh或sz`。调用方需显式跳过并计数，
    否则会把"查不到"误当成"该股无估值"。
    """
    return not str(symbol).startswith(("4", "8", "920"))


def fetch_valuation(symbol: str, start: str, end: str) -> pd.DataFrame:
    """逐日估值（peTTM/pbMRQ/psTTM/换手率）—— 填补 daily_valuation 的缺口。

    返回列：symbol/trade_date/pe_ttm/pb_mrq/ps_ttm/turnover_rate。
    - 估值比率与复权无关，用 adjustflag=3（不复权价格口径）取数；
    - `turn` 单位是**百分数**（0.34 = 0.34%），与东财 f8 / 新浪 turnover 同口径；
    - 停牌日的 `turn` 为空串 → NaN（pe/pb/ps 由 baostock 保留停牌前值，与库内
      其它源行为一致）；
    - 亏损股的 peTTM 为**负数**（实测 301001 = -165.8）——这是有效信息，保留，
      不做 0/负值截断；
    - baostock 无历史市值字段，`market_cap` 由其它源（东财快照/新浪股本）负责。
    北交所代码不支持（见 `supports_symbol`），返回空 DataFrame。
    """
    if not supports_symbol(symbol):
        logger.info("baostock 不支持北交所代码 %s（跳过估值）", symbol)
        return pd.DataFrame()
    import baostock as bs
    code = _bs_code(symbol)
    df = _query_df(bs.query_history_k_data_plus,
                   code=code,
                   fields="date,peTTM,pbMRQ,psTTM,turn",
                   start_date=str(start)[:10],
                   end_date=str(end)[:10],
                   frequency="d", adjustflag="3")
    if df.empty:
        return df
    df = df.rename(columns={"date": "trade_date", "peTTM": "pe_ttm",
                            "pbMRQ": "pb_mrq", "psTTM": "ps_ttm",
                            "turn": "turnover_rate"})
    df["symbol"] = symbol
    for col in ("pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate"):
        # 空串（停牌 turn）/非数字 → NaN
        df[col] = pd.to_numeric(df[col], errors="coerce")
        # baostock 用 0 表示"该指标不适用"（如无营收的壳公司 psTTM=0）→ 视为缺失。
        # P（2026-10-23）：原实现 `df.replace(0.0, pd.NA)` 会把 pd.NA 灌进 float 列，
        # pandas 2+/3 下整列退化为 object 且 sum/mean 直接炸；改为逐列 mask。
        df[col] = df[col].where(df[col] != 0.0, other=float("nan"))
    return df[["symbol", "trade_date", "pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate"]]


def fetch_profit_growth(symbol: str, years: int = 4) -> pd.DataFrame:
    """近 years 年的季度盈利/成长数据（带公告日 pubDate）。

    返回列：announce_date(pubDate), report_date(statDate), roeAvg, npMargin,
    YOYNI(净利同比), YOYEquity, YOYAsset, epsTTM
    """
    import baostock as bs
    code = _bs_code(symbol)
    frames = []
    year = pd.Timestamp.now().year
    for y in range(year - years, year + 1):
        for q in (4, 3, 2, 1):
            try:
                df = _query_df(bs.query_profit_data, code=code, year=y, quarter=q)
                if not df.empty:
                    frames.append(df)
            except Exception as e:  # noqa: BLE001
                logger.warning("baostock 财务查询失败 %s %sQ%s: %s", code, y, q, e)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    keep = {c: c for c in ("pubDate", "statDate", "roeAvg", "npMargin", "epsTTM") if c in out.columns}
    out = out[list(keep)]
    out = out.rename(columns={"pubDate": "announce_date", "statDate": "report_date"})
    out["symbol"] = symbol
    out = out[pd.to_datetime(out["announce_date"], errors="coerce").notna()]
    return out.drop_duplicates(subset=["announce_date", "report_date"]).sort_values("announce_date")
