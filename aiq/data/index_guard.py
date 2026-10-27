"""基准指数 / 个股代码撞车防护（2026-10-27 审计 t1 报告 A7）。

## 问题（为什么需要这个模块）

backtest.benchmark 在 config 里只是一个字符串。历史上曾配成 000688 —— 那其实是
**国城矿业个股**；当前生产库里 000905 / 000852 同样是**个股**（厦门港务 / 石化机械
—— 沪深指数代码与深市股票代码撞车），只有 000300 是真指数，且它**不在 instrument 表**
（指数不是股票）。把撞码代码填进 benchmark，回测会静默拿一只股票的 K 线当"基准"，
基准收益 / 超额收益 / 牛熊分段全部失真，而且没有任何报错 —— 这是审计 A7 要堵的静默失效。

## 判定依据（数据驱动，不维护静态白名单）

1. instrument 表**没有**该 code → 不是（在册）个股，按指数/不可交易代码处理
   （生产 000300 即属此类：指数不在股票表里）；
2. daily_bar 里该 code 的 volume/amount **全部恒 0/NaN** → 指数行情（无成交量）。
   即便它错误地出现在 instrument 表里也拒绝（长期零成交的"个股"当基准同样不可用，
   对基准校验而言拒绝是安全方向）；
3. 其余情况（instrument 在册 ∧ 有成交量）→ 是个股，命中代码撞车。

## 接口

- is_index_symbol(store, sym) -> bool：单点判定（True = 指数/不可交易代码，
  False = 库内个股）。
- resolve_benchmark(store, wanted, fallback="000300") -> (sym, reason)：
  取基准时调用。reason == "" 表示配置代码可用；否则已回退，reason 为人类可读原因
  （**不静默**：本模块自己 logger.error，调用方再落一条带上下文的日志）。

## 注意

- 查询失败（DB 异常/表缺失）时**不阻断回测**：is_index_symbol 返回 False，
  resolve_benchmark 原样返回 wanted 并记 warning —— 校验是防呆，不是新的单点故障。
- 只依赖 store 的 query_one 方法（duck-typed），方便单测直接用 SqliteStore 假库。
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# 默认基准（沪深300）。与 config_schema.BacktestConfig.benchmark 的默认值保持一致。
DEFAULT_BENCHMARK = "000300"


def _norm_symbol(sym) -> str:
    """代码归一化：6 位数字字符串（YAML 里写成数字 300 也能正确补零）。"""
    s = str(sym or "").strip()
    if s.isdigit() and len(s) <= 6:
        return s.zfill(6)
    return s


def _probe(store, sym: str) -> dict | None:
    """一次查清判定所需事实：instrument 在册？daily_bar 行数 / 有量额行数。

    返回 None = 查询失败（调用方按"无法判定"处理，绝不阻断回测）。
    """
    try:
        row = store.query_one(
            "SELECT COUNT(*) AS n FROM instrument WHERE symbol=?", (sym,)) or {}
        in_instrument = int(row.get("n") or 0) > 0
    except Exception as e:  # noqa: BLE001
        logger.warning("基准校验：instrument 查询失败（%s）: %s", sym, e)
        return None
    try:
        row = store.query_one(
            "SELECT COUNT(*) AS n, "
            "SUM(CASE WHEN COALESCE(volume, 0) > 0 "
            "         OR COALESCE(amount, 0) > 0 THEN 1 ELSE 0 END) AS n_traded "
            "FROM daily_bar WHERE symbol=?", (sym,)) or {}
        n_bars = int(row.get("n") or 0)
        n_traded = int(row.get("n_traded") or 0)
    except Exception as e:  # noqa: BLE001
        logger.warning("基准校验：daily_bar 查询失败（%s）: %s", sym, e)
        return None
    return {"in_instrument": in_instrument, "n_bars": n_bars, "n_traded": n_traded}


def is_index_symbol_from_probe(info: dict) -> bool:
    """_probe 结果 → 指数判定（与 is_index_symbol 同判据，供内部复用避免重复查询）。

    判据见模块 docstring；这里是唯一实现，is_index_symbol 只是它的查库壳。
    """
    if not info["in_instrument"]:
        return True
    return info["n_bars"] > 0 and info["n_traded"] == 0


def is_index_symbol(store, sym) -> bool:
    """sym 是否为指数/不可交易代码（而非库内个股）。

    判定（审计 t1 A7）：
    * instrument 无该 code → True（指数不在股票表；如生产 000300）；
    * 有 daily_bar 行但 volume/amount 全部恒 0/NaN → True（指数无成交量）；
    * 其余 → False（在册且有成交量 = 个股）。

    与"个股"撞车的最典型例子：000905（厦门港务）、000852（石化机械）——
    它们 instrument 在册且有成交量，本函数必须返回 False，才能让
    resolve_benchmark 拒绝它们。
    """
    sym = _norm_symbol(sym)
    if not sym:
        return False
    info = _probe(store, sym)
    if info is None:          # 无法判定 → 不误报为指数（不阻断调用方）
        return False
    return is_index_symbol_from_probe(info)


def _reject_reason(store, sym: str) -> str | None:
    """该代码不能当基准的原因；None = 可用（或校验器自身无法判定）。"""
    info = _probe(store, sym)
    if info is None:
        return None                      # 无法判定 → 不因校验器自身故障拒绝
    if not is_index_symbol_from_probe(info):
        return ("库内是**个股**（instrument 在册且有成交量）——"
                "指数代码与个股撞车，不能当基准")
    if info["n_bars"] == 0:
        return "库内 0 行 daily_bar 行情，无法计算基准收益"
    if info["n_bars"] < 2:
        return f"库内仅 {info['n_bars']} 行行情，无法计算基准收益"
    return None


def resolve_benchmark(store, wanted, fallback: str = DEFAULT_BENCHMARK) -> tuple[str, str]:
    """校验配置里的基准代码，必要时回退到 fallback（默认 000300）。

    返回 (实际使用的 sym, reason)：
    * reason == ""：配置代码可用，sym == 配置值；
    * reason != ""：已回退，reason 说明原因。调用方应把它写进日志
      （本模块已 logger.error 一次，不静默）。

    **不静默的语义**（审计 t1 A7）："命中个股 → 记 ERROR 并回退 000300"。
    这里在回退发生时直接 logger.error；调用方再补一条带"配置项/回测窗口"
    上下文的 ERROR，形成两段可追溯记录。

    降级路径：
    * wanted 为空 → 用 fallback；
    * fallback 本身也不可用（无行情）→ 仍返回 fallback 但在 reason 里注明，
      让调用方决定是否继续（回测引擎对 benchmark=None 有兜底，不会崩）。
    """
    wanted_raw = str(wanted or "").strip()
    wanted_sym = _norm_symbol(wanted_raw) or str(fallback or DEFAULT_BENCHMARK)
    fallback_sym = _norm_symbol(fallback) or DEFAULT_BENCHMARK

    reason = _reject_reason(store, wanted_sym)
    if reason is None:
        return wanted_sym, ""

    if wanted_sym == fallback_sym:
        msg = (f"{wanted_sym}: {reason}；fallback 与配置同码，无法回退")
        logger.error("回测基准不可用（审计 t1 A7）：%s", msg)
        return wanted_sym, msg

    fb_reason = _reject_reason(store, fallback_sym)
    if fb_reason is not None:
        msg = (f"{wanted_sym}: {reason}；回退 {fallback_sym} 也不可用：{fb_reason}")
        logger.error("回测基准不可用（审计 t1 A7）：%s", msg)
        return fallback_sym, msg

    msg = f"{wanted_sym}: {reason} → 回退 {fallback_sym}"
    logger.error("回测基准不可用（审计 t1 A7）：%s", msg)
    return fallback_sym, msg
