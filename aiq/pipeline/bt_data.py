"""回测/回放共享的数据准备（P 重写：消除 backtest.py 与 replay.py 两套复制）。

同一份 加载→特征 逻辑供两处调用，保证 benchmark 注入、指数相对收益列、
市场状态列在生产、回测、回放三条路径完全一致（训练/推理列集漂移的根因治理）。
"""

from __future__ import annotations

import logging

import pandas as pd

from aiq.data.industry import load_industry_map
from aiq.features.pipeline import (build_market_state, compute_features_bulk,
                                   load_sentiment_by_date)
from aiq.pipeline.backtest import _load_bars

log = logging.getLogger(__name__)

# C8（2026-10-27 审计）：回测/回放的实盘股票池口径常量——必须与
# aiq/data/universe.py::build_universe 保持一致（那才是实盘真正用的过滤器）。
_LIVE_UNIVERSE_PRICE_MIN = 5.0
_LIVE_UNIVERSE_PRICE_MAX = 500.0
_LIVE_UNIVERSE_MKTCAP_MIN = 2e9


def _resolve_benchmark(cfg: dict, store) -> str:
    """A7（2026-10-27 审计）：回测基准必须是**指数**，不能是撞码个股。

    历史事故：`backtest.benchmark=000688` 实为国城矿业个股，超额收益一直拿
    个股价格曲线算。本函数统一走 fix-data 新建的 `aiq/data/index_guard.py`
    （`resolve_benchmark(store, wanted, fallback="000300") -> (sym, reason)`）；
    模块尚不存在时**回退配置值并告警**（保证旧环境可运行），解析结果写回 cfg，
    使同一 cfg 的调用方（回测/回放的 benchmark 曲线取数）拿到同一基准。
    """
    wanted = str((cfg.get("backtest") or {}).get("benchmark") or "000300")
    try:
        from aiq.data.index_guard import resolve_benchmark  # type: ignore
    except Exception as exc:  # noqa: BLE001
        log.warning("index_guard 不可用（基准校验跳过，沿用 %s）: %s", wanted, exc)
        return wanted
    try:
        sym, reason = resolve_benchmark(store, wanted, fallback="000300")
        sym = str(sym or wanted)
        if sym != wanted:
            log.warning("基准校验：%s 不是指数 → 改用 %s（%s）", wanted, sym, reason)
            cfg.setdefault("backtest", {})["benchmark"] = sym
        elif reason:
            log.info("基准校验通过：%s（%s）", sym, reason)
        return sym
    except Exception as exc:  # noqa: BLE001
        log.warning("基准解析失败（沿用 %s）: %s", wanted, exc)
        return wanted


def _live_universe_mask(features, bars_by_symbol,
                        instrument_df=None, valuation_df=None):
    """C8（2026-10-27 审计）：回测/回放股票池与实盘同源过滤（返回 bool Series）。

    实盘 `build_universe` 过滤：ST/退、5<=price<=500、market_cap>=2e9、无报价。
    回测此前只用 `instrument.status='active'` → 会交易实盘根本不买的标的。实测
    窗口（2025-11-21~2026-10-26 主板 3192 只 / 709,996 行）：ST/退 4.6% 行、
    close<5 16.7% 行、market_cap<2e9 4.5% 行；ST 组 20 日前向截面超额 −2.11%
    （非 ST +0.10%）——不修则回测→实盘不可迁移。

    口径近似（已注明，避免误当精确复刻）：
      - ST 用 instrument **当前名称**近似（历史 ST 状态未入库）；
      - price 用当日**收盘价**近似实盘快照价；
      - market_cap 来自 daily_valuation；缺失视为通过（实盘快照缺市值列时也跳过该过滤）。
    """
    import pandas as _pd

    if features is None or len(features) == 0:
        return _pd.Series([], dtype=bool)
    _f = _pd.DataFrame({
        "symbol": features["symbol"].astype(str).str.zfill(6).to_numpy(),
        "trade_date": _pd.to_datetime(features["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
    })
    # ① ST/退（当前名称近似）
    _bad: set[str] = set()
    if instrument_df is not None and len(instrument_df):
        _i = instrument_df.copy()
        _i["symbol"] = _i["symbol"].astype(str).str.zfill(6)
        _bad = set(_i.loc[_i["name"].fillna("").astype(str)
                          .str.contains("ST|退", na=False), "symbol"])
    # ② 当日收盘价（与实盘"无报价/价格区间"同源）
    _parts = []
    for _s, _b in (bars_by_symbol or {}).items():
        if _b is None or len(_b) == 0 or str(_s) in ("000300",):
            continue
        _d = _b[["trade_date", "close"]].copy()
        _d["symbol"] = str(_s).zfill(6)
        _parts.append(_d)
    if _parts:
        _px = _pd.concat(_parts, ignore_index=True)
        _px["trade_date"] = _pd.to_datetime(_px["trade_date"]).dt.strftime("%Y-%m-%d")
        _px["close"] = _pd.to_numeric(_px["close"], errors="coerce")
        # 防御：同一 (symbol, date) 只保留一行（脏数据/重复 bar 不应把 features 放大）
        _px = _px.drop_duplicates(subset=["symbol", "trade_date"], keep="last")
        _f = _f.merge(_px, on=["symbol", "trade_date"], how="left")
    else:
        _f["close"] = float("nan")
    # ③ 流通市值
    if valuation_df is not None and len(valuation_df):
        _v = valuation_df.copy()
        _v["symbol"] = _v["symbol"].astype(str).str.zfill(6)
        _v["trade_date"] = _v["trade_date"].astype(str).str.slice(0, 10)
        _f = _f.merge(_v[["symbol", "trade_date", "market_cap"]],
                      on=["symbol", "trade_date"], how="left")
    else:
        _f["market_cap"] = float("nan")
    _close = _pd.to_numeric(_f["close"], errors="coerce")
    _cap = _pd.to_numeric(_f["market_cap"], errors="coerce")
    _ok = ((~_f["symbol"].isin(_bad))
           & _close.notna()
           & (_close >= _LIVE_UNIVERSE_PRICE_MIN)
           & (_close <= _LIVE_UNIVERSE_PRICE_MAX)
           & (_cap.isna() | (_cap >= _LIVE_UNIVERSE_MKTCAP_MIN)))
    return _pd.Series(_ok.to_numpy(), index=features.index)


def prepare_bt_data(store, cfg: dict, start: str, end: str, dv: str, *,
                    tag: str, prog=None, include_benchmark: bool = True,
                    boards: list[str] | None = None) -> dict:
    """加载行情/基本面/指数并生成特征（预热 200 天，特征 MIN_BARS=65）。

    include_benchmark=True 时把 cfg.backtest.benchmark（默认 000300）注入 bars
    白名单——指数不在 instrument 表，不注入则 f_rel_ret_5/20/60 列缺失，
    训练带指数列的模型在预测时 KeyError（audit HIGH bug，原 replay 路径残留）。

    A7（2026-10-27 审计）：基准取数统一走 `_resolve_benchmark` → index_guard，
    防止 `benchmark` 配成撞码个股（000688）把超额收益算成个股曲线。

    C8（2026-10-27 审计）：`backtest.live_universe_parity=true` 时特征表按实盘
    股票池口径过滤（ST/退、5<=price<=500、market_cap>=2e9、无报价）；默认 False
    保持历史回测口径可比。

    返回 dict: bars_by_symbol / fund_by_symbol / index_bars / features /
    sentiment_by_date / market_state / benchmark。
    """
    warmup_start = (pd.Timestamp(start) - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
    symbols = [r["symbol"] for r in store.query("SELECT symbol FROM instrument WHERE status='active'")]
    if boards:
        # P1-2（2026-10-25 审查）：分轨回放只加载本轨板块——否则 main 轨回放会给
        # 科创板标的打分（旧实现恒用全市场），还白载 4,000 只数据浪费内存。
        _pref = tuple(str(b) for b in boards)
        symbols = [x for x in symbols if str(x)[:3] in _pref]
        if not symbols:
            raise RuntimeError(f"板块过滤后无标的（boards={list(boards)}）")
    bench: str | None = None
    if include_benchmark:
        # A7：基准必须是真指数（index_guard 校验；模块缺失时回退配置值并告警）
        bench = _resolve_benchmark(cfg, store)
        # 000300 固定加入：回测基准与 regime 分段依赖（原基准 000688 是撞码个股）
        symbols = list(dict.fromkeys([*symbols, bench, "000300"]))
    bars_by_symbol = _load_bars(store, symbols, dv, warmup_start, end, min_bars=65)
    if prog:
        prog("数据", 10, f"行情加载完成（{len(bars_by_symbol)} 只，含预热）")
    # P1-11（2026-10-25 审查，已复核·证实）：批量接口 load_fundamentals_many
    # 早已存在却仍逐只发 SQL（5,535 只 → 数千次往返）。改批量。
    fund_by_symbol: dict[str, pd.DataFrame] = {}
    try:
        _fund_rows = store.load_fundamentals_many(list(bars_by_symbol.keys()), dv)
        for sym, rows in _fund_rows.items():
            if rows:
                fund_by_symbol[sym] = pd.DataFrame(rows)
    except Exception as e:  # noqa: BLE001
        log.warning("基本面批量加载失败（退化为无基本面）: %s", e)
    idx_rows = store.load_bars("000300", dv, start=warmup_start, end=end)
    index_bars = None
    if len(idx_rows) >= 100:
        index_bars = pd.DataFrame(idx_rows)
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])
    valuation_by_symbol: dict[str, pd.DataFrame] = {}
    try:
        # P1-11（2026-10-25 审查，已复核·证实）：**不传 start/end = 全市场全量**
        # （daily_valuation 实测 666 万行）——docstring 自认这是"生产 OOM 的直接原因"。
        # 特征只需要预热起点之后的数据；估值分位类特征按 3 年回看，故再前移 3 年。
        _val_start = (pd.Timestamp(warmup_start)
                      - pd.Timedelta(days=365 * 3)).strftime("%Y-%m-%d")
        val_rows = store.load_valuation_many(
            list(bars_by_symbol.keys()), dv, _val_start, end)
        for sym, rows in val_rows.items():
            if rows:
                valuation_by_symbol[sym] = pd.DataFrame(rows)
    except Exception as e:  # noqa: BLE001
        log.warning("回测估值数据加载失败（估值特征全 NaN）: %s", e)
    sentiment_by_date = load_sentiment_by_date(store)
    market_state = build_market_state(index_bars, bars_by_symbol=bars_by_symbol,
                                      sentiment_by_date=sentiment_by_date)
    # P（2026-08-21 M4 行业动量）：回放/回测与训练同口径（全市场 bars 构建）
    from aiq.features.pipeline import build_industry_momentum
    _ind_map = load_industry_map(store)
    ind_mom = build_industry_momentum(bars_by_symbol, _ind_map)
    # P1-3（2026-10-25 审查，已复核·证实）：**必须接 industry_state**。
    # 旧实现只传了 industry_momentum，没传 industry_state → f_ind_flow_5/20、
    # f_ind_newhigh_60、f_ind_rsi14、f_ind_pb_pct、f_cu_mom_20/60 这 7 个
    # **在役特征**在全部回测/回放/扫描中恒为 NaN，被 predict 用训练均值填充 →
    # 回测口径 ≠ 实盘口径（实盘与训练早已接线）。接线块照抄 train.py:451-472。
    # 注意：三个长表都带时间窗，避免重蹈 P1-11 的全量加载 OOM。
    from aiq.features.pipeline import build_industry_state
    _st_start = (pd.Timestamp(warmup_start)
                 - pd.Timedelta(days=365 * 3)).strftime("%Y-%m-%d")
    try:
        _ff = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, main_net, amount FROM fund_flow_daily "
            "WHERE trade_date>=? AND trade_date<=?", (_st_start, end)))
    except Exception as _e:  # noqa: BLE001
        log.warning("资金流长表加载失败（flow 特征全 NaN）: %s", _e)
        _ff = None
    try:
        _pv = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, pb_mrq FROM daily_valuation "
            "WHERE pb_mrq IS NOT NULL AND trade_date>=? AND trade_date<=? "
            "AND data_version=?",          # ← 双版本共存必须过滤（否则 pivot 重复键崩）
            (_st_start, end, dv)))
    except Exception as _e:  # noqa: BLE001
        log.warning("估值长表加载失败（pb 分位特征全 NaN）: %s", _e)
        _pv = None
    try:
        _cu = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, close FROM commodity_daily "
            "WHERE trade_date<=?", (end,)))
    except Exception as _e:  # noqa: BLE001
        log.warning("商品期货表加载失败（铜动量特征全 NaN）: %s", _e)
        _cu = None
    ind_state = build_industry_state(bars_by_symbol, _ind_map, _ff, _pv, _cu)
    log.info("回测行业状态字典: %d 个交易日", len(ind_state))

    # 2026-10-28（P1c）：特征计算并行度从 cfg.ml.feature_workers 取（默认 0=串行，
    # 行为与旧版一致）；远程大内存机可配 N>1 走进程池。任务函数已是模块级
    # （aiq.features.pipeline._bulk_chunk_task）→ Windows spawn 可 pickle。
    _fw = int(((cfg or {}).get("ml") or {}).get("feature_workers", 0) or 0)
    if _fw > 1:
        log.info("回测特征并行：workers=%d（cfg.ml.feature_workers）", _fw)
    features = compute_features_bulk(bars_by_symbol, fund_by_symbol, tag,
                                     index_bars=index_bars,
                                     industry_map=_ind_map,
                                     sentiment_by_date=sentiment_by_date,
                                     market_state_by_date=market_state,
                                       valuation_by_symbol=valuation_by_symbol,
                                     industry_momentum_by_date=ind_mom,
                                     industry_state_by_date=ind_state,
                                       include_legacy_cs=True,
                                     workers=_fw or None)
    if features.empty:
        raise RuntimeError(f"特征表为空，无法{tag}")
    features = features[features["date"].astype(str) >= start]
    # ---- C8（2026-10-27 审计）：实盘股票池同源过滤（默认关闭=旧口径） ----
    if bool((cfg.get("backtest") or {}).get("live_universe_parity", False)):
        try:
            _fmin = str(features["date"].min())[:10] if len(features) else start
            _inst = pd.DataFrame(store.query("SELECT symbol, name FROM instrument"))
            _vals = pd.DataFrame(store.query(
                "SELECT symbol, trade_date, market_cap FROM daily_valuation "
                "WHERE data_version=? AND trade_date>=? AND trade_date<=?",
                (dv, _fmin, end)))
            _mask = _live_universe_mask(features, bars_by_symbol, _inst, _vals)
            _n0 = len(features)
            features = features[_mask.to_numpy()].copy()
            log.info("C8 实盘池同源过滤：%d → %d 行（剔除 %.1f%%：ST/退、"
                     "价格<%.0f 或>%.0f、市值<%.1f 亿、无报价）",
                     _n0, len(features), 100.0 * (1 - len(features) / max(1, _n0)),
                     _LIVE_UNIVERSE_PRICE_MIN, _LIVE_UNIVERSE_PRICE_MAX,
                     _LIVE_UNIVERSE_MKTCAP_MIN / 1e8)
            if len(features) == 0:
                raise RuntimeError("C8 实盘池过滤后特征表为空（检查数据/口径）")
        except Exception as _e_c8:  # noqa: BLE001
            log.warning("C8 实盘池过滤失败（保留原口径继续）: %s", _e_c8)
    if prog:
        prog("特征", 30, f"特征表 {len(features)} 行（预热段已剔除）")
    return {"bars_by_symbol": bars_by_symbol, "fund_by_symbol": fund_by_symbol,
            "index_bars": index_bars, "features": features,
            "sentiment_by_date": sentiment_by_date, "market_state": market_state,
              "valuation_by_symbol": valuation_by_symbol,
              # A7：实际生效的基准代码（可能被 index_guard 从撞码个股纠正）
              "benchmark": bench}
