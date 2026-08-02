"""标签生成（searchsorted 批量实现，支持全市场大数据量）。

ret_fwd = close_{t+1+h} / open_{t+1} - 1 - cost_rate
（信号 T 收盘产生 → T+1 开盘入场，持有 h 个交易日 → T+1+h 收盘出场，
与回测/实盘成交时序一致，可扣双边交易成本，Codex P1 修复）。
注意：标签天然使用未来数据，但只用于训练目标；特征计算严格只用 <=T 数据，
两者在管线中彻底解耦，标签列绝不进入特征。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_labels(features: pd.DataFrame, bars_by_symbol: dict[str, pd.DataFrame],
                h: int, threshold: float, cost_rate: float = 0.0) -> pd.DataFrame:
    """为特征表附加 ret_fwd 与 y_buy 标签列。

    cost_rate: 双边交易成本（佣金+印花税+滑点）从收益中扣除；0 表示不扣。
    """
    out = features.copy()
    ret = np.full(len(out), np.nan, dtype=float)
    vol20 = np.full(len(out), np.nan, dtype=float)

    # 预构建每只股票的 (日期数组, 收盘数组, 开盘数组)
    sym_bars: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sym, b in bars_by_symbol.items():
        if b is None or b.empty:
            continue
        bb = b.sort_values("trade_date")
        sym_bars[sym] = (pd.to_datetime(bb["trade_date"]).values,
                         bb["close"].astype(float).values,
                         bb["open"].astype(float).values)

    date_vals = pd.to_datetime(out["date"]).values
    symbols = out["symbol"].values
    group_idx = {}
    for i, s in enumerate(symbols):
        group_idx.setdefault(s, []).append(i)

    for sym, idxs in group_idx.items():
        bars = sym_bars.get(sym)
        if bars is None:
            continue
        bar_dates, closes, opens = bars
        idxs = np.asarray(idxs, dtype=int)
        d = date_vals[idxs]
        pos = np.searchsorted(bar_dates, d, side="right") - 1   # 最近 <= d 的 bar
        valid = pos >= 0
        if not valid.any():
            continue
        # T+1 开盘入场（信号 T 收盘产生，与回测一致）；出场 T+1+h 收盘
        entry = np.full(len(idxs), np.nan)
        entry_pos = pos + 1
        entry_ok = entry_pos < len(opens)
        entry[entry_ok] = opens[np.clip(entry_pos, 0, len(opens) - 1)][entry_ok]
        exit_pos = pos + 1 + h
        has_future = exit_pos < len(closes)
        close_exit = closes[np.clip(exit_pos, 0, len(closes) - 1)]
        r = np.full(len(idxs), np.nan)
        m = valid & entry_ok & has_future & (entry != 0)
        # P0-3 除权跳变守卫：前复权数据在除权日 T+1 开盘相对 T 收盘的 gap
        # 会异常跳变（超过所有板块涨跌停幅度 20%），此类样本剔除，防止
        # 除权/拆股污染训练标签。
        prev_close = closes[np.clip(pos, 0, len(closes) - 1)]
        gap = np.full(len(idxs), np.nan)
        gap[m] = entry[m] / prev_close[m] - 1.0
        m &= np.abs(gap) <= 0.21
        r[m] = close_exit[m] / entry[m] - 1.0 - cost_rate
        ret[idxs] = r
        # 已实现波动率 vol20[t] = std(log收益[t-20..t-1])（只用 <=T 数据，P1-8）
        lr = pd.Series(np.diff(np.log(closes)))
        roll = lr.rolling(20).std().to_numpy()
        v = np.full(len(closes), np.nan)
        v[20:] = roll[19:]
        vol20[idxs] = v[pos]

    out["ret_fwd"] = ret.astype("float32")
    out["ret_vol20"] = vol20.astype("float32")
    out["y_buy"] = np.where(pd.notna(ret), (ret > threshold).astype(float), np.nan).astype("float32")
    # 超额收益标签：减去当日全市场（等权）前向收益均值，剥离市场 beta
    df = out[["date", "ret_fwd"]].copy()
    date_mean = df.groupby("date")["ret_fwd"].transform("mean")
    out["ret_fwd_excess"] = np.where(pd.notna(ret), ret - date_mean, np.nan).astype("float32")
    # 风险调整收益（P1-8）：消除高波动偏好；波动率缺失时为 NaN
    out["ret_fwd_risk_adj"] = np.where(
        (pd.notna(ret)) & (vol20 > 1e-12), ret / np.where(vol20 > 1e-12, vol20, np.nan), np.nan).astype("float32")
    # 截面分位二值标签（P1-8）：当日 top 20%，不受牛熊阈值漂移影响（辅助 AUC 用）
    pct = out.groupby("date")["ret_fwd"].rank(pct=True)
    out["y_buy_q"] = np.where(pd.notna(ret), (pct > 0.8).astype(float), np.nan).astype("float32")
    # 板块标识（静态，无未来信息）：用于板块内排序分组
    # 688/689=科创板（STAR），300/301/302=创业板（ChiNext），其余=主板
    syms = out["symbol"].astype(str)
    out["board"] = np.where(syms.str.startswith(("688", "689")), "688",
                            np.where(syms.str.startswith(("300", "301", "302")), "300", "main"))
    return out
