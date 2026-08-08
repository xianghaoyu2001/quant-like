"""技术面特征 —— 批量滚动实现（单一实现：逐点与离线共用）。

输入必须是 as-of 日线（由 PointInTimeView.bars 提供，已保证无未来数据）。
所有指标用 rolling/ewm 窗口计算，天然满足"只用 <= T 数据"。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_BARS = 65  # 至少 65 个交易日（约 3 个月）才有有效特征


def features_bulk(bars: pd.DataFrame) -> pd.DataFrame:
    """对整段 as-of 日线计算每日技术特征，返回 trade_date 索引的 f_* 表。"""
    if bars is None or bars.empty or len(bars) < MIN_BARS:
        return pd.DataFrame(columns=["trade_date"])

    df = bars.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date").reset_index(drop=True)
    close = df["close"].astype(float)

    out = pd.DataFrame({"trade_date": df["trade_date"]})

    # 动量
    out["f_ret_1"] = close.pct_change(1)
    out["f_ret_5"] = close.pct_change(5)
    out["f_ret_10"] = close.pct_change(10)
    out["f_ret_20"] = close.pct_change(20)
    out["f_ret_60"] = close.pct_change(60)
    out["f_ret_120"] = close.pct_change(120)
    out["f_momentum_20_60"] = out["f_ret_20"] - out["f_ret_60"]

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    # P（审计 TechIndicators）：loss=0（连续上涨窗口）标准 RSI=100；
    # 全平盘（gain=loss=0）为 50。旧实现 loss.replace(0, NaN) → 连续上涨
    # 窗口输出 NaN（特征缺失，模型当缺失处理）。
    _loss0 = loss == 0
    _gain0 = gain == 0
    _rs = gain / loss.replace(0, np.nan)
    _rsi = 100 - 100 / (1 + _rs)
    _rsi = _rsi.where(~_loss0, 100.0)
    _rsi = _rsi.where(~(_loss0 & _gain0), 50.0)
    out["f_rsi_14"] = _rsi

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = dif - dea
    out["f_macd_dif"], out["f_macd_dea"], out["f_macd_hist"] = dif, dea, hist
    out["f_macd_hist_slope"] = hist.diff(3) / close

    # BOLL 距离
    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    out["f_boll_up_dist"] = (mid + 2 * std) / close - 1
    out["f_boll_low_dist"] = (mid - 2 * std) / close - 1

    # ATR(14) 归一化
    high, low = df["high"].astype(float), df["low"].astype(float)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    out["f_atr_14_norm"] = tr.rolling(14).mean() / close

    # 均线距离
    for n in (5, 20, 60):
        out[f"f_ma{n}_dist"] = close.rolling(n).mean() / close - 1

    # 量比（5 日）、OBV 斜率与波动率
    if "volume" in df.columns:
        vol = df["volume"].astype(float)
        # P（2026-08-07 HuntMlFeat）：量比基准多滞了一日——原实现
        # vol.shift(1).rolling(5).mean().shift(1) = 前 2~6 日均量（漏最近 1 日）；
        # 正确 5 日量比 = 当日量 / 前 5 日均量（rolling(5).mean().shift(1)）
        out["f_volume_ratio_5"] = vol / vol.rolling(5).mean().shift(1).replace(0, np.nan)
        out["f_volume_ratio_5"] = out["f_volume_ratio_5"].replace([np.inf, -np.inf], np.nan)
        # OBV 5 日斜率（归一化）
        sign = np.sign(close.diff()).fillna(0)
        obv = (sign * vol).cumsum()
        out["f_obv_slope_5"] = obv.diff(5) / (vol.rolling(5).mean() * close + 1e-9)
    out["f_volatility_20"] = close.pct_change().rolling(20).std()
    out["f_volatility_60"] = close.pct_change().rolling(60).std()
    # P1：对数收益波动（与标签 ret_vol20 同口径，补漏）
    lr = np.log(close / close.shift(1))
    out["f_logvol_20"] = lr.rolling(20).std()
    out["f_logvol_60"] = lr.rolling(60).std()

    # 随机指标 K/D 与区间位置
    low14, high14 = low.rolling(14).min(), high.rolling(14).max()
    rsv = (close - low14) / (high14 - low14).replace(0, np.nan) * 100
    out["f_stoch_k"] = rsv.ewm(alpha=1 / 3, adjust=False).mean()
    out["f_stoch_d"] = out["f_stoch_k"].ewm(alpha=1 / 3, adjust=False).mean()
    hi20, lo20 = high.rolling(20).max(), low.rolling(20).min()
    out["f_range_pos_20"] = (close - lo20) / (hi20 - lo20).replace(0, np.nan)
    out["f_gap_1"] = df["open"].astype(float) / close.shift(1) - 1

    # 涨跌停距离（若日线带 limit_up/down）
    if "limit_up" in df.columns and df["limit_up"].notna().any():
        lu, ld = df["limit_up"].astype(float), df["limit_down"].astype(float)
        out["f_limit_up_dist"] = close / lu - 1
        out["f_limit_down_dist"] = close / ld - 1

    # P：突破/量价特征（牛市行情捕捉；2025-08 等牛市段 IC 主力）
    hi20 = close.rolling(20).max()
    lo20 = close.rolling(20).min()
    out["f_high_20d_dist"] = close / hi20 - 1        # ≤0 = 创 20 日新高附近
    out["f_low_20d_dist"] = close / lo20 - 1         # ≥0 = 创 20 日新低附近
    if "volume" in df.columns:
        vol5 = vol.rolling(5).mean()
        out["f_vol_ratio_5"] = vol / vol5 - 1         # 5 日量比（>0 放量）
        # 创 20 日新高（不含当日）且量比 > 2 → 突破信号
        breakout = ((close >= hi20.shift(1)) & (out["f_vol_ratio_5"] > 1.0)).astype(float)
        out["f_breakout_20"] = breakout
    else:
        out["f_vol_ratio_5"] = np.nan
        out["f_breakout_20"] = np.nan

    # 去掉前 60 行（窗口未满，避免空特征稀释）
    out = out.iloc[60:].reset_index(drop=True)
    return out


def features(bars: pd.DataFrame) -> dict:
    """单个决策点的技术特征（批量实现的最后一行）。"""
    fb = features_bulk(bars)
    if fb.empty:
        return {}
    last = fb.iloc[-1].drop(labels=["trade_date"])
    return {k: (None if pd.isna(v) else float(v)) for k, v in last.items()}
