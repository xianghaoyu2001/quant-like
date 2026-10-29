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
    # P（2026-08-13 因子挖掘）：中短动量差 = 近5日动量 − 20日动量（短期加速）。
    # 实证（research/factor_ic2.py + eval_forward_sel.py）：单因子 IC +0.050、
    # 前向选择最优组合唯一保留（模型级 IC 0.0682→0.0741，+8.6%）；与现有
    # f_momentum_20_60（中期-长期）互补，捕捉不同周期动量差。
    out["f_mom_20_5"] = out["f_ret_5"] - out["f_ret_20"]

    # 2026-10-29 F 阶段（因子筛选+增量检验后新增）：5 日**日内**收益累计。
    # 实证（主板 2024-07~2026-09，533 日）：单因子 IC 0.0470（HAC t 6.60）；
    # 控制现役 102008 预测后仍有增量 IC 0.0211（t 4.04，最高的一档）。
    # 与 f_ret_5（收盘到收盘）互补：隔夜跳空与日内走势的信息不同。
    _intraday = np.log(close / df["open"].astype(float).replace(0, np.nan))
    out["f_intraday_5"] = _intraday.rolling(5, min_periods=3).sum()

    # P（2026-08-10 抄 qlib Alpha158）：K 线位置因子（日内结构——实体/影线/
    # 收盘位置，IC 增量候选）——公式逐字照搬 qlib contrib/data/loader.py kbar 段
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = close
    _hl = (h - l).replace(0, np.nan)
    out["f_kmid"] = (c - o) / o.replace(0, np.nan)
    out["f_klen"] = (h - l) / o.replace(0, np.nan)
    out["f_kmid2"] = (c - o) / _hl
    out["f_kup"] = (h - np.maximum(o, c)) / o.replace(0, np.nan)
    out["f_kup2"] = (h - np.maximum(o, c)) / _hl
    out["f_klow"] = (np.minimum(o, c) - l) / o.replace(0, np.nan)
    out["f_klow2"] = (np.minimum(o, c) - l) / _hl
    out["f_ksft"] = (2 * c - h - l) / o.replace(0, np.nan)
    out["f_ksft2"] = (2 * c - h - l) / _hl
    # P（2026-08-10 流动性异常）：量能 z-score（换手/成交额异常——相对自身
    # 60 日均值的偏离，Barra liquidity anomaly 思路——非简单量比）
    # 2026-10-26 修复（Codex 特征审计 四.1，**列契约不稳定**）：旧实现用
    #   if _amt.notna().mean() > 0.5:  ← **整段**覆盖率决定是否生成列
    # 违反"未来数据不能改变历史特征"：只算历史前缀时没有该列；追加未来
    # 有成交额的数据后，同一历史日期突然得到 Amihud 值（审计复现 0.08526）。
    # 修法：**固定列契约**——列始终生成，有效性由逐行滚动窗口决定。
    # 成交额整列缺失时输出全 NaN（由 dropna_cols 的覆盖率门槛统一裁决，
    # 而不是在这里隐式改变列集合）。
    _amt = (pd.to_numeric(df["amount"], errors="coerce")
            if "amount" in df.columns
            else pd.Series(np.nan, index=df.index, dtype=float))
    _amt60 = _amt.rolling(60, min_periods=20).mean()
    _std60 = _amt.rolling(60, min_periods=20).std()
    out["f_amt_z60"] = (_amt - _amt60) / _std60.replace(0, np.nan)
    if True:
        # P（2026-08-13 因子挖掘）：Amihud 非流动性——|日收益|/成交额，5 日对数平滑。
        # 实证（research/factor_ic.py + eval_ablation.py）：单因子 IC +0.038/正占比 61%，
        # 模型级消融 IC +15%（0.0597→0.0689），是唯一稳健贡献的新因子；A 股经典
        # 非流动性溢价。fundamental.market_cap 历史全 NULL 无法市值中性化，此为
        # 流动性维度代理。树模型可学反向，负 IC 同样有价值。
        _r1 = close.pct_change(1)
        _illiq = (_r1.abs() / _amt.replace(0, np.nan)) * 1e8
        out["f_amihud_5"] = np.log1p(_illiq.rolling(5, min_periods=3).mean())

    # P（2026-08-10 因子挖掘——基于衰减分析知识设计变体，非抄公开因子）：
    # ①量比长窗口（volume_ratio_5 稳定有效 0.063——变体 10/20）
    vol = pd.to_numeric(df.get("volume"), errors="coerce")
    # 2026-10-27（Codex 联合验收 P1-2）：归一为 Series —— 缺源时全 NaN，
    # 让下面的块**无条件执行**（固定列契约），而不是整块不生成列。
    if vol is None:
        vol = pd.Series(np.nan, index=df.index, dtype="float64")
    # 2026-10-27（Codex P1-2）：**固定列契约** —— 原先用**整段**覆盖率
    # 决定列是否存在，违反"未来数据不能改变历史特征"（审计实测：历史前缀
    # 只有 40% 覆盖时 8 列不生成；追加未来数据后同一历史日突然出现）。
    # 现在列始终生成，缺源时值为 NaN，由逐行滚动窗口与下游覆盖率门槛裁决。
    if True:
        _v5 = vol.rolling(5, min_periods=3).mean()
        _v10 = vol.rolling(10, min_periods=5).mean()
        _v20 = vol.rolling(20, min_periods=10).mean()
        out["f_volume_ratio_10"] = vol / _v10.replace(0, np.nan)
        out["f_volume_ratio_20"] = vol / _v20.replace(0, np.nan)
        # ②量价背离：5 日收益与同期量变化的符号协同（放量上涨=强，缩量上涨=弱）
        _vr5 = vol / _v5.replace(0, np.nan)
        out["f_volprice_sync"] = out["f_ret_5"] * _vr5
    # ③波动率变化（vol20/vol60——收敛/扩张；低波有效方向上的状态变化）
    # P（审查修复）：f_volatility_20/60 在后部才定义——此处就地算，防漏列
    _v20 = close.pct_change().rolling(20).std()
    _v60 = close.pct_change().rolling(60).std()
    out["f_vol_change"] = _v20 / _v60.replace(0, np.nan)
    # ④下行波动（半方差——只算负收益的波动；风险不对称性）
    _lr = np.log(close / close.shift(1))
    # 2026-10-26 修复（Codex 特征审计 #7）：旧实现 = 截断负收益序列的**标准差**
    # × √2。该序列对上涨日取 0，标准差同时受 0 的数量影响；更糟的是
    # "恒定每日下跌 1%"时序列是常数 → 标准差 ≈ 0（风险最大的情形反而最小）。
    # 修法：下行偏差 sqrt(mean(min(r-MAR,0)^2))，MAR=0。
    _neg_sq = _lr.clip(upper=0) ** 2
    out["f_downside_vol"] = np.sqrt(
        _neg_sq.rolling(20, min_periods=10).mean())
    # ⑤RSV（60 日区间位置——价格在区间的分位；非均线距离——避开拥挤）
    _hi60 = close.rolling(60, min_periods=30).max()
    _lo60 = close.rolling(60, min_periods=30).min()
    out["f_rsv_60"] = (close - _lo60) / (_hi60 - _lo60).replace(0, np.nan)
    # ⑥年内位置（距 250 日高/低的距离）
    _hi250 = close.rolling(250, min_periods=120).max()
    _lo250 = close.rolling(250, min_periods=120).min()
    out["f_dist_high_250"] = close / _hi250.replace(0, np.nan) - 1
    out["f_dist_low_250"] = close / _lo250.replace(0, np.nan) - 1
    # ⑦缺口（跳空强度——前收→今开；隔夜信息含量）
    _pc = close.shift(1)
    out["f_gap"] = (o - _pc) / _pc.replace(0, np.nan)
    # ⑧涨停标记 + 连板（事件信息；limit_up 参考价在 incremental 归一化补齐）
    if "limit_up" in df.columns:
        _lu = pd.to_numeric(df.get("limit_up"), errors="coerce")
        _flag = (c >= _lu * 0.995).astype(float)
        out["f_limit_up_flag"] = _flag
        _streak = _flag.copy()
        _run = 0
        for i in range(len(_streak)):
            if _streak.iloc[i] == 1:
                _run += 1
                _streak.iloc[i] = _run
            else:
                _run = 0
        out["f_limit_streak"] = _streak

    # P（2026-08-10 因子挖掘第二批——量价/波动形态/位置/事件，学习变体）
    # 量价族
    # 2026-10-27（Codex P1-2）：**固定列契约** —— 原先用**整段**覆盖率
    # 决定列是否存在，违反"未来数据不能改变历史特征"（审计实测：历史前缀
    # 只有 40% 覆盖时 8 列不生成；追加未来数据后同一历史日突然出现）。
    # 现在列始终生成，缺源时值为 NaN，由逐行滚动窗口与下游覆盖率门槛裁决。
    if True:
        out["f_vol_roc_5"] = vol.pct_change(5)                    # 量能 5 日动量
        _obv = (np.sign(out["f_ret_1"]) * vol).cumsum()
        out["f_obv_slope"] = _obv.diff(5) / vol.replace(0, np.nan)  # OBV 斜率（量价累计）
        out["f_vol_z60"] = (vol - vol.rolling(60, min_periods=20).mean()) \
            / vol.rolling(60, min_periods=20).std().replace(0, np.nan)
        # 2026-10-26 修复（Codex 特征审计 #5）：旧实现用 n=10 展开式，但
        # _sx/_sy/_sxx/_syy/_sxy **各自独立跳过 NaN** —— 当量或价缺一根时，
        # 各项的有效样本数不同，相关系数被算歪。审计隔离复现：成对有效数据的
        # 真实相关应为 1，旧代码算出约 0.1907。
        # 修法：直接用 pandas 的成对滚动相关（内部按 pair 掩码处理）。
        out["f_volprice_corr_10"] = close.rolling(
            10, min_periods=6).corr(vol)
            
        
    # 波动形态族
    _r = close.pct_change()
    out["f_skew_20"] = _r.rolling(20, min_periods=10).skew()      # 收益偏度
    out["f_kurt_20"] = _r.rolling(20, min_periods=10).kurt()      # 收益峰度
    # P（审查修复 2/2）：f_volatility_20/60 后部才定义——就地算，防漏列
    _v20 = close.pct_change().rolling(20).std()
    _v60 = close.pct_change().rolling(60).std()
    out["f_vol_skew"] = _v20 / _v60.replace(0, np.nan) - 1    # 波动率状态偏移
    # 动量变体
    out["f_mom_accel"] = out["f_ret_20"] - out["f_ret_10"]        # 动量加速
    # 2026-10-26（Codex 特征审计"修正语义"）：`f_mom_accel = R20 - R10` 的
    # 真实含义**不是加速度**。设近 10 日收益 A、此前 10 日收益 B，则
    #   R20 = A + B + AB  →  R20 - R10 = B(1+A)
    # 它主要编码**此前十日**的收益（审计："应按分段收益或反转信号解释"）。
    # 正确的加速度 = 近期分段收益 − 前期分段收益（对数空间可加）：
    #   log(C_t/C_{t-10}) - log(C_{t-10}/C_{t-20})
    # 保留旧列（已训练模型依赖它的旧语义），新列供下一版重训对照。
    _logc = np.log(close.where(close > 0))
    out["f_log_accel_10_10"] = (_logc - _logc.shift(10)) - \
        (_logc.shift(10) - _logc.shift(20))
    _r10 = close.pct_change(10)
    out["f_mom_stability"] = 1.0 / _r10.rolling(30, min_periods=15) \
        .std().replace(0, np.nan)                                  # 动量稳定性
    # 多日聚合形态（差异化——非单日）
    _o5 = o.shift(4)
    out["f_kbar5_body"] = (c - _o5) / _o5.replace(0, np.nan)      # 5 日聚合实体
    out["f_kbar5_upper"] = (h.rolling(5).max() - np.maximum(c, _o5)) \
        / _o5.replace(0, np.nan)                                   # 5 日聚合上影
    out["f_kbar5_lower"] = (np.minimum(c, _o5) - l.rolling(5).min()) \
        / _o5.replace(0, np.nan)                                   # 5 日聚合下影
    _body = (c - o).abs()
    _range_ = (h - l).replace(0, np.nan)
    # 2026-10-26 修复（Codex 特征审计 #6）：旧实现用 `c - l`，而**真实下影是
    # min(O,C) - L**。后果：相同实体/下影/振幅，阳线标 1、阴线标 0 ——
    # 该特征实际编码的是"收盘位置+阴阳"，不是下影长度。
    # 另：零实体时 _body=0，任何一点下影都会被判"长"——用振幅的一半作尺度。
    _lower_shadow = np.minimum(o, c) - l
    _long_scale = _body.where(_body > 0, _range_ / 2.0)
    out["f_long_lower_shadow"] = (
        (_lower_shadow > 2 * _long_scale) & _long_scale.notna()).astype(float)
    # 位置/带宽
    out["f_rsv_20"] = (c - _lo60.rolling(20, min_periods=10).max().fillna(_lo60)) \
        / ((_hi60 - _lo60).rolling(20, min_periods=10).max().fillna(_hi60 - _lo60)) \
        .replace(0, np.nan).where((_hi60 - _lo60).rolling(20, min_periods=10).max() > 0)
    _mid20 = c.rolling(20).mean()
    _std20 = c.rolling(20).std()
    out["f_boll_width"] = (2 * _std20) / _mid20.replace(0, np.nan)  # 布林带宽
    # P（审查修复 2/2）：f_atr_14_norm 后部才定义（tr 同理）——就地算，防漏列
    _tr = pd.concat([h - l, (h - close.shift()).abs(),
                     (l - close.shift()).abs()], axis=1).max(axis=1)
    out["f_atr_slope"] = (_tr.rolling(14).mean() / close).diff(5)  # ATR 变化
    # 事件族
    # 2026-10-27（Codex P1-2）：**固定列契约** —— 原先用**整段**覆盖率
    # 决定列是否存在，违反"未来数据不能改变历史特征"（审计实测：历史前缀
    # 只有 40% 覆盖时 8 列不生成；追加未来数据后同一历史日突然出现）。
    # 现在列始终生成，缺源时值为 NaN，由逐行滚动窗口与下游覆盖率门槛裁决。
    if True:
        _a20 = _amt.rolling(20, min_periods=10).mean()
        out["f_amt_z20"] = (_amt - _a20) / _amt.rolling(20, min_periods=10) \
            .std().replace(0, np.nan)
    out["f_gap_up_ratio"] = (out["f_gap"] > 0).rolling(5, min_periods=3) \
        .mean()                                                    # 5 日跳空上涨占比
    if "f_limit_up_flag" in out:
        out["f_limit_next"] = out["f_limit_up_flag"].shift(1) \
            * out["f_ret_1"]                                       # 涨停次日表现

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
    if ("limit_up" in df.columns and "limit_down" in df.columns
            and df["limit_up"].notna().any()):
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
    # P（2026-08-10）：新因子除零/极小分母 → inf/超大值（float32 溢出——
    # scaler 断言失败实证）——统一 sanitize：inf→NaN、clip ±1e6
    for _c in out.columns:
        if _c.startswith("f_"):
            out[_c] = out[_c].replace([np.inf, -np.inf], np.nan)
            out[_c] = out[_c].clip(-1e6, 1e6)
    return out


def features(bars: pd.DataFrame) -> dict:
    """单个决策点的技术特征（批量实现的最后一行）。"""
    fb = features_bulk(bars)
    if fb.empty:
        return {}
    last = fb.iloc[-1].drop(labels=["trade_date"])
    return {k: (None if pd.isna(v) else float(v)) for k, v in last.items()}
