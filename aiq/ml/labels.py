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


def forward_returns(bars_by_symbol: dict[str, pd.DataFrame], h: int,
                    cost_rate: float = 0.0) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """前向收益口径单点（P 重写）：{symbol: (bar_dates, ret_fwd, vol20)}。

    ret_fwd = close_{t+1+h} / open_{t+1} - 1 - cost_rate（T 收盘信号 → T+1 开盘入场
    → T+1+h 收盘出场）。旧实现 auto.compute_ic 独立复制了该口径（漂移风险）；
    现统一由本函数提供，labels.make_labels 与 compute_ic 共用。
    """
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sym, b in bars_by_symbol.items():
        if b is None or b.empty:
            continue
        bb = b.sort_values("trade_date")
        dates = pd.to_datetime(bb["trade_date"]).values
        closes = bb["close"].astype(float).to_numpy()
        opens = bb["open"].astype(float).to_numpy()
        n = len(dates)
        ret = np.full(n, np.nan, dtype=float)
        if n > h + 1:
            # ret[p] = closes[p+1+h] / opens[p+1] - 1（决策日 p，T+1 开盘入场）
            entry = opens[1: n - h]        # 决策日 0..n-h-2 的入场价
            exit_ = closes[1 + h:]         # 对应出场价
            prev = closes[:n - h - 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                gap = entry / prev - 1.0
                r = exit_ / entry - 1.0 - cost_rate
            ok = (entry != 0) & (np.abs(gap) <= 0.21)
            # P（2026-08-09 标签防护）：|前向收益|>100% 置 NaN——污染行
            # （指数覆盖/错误价格，|ret|>21% 的清洗漏网）会产生 ±30000% 假
            # 标签，LambdaRank 组内排名被极端值扭曲（训练退化）。清洗层 + 此处
            # 双保险：20cm 板 5 日最大真实收益 ~±85%（(1.2)^5-1），100% 安全。
            ok = ok & (np.abs(r) <= 1.0)
            # P（2026-08-09 持有期除权防护）：持有窗口 (p+1, p+1+h] 内存在
            # |单日收益|>21% 跳变（高送转除权/污染）→ 标签 NaN——gap 过滤只护
            # 入场日；label_h=20 时 ~5-8% 标签跨除权（假跌 -50%，LambdaRank
            # 组内排名被扭曲）。除权后的"持续低价比对除权前"使整段窗口失真。
            with np.errstate(divide="ignore", invalid="ignore"):
                dr = np.abs(closes[1:] / closes[:-1] - 1.0)
            win = np.convolve(np.where(dr > 0.21, 1.0, 0.0),
                              np.ones(h, dtype=float), mode="full")[:n]
            # win[k] = mask[k-h+1 .. k] 的和（以 k 结尾的 h 窗口）——标签 p 的
            # 持有窗口 dr[p+1 .. p+h] = win[p+h]（p 范围 0..n-h-2 → p+h 范围 h..n-2）
            hold_jump = win[h:n - 1] > 0
            ok = ok & ~hold_jump
            ret[:n - h - 1] = np.where(ok, r, np.nan)
        lr = np.diff(np.log(np.where(closes > 0, closes, np.nan)))
        roll = pd.Series(lr).rolling(20).std().to_numpy()
        vol20 = np.full(n, np.nan, dtype=float)
        vol20[20:] = roll[19:]
        out[sym] = (dates, ret, vol20)
    return out


def make_labels(features: pd.DataFrame, bars_by_symbol: dict[str, pd.DataFrame],
                h: int, threshold: float, cost_rate: float = 0.0) -> pd.DataFrame:
    """为特征表附加 ret_fwd 与 y_buy 标签列。

    cost_rate: 双边交易成本（佣金+印花税+滑点）从收益中扣除；0 表示不扣。
    P（重写）：前向收益口径由 forward_returns 单点提供，不再在组内循环重复实现。
    """
    # P（2026-08-12 OOM 修复）：原地加列——整表 copy（546 万×180 ≈ 3.9GB）使
    # 训练峰值翻倍（copy + 标签列赋值的 pandas 块合并 _merge_blocks 再分配
    # 1.3GB，16GB 机器环境竞争时 OOM，实测 040051/调参重训各一次）。本函数
    # 只新增标签列不改既有列；调用方（train.py）随后 del features——原地安全。
    out = features
    ret = np.full(len(out), np.nan, dtype=float)
    vol20 = np.full(len(out), np.nan, dtype=float)

    sym_bars = forward_returns(bars_by_symbol, h, cost_rate)

    date_vals = pd.to_datetime(out["date"]).values
    symbols = out["symbol"].values
    group_idx = {}
    for i, s in enumerate(symbols):
        group_idx.setdefault(s, []).append(i)

    for sym, idxs in group_idx.items():
        bars = sym_bars.get(sym)
        if bars is None:
            continue
        bar_dates, sym_ret, sym_vol = bars
        idxs = np.asarray(idxs, dtype=int)
        d = date_vals[idxs]
        pos = np.searchsorted(bar_dates, d, side="right") - 1   # 最近 <= d 的 bar
        valid = pos >= 0
        if not valid.any():
            continue
        ret[idxs] = np.where(valid, np.where(pos < len(sym_ret), sym_ret[np.clip(pos, 0, len(sym_ret) - 1)], np.nan), np.nan)
        vol20[idxs] = np.where(valid, np.where(pos < len(sym_vol), sym_vol[np.clip(pos, 0, len(sym_vol) - 1)], np.nan), np.nan)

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
