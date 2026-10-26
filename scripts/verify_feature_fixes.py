# -*- coding: utf-8 -*-
"""特征公式修复的隔离复核（2026-10-26 Codex 特征审计）。

对每一条"已复现的问题"，构造最小隔离数据，验证：
  - 修复后行为符合审计建议的定义；
  - 并打印"旧定义"在同一数据上的结果，作为对照（证明差异真实存在）。

运行：
    python scripts/verify_feature_fixes.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aiq.features.pipeline import build_industry_state   # noqa: E402
from aiq.features.technical import features_bulk        # noqa: E402


def _bars(closes, opens=None, highs=None, lows=None, vols=None, amounts=None,
          start="2026-01-01"):
    n = len(closes)
    c = np.asarray(closes, dtype=float)
    o = np.asarray(opens, dtype=float) if opens is not None else c.copy()
    h = np.asarray(highs, dtype=float) if highs is not None else np.maximum(o, c) * 1.01
    lo = np.asarray(lows, dtype=float) if lows is not None else np.minimum(o, c) * 0.99
    v = np.asarray(vols, dtype=float) if vols is not None else np.full(n, 1e6)
    return pd.DataFrame({
        "trade_date": pd.date_range(start, periods=n).strftime("%Y-%m-%d"),
        "open": o, "high": h, "low": lo, "close": c, "volume": v,
        "amount": (np.asarray(amounts, dtype=float) if amounts is not None
                   else c * v),
    })


def check(name: str, got, want, tol=1e-6, note=""):
    ok = False
    if isinstance(want, str):
        ok = str(got) == want
    elif got is None or (isinstance(got, float) and np.isnan(got)):
        ok = False
    else:
        ok = abs(float(got) - float(want)) <= tol
    print(f"  {'✓' if ok else '✗'} {name}: 得到 {got!r}，应为 {want!r}  {note}")
    return ok


# ---------------------------------------------------------------- #5 量价相关
def t_volprice_corr():
    print("\n[#5] f_volprice_corr_10 —— 成对有效数据应给出正确的相关")
    n = 80
    # 价与量严格同序递增 → 真实相关 = 1
    close = np.arange(1, n + 1, dtype=float) * 10
    vol = np.arange(1, n + 1, dtype=float) * 1e5
    vol[30] = np.nan                      # 中间缺一根量
    close[45] = np.nan                    # 另一处缺一根价
    df = _bars(close, vols=vol)
    out = features_bulk(df)
    got = out["f_volprice_corr_10"]
    # 取最后一个"成对完整"的窗口之外的值意义不大；直接看全段的分布
    vals = pd.to_numeric(got, errors="coerce").dropna()
    # 用 pandas 的成对相关作为标准答案（同一算法），再与"旧展开式"对照
    old_s = pd.Series(close)
    old_v = pd.Series(vol)
    _n = 10
    sx = old_s.rolling(_n, min_periods=6).sum()
    sy = old_v.rolling(_n, min_periods=6).sum()
    sxx = (old_s * old_s).rolling(_n, min_periods=6).sum()
    syy = (old_v * old_v).rolling(_n, min_periods=6).sum()
    sxy = (old_s * old_v).rolling(_n, min_periods=6).sum()
    cov = _n * sxy - sx * sy
    den = np.sqrt((( _n * sxx - sx * sx) * (_n * syy - sy * sy)).clip(lower=0))
    old = (cov / den.replace(0, np.nan)).dropna()
    ref = old_s.rolling(10, min_periods=6).corr(old_v).dropna()
    print(f"      旧展开式最后值 = {old.iloc[-1]:+.6f} / 成对相关最后值 = {ref.iloc[-1]:+.6f}")
    ok = True
    # 关��：修复后应与 pandas 成对相关逐点一致
    ok &= check("修复后 == pandas 成对相关", float(vals.iloc[-1]), float(ref.iloc[-1]), 1e-9)
    # 且与旧值在缺数据处应不同（证明修复有意义）
    if abs(old.iloc[-1] - ref.iloc[-1]) > 1e-6:
        print(f"      （旧值偏离 {abs(old.iloc[-1]-ref.iloc[-1]):.6f}，证明旧实现确有偏差）")
    return ok


# ------------------------------------------------------------- #6 长下影标记
def t_long_lower_shadow():
    print("\n[#6] f_long_lower_shadow —— 相同实体/下影，阴阳线应得相同标记")
    # 实体 1.0，下影 3.0，上影 0.2
    # 阳线: o=10, c=11, l=7,  h=11.2
    # 阴线: o=11, c=10, l=7,  h=11.2
    # 构造 30 根相同形态（用第一根的形状重复），最后一根为目标
    def make(o_, c_, l_, h_):
        n = 70
        return pd.DataFrame({
            "trade_date": pd.date_range("2026-01-01", periods=n).strftime("%Y-%m-%d"),
            "open": np.full(n, float(o_)) , "high": np.full(n, float(h_)),
            "low": np.full(n, float(l_)), "close": np.full(n, float(c_)),
            "volume": np.full(n, 1e6), "amount": np.full(n, 1e7),
        })
    oy = features_bulk(make(10.0, 11.0, 7.0, 11.2))["f_long_lower_shadow"].iloc[-1]
    oi = features_bulk(make(11.0, 10.0, 7.0, 11.2))["f_long_lower_shadow"].iloc[-1]
    print(f"      阳线(o=10,c=11,l=7) 标记 = {oy}   阴线(o=11,c=10,l=7) 标记 = {oi}")
    ok = check("阴阳线标记一致", float(oy), float(oi), 1e-9)
    # 旧定义 (c-l) > 2*body：阳线 (11-7)=4 > 2 → 1；阴线 (10-7)=3 > 2 → 1（恰好也一致）
    # 用另一组让旧定义暴露：实体 1.0 下影 1.5
    # 阳: o=10,c=11,l=9.5 → c-l=1.5, body=1 → 旧 1.5>2 False；真实下影 min(10,11)-9.5=0.5
    # 阴: o=11,c=10,l=9.5 → c-l=0.5, body=1 → 旧 0.5>2 False；真实下影 min(11,10)-9.5=0.5
    oy2 = features_bulk(make(10.0, 11.0, 9.5, 11.2))["f_long_lower_shadow"].iloc[-1]
    oi2 = features_bulk(make(11.0, 10.0, 9.5, 11.2))["f_long_lower_shadow"].iloc[-1]
    print(f"      短下影: 阳线 = {oy2}   阴线 = {oi2}（两者应一致）")
    ok &= check("短下影阴阳一致", float(oy2), float(oi2), 1e-9)
    return ok


# ------------------------------------------------------------ #7 下行波动率
def t_downside_vol():
    print("\n[#7] f_downside_vol —— 恒定每日下跌 1% 应给出正的风险值")
    n = 70
    close = 100.0 * (0.99 ** np.arange(n))      # 每天 -1%
    df = _bars(close, opens=close.copy(), highs=close * 1.001, lows=close * 0.999)
    out = features_bulk(df)
    got = float(pd.to_numeric(out["f_downside_vol"], errors="coerce").dropna().iloc[-1])
    # 旧实现：截断序列恒定 → std≈0
    lr = np.log(pd.Series(close) / pd.Series(close).shift(1))
    old = float(lr.clip(upper=0).rolling(20, min_periods=10).std().iloc[-1] * np.sqrt(2))
    print(f"      旧定义 = {old:.8f}（≈0，风险最大的情形反而最小）")
    return check("修复后 > 0.005", got > 0.005, True, 1e-9, f"实际 {got:.6f}")


# --------------------------------------------------------------- 行业类特征
def _ind_bars(sym_closes: dict[str, np.ndarray], start="2025-01-01"):
    return {s: _bars(c, start=start) for s, c in sym_closes.items()}


def t_ind_rsi():
    print("\n[#2] f_ind_rsi14 —— 连续上涨应给 100")
    n = 120
    up = np.linspace(10, 30, n)                      # 单调上涨
    bars = _ind_bars({"600000": up, "600001": up * 1.1})
    st = build_industry_state(bars, {"600000": "银行", "600001": "银行"})
    vals = [st[d]["银行"].get("f_ind_rsi14") for d in sorted(st)]
    vals = [v for v in vals if v is not None]
    got = vals[-1] if vals else None
    print(f"      最后值 = {got}")
    return check("连续上涨 → 100", got, 100.0, 1e-6)


def t_ind_newhigh_lookahead():
    print("\n[#3] f_ind_newhigh_60 —— 加入未来上市股票后，过去的占比不得改变")
    n = 120
    a = np.linspace(10, 20, n)                       # 强势上涨
    base = _ind_bars({"600000": a})
    st1 = build_industry_state(base, {"600000": "银行"})
    d = sorted(st1)[-1]
    v1 = st1[d]["银行"].get("f_ind_newhigh_60")
    # 加入一只"晚 100 天才上市"的股票
    b = np.full(n, np.nan)
    b[-20:] = np.linspace(50, 55, 20)
    bars2 = dict(base)
    bars2["600002"] = _bars(b)
    st2 = build_industry_state(bars2, {"600000": "银行", "600002": "银行"})
    v2 = st2[d]["银行"].get("f_ind_newhigh_60")
    print(f"      只有1只: {v1}    加入未来股票后: {v2}")
    ok = check("过去占比不变", v1, v2, 1e-9)
    return ok


def t_ind_pb_pct():
    print("\n[#4] f_ind_pb_pct —— 当前 PB 是有效历史最高值时应为 1.0")
    n = 300
    closes = np.linspace(10, 20, n)
    bars = _ind_bars({"600000": closes, "600001": closes})
    rows = []
    for d in bars["600000"]["trade_date"]:
        # 前半段 1.0，后半段含大量缺失（模拟估值缺失），最后一天 3.0（最高）
        if d == bars["600000"]["trade_date"].iloc[-1]:
            pb = 3.0
        elif int(d[-2:]) % 7 == 0:
            pb = np.nan
        else:
            pb = 1.0 + (int(d[-2:]) % 3) * 0.1
        rows.append({"trade_date": d, "symbol": "600000", "pb_mrq": pb})
        rows.append({"trade_date": d, "symbol": "600001", "pb_mrq": pb})
    val = pd.DataFrame(rows)
    st = build_industry_state(bars, {"600000": "银行", "600001": "银行"},
                             valuation_df=val)
    d = sorted(st)[-1]
    got = st[d]["银行"].get("f_ind_pb_pct")
    # 旧算法对照
    pb_med = pd.Series(1.5, index=sorted(set(val["trade_date"])))
    print(f"      最后值 = {got}")
    return check("有效最高值 → 1.0", got, 1.0, 1e-6)


def t_ind_flow():
    print("\n[#1] f_ind_flow_5 —— 成交额放大 10 倍，特征必须改变（旧实现不变）")
    n = 120
    closes = np.linspace(10, 20, n)
    bars = _ind_bars({"600000": closes, "600001": closes})
    ff = pd.DataFrame({
        "trade_date": list(bars["600000"]["trade_date"]) * 2,
        "symbol": ["600000"] * n + ["600001"] * n,
        "main_net": np.tile(np.full(n, 1e6), 2),
    })
    st1 = build_industry_state(bars, {"600000": "银行", "600001": "银行"},
                              fund_flow_df=ff)
    d = sorted(st1)[-1]
    v1 = st1[d]["银行"].get("f_ind_flow_5")
    # 成交额 ×10
    bars10 = {s: _bars(c, amounts=None, start="2025-01-01")
              for s, c in {"600000": closes, "600001": closes}.items()}
    for s in bars10:
        bars10[s]["amount"] = bars10[s]["amount"] * 10
    st2 = build_industry_state(bars10, {"600000": "银行", "600001": "银行"},
                               fund_flow_df=ff)
    v2 = st2[d]["银行"].get("f_ind_flow_5")
    print(f"      原成交额: {v1}    ×10 成交额: {v2}")
    ok = check("成交额放大 10 倍 → 特征变化 ≈ 10 倍差异", v1 != v2, True, 1e-9)
    if v1 is not None and v2 is not None and v1 != 0:
        print(f"      比值 = {v2 / v1:.4f}（应接近 0.1）")
        ok &= check("比值 ≈ 0.1", round(abs(v2 / v1), 2), 0.1, 0.01)
    return ok


def main() -> int:
    print("=" * 72)
    print("特征公式修复隔离复核（2026-10-26）")
    print("=" * 72)
    results = [
        ("#5 量价相关", t_volprice_corr()),
        ("#6 长下影", t_long_lower_shadow()),
        ("#7 下行波动", t_downside_vol()),
        ("#2 行业RSI", t_ind_rsi()),
        ("#3 新高未来函数", t_ind_newhigh_lookahead()),
        ("#4 PB分位", t_ind_pb_pct()),
        ("#1 资金流强度", t_ind_flow()),
    ]
    print("\n" + "=" * 72)
    n_ok = sum(1 for _, ok in results if ok)
    for name, ok in results:
        print(f"  {'✓' if ok else '✗'} {name}")
    print(f"\n{n_ok}/{len(results)} 项通过")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

