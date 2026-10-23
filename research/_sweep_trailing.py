# -*- coding: utf-8 -*-
"""扫描移动止盈参数（均线止损已关闭），按轨选出最优值。只读。

固定：成本止损（科创 12% / 主板 8%）、时间止损 20 日、MA 止损关闭。
扫描：trailing_stop_pct ∈ {off,10,15,20,25,30,40}%
判据：以**中位收益**与**胜率**为主（均值受少数大赢家主导），同时看 p10 尾部。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore

H = 20
cfg = load_config()
store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

recs = pd.DataFrame(store.query(
    "SELECT symbol, substr(ts,1,10) date, ref_price, profile FROM recommendation "
    "WHERE action='buy' AND ref_price IS NOT NULL ORDER BY ts"))
print(f"历史买入推荐 {len(recs)} 条；按轨：{recs['profile'].value_counts().to_dict()}")

_cache: dict[str, pd.DataFrame] = {}


def bars_of(sym: str) -> pd.DataFrame:
    if sym not in _cache:
        b = pd.DataFrame(store.query(
            "SELECT trade_date, open, high, low, close FROM daily_bar "
            "WHERE symbol=? AND data_version='v1' ORDER BY trade_date", (sym,)))
        for c in ("open", "high", "low", "close"):
            b[c] = pd.to_numeric(b[c], errors="coerce")
        _cache[sym] = b
    return _cache[sym]


def simulate(b, i0, entry, sl, trail, tsp=H):
    """返回 (收益率, 原因)。trail<=0 表示关闭移动止盈。"""
    peak = entry
    n = len(b)
    for k in range(0, min(tsp + 1, n - i0)):
        j = i0 + k
        c = b["close"].iloc[j]
        if not np.isfinite(c) or c <= 0:
            continue
        hi = b["high"].iloc[j]
        peak = max(peak, hi if np.isfinite(hi) else c)
        held = k + 1
        ret = c / entry - 1
        if held >= tsp:
            return ret, "time"
        if sl > 0 and ret <= -sl:
            return ret, "stop_loss"
        if trail > 0 and c > entry:
            pnl = c / entry - 1
            dyn = max(0.05, trail * (1.0 - min(max(pnl, 0.0), 0.4)))
            if c / peak - 1 <= -dyn:
                return ret, "trailing"
    j = min(i0 + H, n - 1)
    return b["close"].iloc[j] / entry - 1, "expire"


# 预计算每笔的入场索引（避免重复扫全表）
cases = []
for _, r in recs.iterrows():
    if r["profile"] not in ("star", "main"):
        continue
    b = bars_of(r["symbol"])
    if b.empty:
        continue
    idx = b.index[b["trade_date"].astype(str) >= str(r["date"])]
    if len(idx) == 0:
        continue
    i0 = int(idx[0]) + 1
    if i0 >= len(b) or len(b) - i0 < H + 1:
        continue
    e = b["open"].iloc[i0]
    if not np.isfinite(e) or e <= 0:
        continue
    cases.append((r["profile"], r["symbol"], i0, float(e)))
print(f"可完整评估 {len(cases)} 笔 "
      f"（star {sum(1 for c in cases if c[0]=='star')} / "
      f"main {sum(1 for c in cases if c[0]=='main')}）\n")

SL = {"star": 0.12, "main": 0.08}
TRAILS = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]

for pf in ("star", "main"):
    sub = [c for c in cases if c[0] == pf]
    print(f"===== {pf}（成本止损 {SL[pf]:.0%}，MA 止损关闭，时间止损 {H} 日）")
    print(f"{'移动止盈':>10}{'均值':>9}{'中位':>9}{'胜率':>7}{'p10':>9}"
          f"{'止损次数':>9}{'止盈次数':>9}")
    best = None
    for tr in TRAILS:
        rets, n_sl, n_tr = [], 0, 0
        for _, sym, i0, e in sub:
            ret, why = simulate(bars_of(sym), i0, e, SL[pf], tr)
            rets.append(ret)
            n_sl += why == "stop_loss"
            n_tr += why == "trailing"
        s = pd.Series(rets)
        label = "关闭" if tr <= 0 else f"{tr:.0%}"
        print(f"{label:>10}{s.mean():>8.2%}{s.median():>9.2%}{(s>0).mean():>7.0%}"
              f"{s.quantile(0.10):>9.2%}{n_sl:>9}{n_tr:>9}")
        # 打分：中位 + 胜率 + 尾部（均值权重低）
        score = s.median() * 2 + (s > 0).mean() * 0.05 + s.quantile(0.10) * 0.5
        if best is None or score > best[0]:
            best = (score, tr, s.median(), (s > 0).mean(), s.quantile(0.10))
    print(f"  → 推荐：{'关闭' if best[1] <= 0 else f'{best[1]:.0%}'}"
          f"（中位 {best[2]:.2%}，胜率 {best[3]:.0%}，p10 {best[4]:.2%}）\n")
