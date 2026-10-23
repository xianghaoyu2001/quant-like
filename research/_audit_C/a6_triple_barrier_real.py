# -*- coding: utf-8 -*-
"""审计 C-6（任务 B 验证）：triple-barrier 在真实日线上的语义与分布核对。

只读生产库（?mode=ro）。验证两件事：
  V-A  宽屏障（±99%）下 triple_barrier 的 ret 与 forward_returns **逐位相等**
       ——这是"持有窗口 = h+1 根 bar"口径的规模级回归。
  V-B  生产实际屏障（up=10% / dn=8%，对齐 risk_rules）下四种结局的占比，
       以及在"含停牌 bar 的样本"上两条口径的差异幅度。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd

from aiq.ml.labels import forward_returns, triple_barrier_labels

DB = "E:/aiq-portable/data/aiq.db"
COST = 0.003


def load(con, n_sym: int = 600, start: str = "2024-01-01"):
    syms = pd.read_sql_query(
        "SELECT symbol FROM daily_bar WHERE trade_date>=? GROUP BY symbol "
        f"HAVING COUNT(*)>=300 ORDER BY symbol", con, params=(start,))["symbol"].tolist()
    step = max(1, len(syms) // n_sym)
    syms = syms[::step][:n_sym]
    ph = ",".join("?" * len(syms))
    df = pd.read_sql_query(
        f"SELECT symbol, trade_date, open, high, low, close, volume FROM daily_bar "
        f"WHERE symbol IN ({ph}) AND trade_date>=? ORDER BY symbol, trade_date",
        con, params=(*syms, start))
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    bars = {s: g.reset_index(drop=True) for s, g in df.groupby("symbol", sort=False)}
    feats = df[["symbol", "trade_date"]].rename(columns={"trade_date": "date"})
    return bars, feats.reset_index(drop=True)


def main():
    import sqlite3
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    bars, feats = load(con)
    con.close()
    print(f"样本：{len(bars)} 只 / {len(feats)} 个 (symbol,date) 特征行\n")

    for h in (5, 20):
        print("=" * 74)
        print(f"h={h}（持有窗口 {h + 1} 根 bar）")
        print("=" * 74)
        # --- V-A：宽屏障必须与 forward_returns 逐位相等 ---
        # 屏障必须**真的无法触及**：20cm 板 5 日最大 (1.2)^5-1 = 148%，±99% 不够
        # （实测 35/20 万行被合法触轨）。用 up=50（+5000%）、dn=0.999
        # （dn_px = 0.001×入场价，永不可达）。
        ret_w, lab_w, tag_w = triple_barrier_labels(bars, feats, h, 50.0, 0.999, COST)
        fwd = forward_returns(bars, h, COST)
        f_ret = np.full(len(feats), np.nan)
        end_ok = np.zeros(len(feats), dtype=bool)   # 窗口末根 bar 可交易？（顺延只影响这些行）
        n_hold = h + 1
        for sym, idxs in feats.groupby("symbol").groups.items():
            ii = np.asarray(list(idxs))
            b = bars[sym].sort_values("trade_date").reset_index(drop=True)
            bdates = pd.to_datetime(b["trade_date"]).values
            pos = np.searchsorted(bdates, pd.to_datetime(feats.loc[ii, "date"]).values,
                                  side="right") - 1
            ok = pos >= 0
            g = fwd.get(sym)
            if g is not None:
                sret = g[1]
                f_ret[ii[ok]] = sret[pos[ok]]
            p_max = len(b) - n_hold - 1
            okp = ok & (pos <= p_max)
            if okp.any():
                use = pd.to_numeric(b["volume"], errors="coerce").to_numpy() > 0
                w = np.lib.stride_tricks.sliding_window_view(use, n_hold)[pos[okp] + 1]
                end_ok[ii[okp]] = w[:, -1]

        m = np.isfinite(ret_w) & np.isfinite(f_ret)
        m_ok = m & end_ok
        d_ok = np.abs(ret_w[m_ok] - f_ret[m_ok])
        d_susp = np.abs(ret_w[m & ~end_ok] - f_ret[m & ~end_ok])
        print(f"V-A 宽屏障 vs forward_returns（真宽屏障 up=+5000% / dn=-99.9%）：")
        print(f"     可比 {int(m.sum())} 行（宽屏障有效 {int(np.isfinite(ret_w).sum())} / "
              f"fwd 有效 {int(np.isfinite(f_ret).sum())}）")
        print(f"     ① 窗口末根可交易 {int(m_ok.sum())} 行：max|diff|={d_ok.max():.3e} "
              f"mean={d_ok.mean():.3e} → {'逐位相等 ✓' if d_ok.max() < 1e-12 else '不一致 ✗'}")
        print(f"     ② 窗口末根停牌 {int((m & ~end_ok).sum())} 行（设计性差异：平仓价"
              f"顺延到最后可交易日）：max|diff|={d_susp.max() if d_susp.size else 0:.3e}")
        print(f"     丢弃样本对齐：仅宽屏障有效 {int((np.isfinite(ret_w) & ~np.isfinite(f_ret)).sum())}，"
              f"仅 fwd 有效 {int((~np.isfinite(ret_w) & np.isfinite(f_ret)).sum())}")
        # 反例：±99% 的假"宽屏障"在 20cm 板上会被合法触轨（证明 V-A 必须用真宽屏障）
        if h == 5:
            _r99, _l99, _t99 = triple_barrier_labels(bars, feats, h, 0.99, 0.99, COST)
            print(f"     （对照：±99% 在 20cm 板 5 日上限 +148% 之内 → "
                  f"{int((_t99 == 'up').sum())} 行被**合法**触上轨，不能用作等价性检验）")

        # --- V-B：生产屏障下的结局分布 ---
        ret, lab, tag = triple_barrier_labels(bars, feats, h, 0.10, 0.08, COST)
        ok = np.isfinite(ret)
        vc = pd.Series(tag[ok]).value_counts()
        n = int(ok.sum())
        print(f"V-B up=10%/dn=8%：有效 {n} 行（{n / len(feats) * 100:.1f}%）")
        for k in ("up", "dn", "both", "time", "none"):
            c = int(vc.get(k, 0))
            print(f"     {k:<5} {c:>8}  {c / max(n, 1) * 100:>6.2f}%")
        print(f"     label 分布：+1 {int((lab[ok] == 1).sum())} / "
              f"0 {int((lab[ok] == 0).sum())} / -1 {int((lab[ok] == -1).sum())}")
        print(f"     ret 均值 {ret[ok].mean() * 100:+.2f}%  "
              f"中位 {np.median(ret[ok]) * 100:+.2f}%  "
              f"（对照 forward_returns 均值 {np.nanmean(f_ret[m]) * 100:+.2f}%）")
        # 停牌"顺延"语义的影响面：窗口内/末根含不可交易 bar 的样本，两条口径会不同
        vol_all = pd.concat([b["volume"] for b in bars.values()])
        print(f"     停牌 bar（volume<=0）占比：{(vol_all <= 0).mean() * 100:.4f}%")
        n_hold = h + 1
        n_end_bad = n_win_bad = 0
        for sym, g in feats.groupby("symbol"):
            b = bars[sym].sort_values("trade_date").reset_index(drop=True)
            n = len(b)
            p_max = n - n_hold - 1
            if p_max < 0:
                continue
            bdates = pd.to_datetime(b["trade_date"]).values
            pos = np.searchsorted(
                bdates, pd.to_datetime(g["date"]).values, side="right") - 1
            okp = (pos >= 0) & (pos <= p_max)
            if not okp.any():
                continue
            p = pos[okp]
            use = (pd.to_numeric(b["volume"], errors="coerce").to_numpy() > 0)
            w = np.lib.stride_tricks.sliding_window_view(use, n_hold)[p + 1]
            n_end_bad += int((~w[:, -1]).sum())
            n_win_bad += int((~w.all(axis=1)).sum())
        tot = max(int(m.sum()), 1)
        print(f"     顺延语义影响面：窗口末根不可交易 {n_end_bad} 行"
              f"（{n_end_bad / tot * 100:.3f}%，平仓价会前移 → 与 fwd 不同）；"
              f"窗口内任一根不可交易 {n_win_bad} 行（{n_win_bad / tot * 100:.3f}%）")
        print()


if __name__ == "__main__":
    main()
