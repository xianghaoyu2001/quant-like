# -*- coding: utf-8 -*-
"""task-11（T1 波动率归一化）配对回测：σ 止损 vs 固定止损，+ 仓位∝1/σ。

样本：生产库 recommendation 表 action='buy' 且 profile IN ('star','main')（去重后
225 笔）。口径（与 lead 约定一致，全部 as-of）：
  - 决策日 d = recommendation.ts[:10]；σ 只用 **d 之前** 的日线（60 日收益 std）
  - 入场 = d 之后首个交易日的 **open**；持有期 h = ml.label_h = 20 个交易日
  - 出场 = 触发日 **close**；止损检查从入场次日开始（T+1 不可当日卖），
    另给"入场当日 close 起检查"的稳健性列
  - 收益扣除往返成本（佣金+印花+过户+双边滑点 = 0.302%）
  - 数据修复：daily_bar v1 混装多源（审计 A/P2-4），单日涨跌幅超过板块涨跌停
    上限的 bar 用"收益截断重建"修复（±limit），**不剔除样本**（否则会系统性
    剔除"大波动=最该止损"的样本）

只读生产库（mode=ro），不写库、不启停进程。
"""
from __future__ import annotations

import sqlite3
import sys
from math import sqrt

import numpy as np
import pandas as pd

DB = "file:E:/aiq-portable/data/aiq.db?mode=ro"
H = 20                 # 持有期（交易日）= ml.label_h
SIGMA_WIN = 60         # σ 估计窗口
COST = 0.001 * 2 + 0.00025 * 2 + 0.0005 + 0.00001 * 2   # 双边滑点+佣金、印花(卖)、过户
BASE_FRAC = {"star": 0.25, "main": 0.12}                # 分轨基础仓位（config profiles.*）
PROF_STOP = {"main": 0.08, "star": 0.12}                # 生产固定止损（分轨）


# --------------------------------------------------------------------------- 数据
def connect():
    con = sqlite3.connect(DB, uri=True)
    con.row_factory = sqlite3.Row
    return con


def board_limit(sym: str) -> float:
    """单日涨跌幅上限（主板 10%→12% 容差；创业板/科创板 20%→22%）。"""
    return 0.22 if str(sym).startswith(("688", "689", "300", "301", "302")) else 0.12


def load_buys(con, dedupe: bool = True) -> tuple[pd.DataFrame, int]:
    rows = con.execute(
        "SELECT cycle_id, ts, symbol, profile FROM recommendation "
        "WHERE action='buy' AND profile IN ('star','main') ORDER BY ts").fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    df["date"] = df["ts"].astype(str).str[:10]
    n_raw = len(df)
    if dedupe:
        df = df.sort_values("ts").drop_duplicates(["symbol", "date"], keep="first")
    return df.reset_index(drop=True), n_raw


def load_calendar(con, start="2026-03-01") -> list[str]:
    rows = con.execute(
        "SELECT trade_date FROM daily_bar WHERE trade_date >= ? "
        "GROUP BY trade_date ORDER BY trade_date", (start,)).fetchall()
    return [r[0] for r in rows]


def load_bars(con, symbols) -> dict[str, pd.DataFrame]:
    """v1 完整序列（v2 影子前复权版 2026-10-23 起重建，当前仅覆盖 ~30 只）。"""
    out: dict[str, pd.DataFrame] = {}
    q = ("SELECT trade_date, open, close, limit_up, source FROM daily_bar "
         "WHERE symbol = ? AND data_version = 'v1' AND trade_date >= '2026-02-01' "
         "ORDER BY trade_date")
    for s in sorted(set(symbols)):
        rows = con.execute(q, (s,)).fetchall()
        if rows:
            out[s] = pd.DataFrame([dict(r) for r in rows])
    return out


def clipped_rets(closes: np.ndarray, lim: float) -> np.ndarray:
    """收益率序列（越过涨跌停上限的视为数据坏点，截断到 ±lim）。"""
    r = closes[1:] / closes[:-1] - 1.0
    return np.clip(r, -lim, lim)


def sigma_daily(closes: np.ndarray, lim: float = 0.12) -> float | None:
    """σ_daily = 截断后 60 日收益的样本标准差（ddof=1）。"""
    if len(closes) < 21:
        return None
    rets = clipped_rets(closes, lim)
    rets = rets[np.isfinite(rets)]
    if len(rets) < 20:
        return None
    sd = float(np.std(rets, ddof=1))
    return sd if sd > 0 else None


def build_trades(con, dedupe: bool = True):
    buys, n_raw = load_buys(con, dedupe)
    cal = load_calendar(con)
    idx = {d: i for i, d in enumerate(cal)}
    bars = load_bars(con, buys["symbol"].tolist())
    recs, drop = [], {"no_bars": 0, "no_cal": 0, "no_sigma": 0, "no_entry": 0,
                      "short_window": 0, "limit_up_entry": 0}
    clipped = {"sigma": 0, "path": 0}
    for _, r in buys.iterrows():
        sym, d, prof = r["symbol"], r["date"], r["profile"]
        b = bars.get(sym)
        if b is None:
            drop["no_bars"] += 1
            continue
        if d not in idx:
            drop["no_cal"] += 1
            continue
        di, lim = idx[d], board_limit(sym)
        hist = b[b["trade_date"] < d].tail(SIGMA_WIN + 1)
        if len(hist) < SIGMA_WIN + 1:
            drop["no_sigma"] += 1
            continue
        h_close = hist["close"].astype(float).to_numpy()
        raw = h_close[1:] / h_close[:-1] - 1.0
        clipped["sigma"] += int(np.sum(np.abs(raw) > lim))
        sd = sigma_daily(h_close, lim)
        if sd is None:
            drop["no_sigma"] += 1
            continue
        e = di + 1
        if e + H - 1 > len(cal) - 1:
            drop["short_window"] += 1
            continue
        entry_date = cal[e]
        e_rows = b[b["trade_date"] == entry_date]
        if e_rows.empty:
            drop["no_entry"] += 1
            continue
        entry_px = float(e_rows.iloc[0]["open"])
        if not (entry_px > 0):
            drop["no_entry"] += 1
            continue
        lu = e_rows.iloc[0].get("limit_up")
        if lu is not None and lu == lu and entry_px >= float(lu) * 0.999:
            drop["limit_up_entry"] += 1
            continue
        end_date = cal[e + H - 1]
        win = b[(b["trade_date"] >= entry_date) & (b["trade_date"] <= end_date)]
        if len(win) < 5:
            drop["short_window"] += 1
            continue
        closes = win["close"].astype(float).to_numpy()
        # 截断重建路径（首个收益从入场 open 起算，容差 2×limit）
        r0 = float(np.clip(closes[0] / entry_px - 1.0, -2 * lim, 2 * lim))
        r_next = clipped_rets(closes, lim)
        clipped["path"] += int(np.sum(np.abs(closes[1:] / closes[:-1] - 1.0) > lim))
        path = [entry_px * (1.0 + r0)]
        for x in r_next:
            path.append(path[-1] * (1.0 + x))
        path = np.array(path)
        recs.append({
            "symbol": sym, "profile": prof, "date": d, "entry_date": entry_date,
            "entry_px": entry_px, "sigma_d": sd, "sigma_h": sd * sqrt(H),
            "sigma_ann": sd * sqrt(252), "path": path, "n_days": len(path),
            "r_none": float(path[-1] / entry_px - 1.0),
        })
    print("剔除统计:", {k: v for k, v in drop.items() if v})
    print(f"数据修复：σ 窗口截断 {clipped['sigma']} 个 bar，持有路径截断 {clipped['path']} 个 bar")
    return pd.DataFrame(recs), bars, cal, n_raw


# --------------------------------------------------------------------------- 规则
def simulate(row, stop_pct: float, start_offset: int) -> tuple[float, int, bool]:
    """按收盘价逐日检查止损；start_offset=1 → 入场次日起（T+1 可卖）。"""
    path = row["path"]
    for i in range(start_offset, len(path)):
        if path[i] / row["entry_px"] - 1.0 <= -stop_pct:
            return float(path[i] / row["entry_px"] - 1.0), i, True
    return float(row["r_none"]), len(path) - 1, False


def stats(x: np.ndarray) -> dict:
    return {"n": len(x), "median": float(np.median(x)), "mean": float(np.mean(x)),
            "win": float((x > 0).mean()), "p10": float(np.percentile(x, 10)),
            "p05": float(np.percentile(x, 5)), "worst": float(np.min(x)),
            "std": float(np.std(x, ddof=1))}


def paired_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    from scipy import stats as st
    d = a - b
    if len(d) < 3 or np.std(d, ddof=1) == 0:
        return float("nan"), float("nan")
    t, p = st.ttest_rel(a, b)
    return float(t), float(p)


def main() -> None:
    con = connect()
    df, bars, cal, n_raw = build_trades(con)
    con.close()
    n = len(df)
    print(f"\n样本：{n} 笔（原始 buy 推荐 {n_raw} 条 → 按 symbol+date 去重；σ/窗口不足剔除后）")
    df["stop_pct_fixed"] = df["profile"].map(PROF_STOP)
    df["stop_in_sigma"] = df["stop_pct_fixed"] / df["sigma_h"]
    print("[口径复算] 固定止损折 σ_h(20d)：中位 {:.2f}σ，<1σ {:.1%}，<2σ {:.1%}".format(
        df["stop_in_sigma"].median(), (df["stop_in_sigma"] < 1).mean(),
        (df["stop_in_sigma"] < 2).mean()))
    print("[口径复算] σ_ann：中位 {:.0%}（p10 {:.0%}~p90 {:.0%}），最大/最小 {:.1f}×".format(
        df["sigma_ann"].median(), df["sigma_ann"].quantile(0.10),
        df["sigma_ann"].quantile(0.90), df["sigma_ann"].max() / df["sigma_ann"].min()))

    k_grid = (0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 1.0, 1.5, 2.0)
    rules = [("无风控(持满20日)", None, 1), ("固定 -8%/-12%", "fixed", 1),
             ("固定(含入场日)", "fixed", 0)]
    rules += [(f"{k:g}σ", k, 1) for k in k_grid]
    out, trig = {}, {}
    for name, k, off in rules:
        rets, hit = [], []
        for _, row in df.iterrows():
            if k is None:
                rets.append(row["r_none"])
                hit.append(False)
                continue
            stop = row["stop_pct_fixed"] if k == "fixed" else float(k) * row["sigma_h"]
            r, _, h = simulate(row, stop, off)
            rets.append(r)
            hit.append(h)
        out[name] = np.array(rets) - COST
        trig[name] = float(np.mean(hit))

    base = out["无风控(持满20日)"]
    fixed = out["固定 -8%/-12%"]
    print(f"\n== 配对表（逐笔收益，扣 {COST:.2%} 往返成本；n={n}）==")
    hdr = (f"{'方案':<18}{'中位':>8}{'均值':>8}{'胜率':>7}{'p10':>8}{'p05':>8}"
           f"{'最差':>8}{'触发率':>7}{'vs无风控t':>10}{'vs固定t':>9}")
    print(hdr)
    print("-" * 74)
    table = []
    for name, _, _ in rules:
        s = stats(out[name])
        t0, p0 = paired_t(out[name], base)
        t1, p1 = paired_t(out[name], fixed)
        print(f"{name:<18}{s['median']:>8.2%}{s['mean']:>8.2%}{s['win']:>7.1%}"
              f"{s['p10']:>8.2%}{s['p05']:>8.2%}{s['worst']:>8.2%}{trig[name]:>7.1%}"
              f"{(f'{t0:.2f}' if t0 == t0 else 'n/a'):>10}"
              f"{(f'{t1:.2f}' if t1 == t1 else 'n/a'):>9}")
        table.append({"name": name, **s, "trigger": trig[name], "t0": t0, "p0": p0,
                      "t1": t1, "p1": p1})

    # ---- 止损触发分解：帮了忙 vs 砍错了 ----
    print("\n== 止损触发分解（仅触发笔；Δ = 止损出场 − 持满，>0 = 止损帮忙） ==")
    print(f"{'方案':<16}{'n触发':>6}{'占比':>7}{'帮上忙':>8}{'砍错':>7}"
          f"{'均值Δ|帮忙':>11}{'均值Δ|砍错':>11}{'净Δ均值':>9}{'净Δ中位':>9}")
    masks = {}
    for name, k, off in rules:
        if k is None:
            masks[name] = np.zeros(n, dtype=bool)
            continue
        masks[name] = np.array([
            simulate(r, r["stop_pct_fixed"] if k == "fixed" else float(k) * r["sigma_h"],
                     off)[2] for _, r in df.iterrows()])
    for name, k, _ in rules:
        if k is None:
            continue
        d = out[name] - base
        m = masks[name]
        if m.sum() == 0:
            print(f"{name:<16}{0:>6}{0.0:>7.1%}      —      —          —          —        —        —")
            continue
        helped, hurt = d[m][d[m] > 0], d[m][d[m] < 0]
        print(f"{name:<16}{m.sum():>6}{m.mean():>7.1%}{(d[m] > 0).mean():>8.1%}"
              f"{(d[m] < 0).mean():>7.1%}"
              f"{(helped.mean() if len(helped) else 0):>11.2%}"
              f"{(hurt.mean() if len(hurt) else 0):>11.2%}"
              f"{d[m].mean():>9.2%}{np.median(d[m]):>9.2%}")

    # ---- 分轨 ----
    print("\n== 分轨（触发率与收益） ==")
    for prof in ("main", "star"):
        m = (df["profile"] == prof).to_numpy()
        if m.sum() < 10:
            continue
        sub = df[m]
        tr_f = np.mean([simulate(r, r["stop_pct_fixed"], 1)[2] for _, r in sub.iterrows()])
        tr_1 = np.mean([simulate(r, 1.0 * r["sigma_h"], 1)[2] for _, r in sub.iterrows()])
        tr_15 = np.mean([simulate(r, 1.5 * r["sigma_h"], 1)[2] for _, r in sub.iterrows()])
        print(f"  {prof:<5} n={m.sum():>3}  触发率：固定 {tr_f:.1%} / 1σ {tr_1:.1%} / 1.5σ {tr_15:.1%}")
        for name in ("无风控(持满20日)", "固定 -8%/-12%", "0.5σ", "0.75σ", "1σ", "1.5σ"):
            x = out[name][m]
            print(f"        {name:<14} 中位 {np.median(x):>7.2%} 胜率 {(x > 0).mean():>6.1%} "
                  f"p10 {np.percentile(x, 10):>7.2%} 最差 {x.min():>7.2%}")

    # ---- 仓位 ∝1/σ ----
    print("\n== 仓位 ∝1/σ（分轨基础仓位 star 25% / main 12%，按轨内中位 σ 标定 target） ==")
    df["base_frac"] = df["profile"].map(BASE_FRAC)
    tgt = {p: BASE_FRAC[p] * float(g["sigma_ann"].median())
           for p, g in df.groupby("profile")}
    df["target_risk"] = df["profile"].map(tgt)
    df["w_raw"] = df["target_risk"] / df["sigma_ann"]
    df["coef"] = df["w_raw"] / df["base_frac"]
    df["w_clip"] = df["base_frac"] * np.clip(df["coef"], 0.5, 2.0)
    print("等风险系数 1/σ：中位 {:.2f}×，p05 {:.2f}×，p95 {:.2f}×，范围 {:.2f}×~{:.2f}×".format(
        df["coef"].median(), df["coef"].quantile(0.05), df["coef"].quantile(0.95),
        df["coef"].min(), df["coef"].max()))
    print("σ 与收益：Pearson {:.3f}（高波动组在本窗口是赢家——见下）".format(
        float(np.corrcoef(df["sigma_ann"], base)[0, 1])))

    def book(label: str, rates: np.ndarray, w: np.ndarray) -> None:
        contrib = w * rates
        per_unit = contrib.sum() / w.sum()
        print(f"  {label:<20} 收益/元 {per_unit:>7.2%}  贡献均值 {contrib.mean():>+7.2%} "
              f"std {contrib.std(ddof=1):>6.2%}  收益/风险 {per_unit / contrib.std(ddof=1):>5.2f} "
              f"p10 {np.percentile(contrib, 10):>+7.2%}  最差5笔 {np.sort(contrib)[:5].sum():>+7.2%}")

    for rule_name in ("固定 -8%/-12%", "0.5σ", "0.75σ", "1σ"):
        print(f"  [{rule_name}]")
        book("等权", out[rule_name], df["base_frac"].to_numpy())
        book("∝1/σ（未截断）", out[rule_name], df["w_raw"].to_numpy())
        book("∝1/σ（截断 0.5~2）", out[rule_name], df["w_clip"].to_numpy())

    # 事前风险份额（按决策日 cohort：同一批买入构成一个组合）
    eq_sh, nm_sh, eq_v, nm_v = [], [], [], []
    for _, g in df.groupby("date"):
        if len(g) < 2:
            continue
        sg = g["sigma_ann"].to_numpy()
        we, wn = g["base_frac"].to_numpy(), g["w_clip"].to_numpy()
        eq_sh.append(float((we * sg / np.sum(we * sg)).max()))
        nm_sh.append(float((wn * sg / np.sum(wn * sg)).max()))
        eq_v.append(float(np.sqrt(np.sum((we * sg) ** 2))))
        nm_v.append(float(np.sqrt(np.sum((wn * sg) ** 2))))
    if eq_sh:
        print(f"  事前风险份额（{len(eq_sh)} 个 cohort）：等权单只最大 {np.median(eq_sh):.1%} → "
              f"∝1/σ 单只最大 {np.median(nm_sh):.1%}；cohort 波动 "
              f"{np.median(eq_v):.1%} → {np.median(nm_v):.1%}")

    # ---- σ 三分组 ----
    q = pd.qcut(df["sigma_ann"], 3, labels=["低波动", "中", "高波动"])
    print("\n== σ 三分组（持满 20 日、扣成本）==")
    for lab, g in df.groupby(q, observed=True):
        x = base[g.index.to_numpy()]
        print(f"  {lab:<6} n={len(g):>3} σ_ann中位 {g['sigma_ann'].median():>4.0%} "
              f"中位收益 {np.median(x):>+7.2%} 胜率 {(x > 0).mean():>6.1%} 均值 {np.mean(x):>+7.2%}")

    # ---- 稳健性：σ 窗口 40/60/120 ----
    print("\n== 稳健性：σ 窗口敏感性（0.5σ / 0.75σ / 2.0σ，同一批） ==")
    for win in (40, 60, 120):
        for k in (0.5, 0.75, 2.0):
            rets, hits = [], []
            for _, row in df.iterrows():
                b = bars[row["symbol"]]
                hist = b[b["trade_date"] < row["date"]].tail(win + 1)
                sd = None
                if len(hist) == win + 1:
                    sd = sigma_daily(hist["close"].astype(float).to_numpy(),
                                     board_limit(row["symbol"]))
                sd = sd or row["sigma_d"]
                r, _, h = simulate(row, k * sd * sqrt(H), 1)
                rets.append(r - COST)
                hits.append(h)
            rets = np.array(rets)
            t, p = paired_t(rets, base)
            print(f"  win={win:>3} {k:g}σ: 中位 {np.median(rets):>7.2%} 胜率 {(rets > 0).mean():>6.1%} "
                  f"p10 {np.percentile(rets, 10):>7.2%} 触发率 {np.mean(hits):>5.1%} "
                  f"vs无风控 t={t:.2f} p={p:.3f}")

    # ---- 落盘 ----
    lines = ["# T1 配对回测结果（task-11，2026-10-23）", "",
             f"- 样本：{n} 笔（225 笔 buy 推荐按 symbol+date 去重后，剔除 σ/窗口不足）",
             f"- 口径：σ=决策日前 {SIGMA_WIN} 日收益 std（超涨跌停的 bar 截断修复）；"
             f"入场 T+1 open；出场触发日 close；持有 {H} 交易日；扣 {COST:.2%} 往返成本",
             f"- 固定止损折 σ_h：中位 {df['stop_in_sigma'].median():.2f}σ，"
             f"<1σ {(df['stop_in_sigma'] < 1).mean():.1%}",
             f"- σ_ann 中位 {df['sigma_ann'].median():.0%}"
             f"（{df['sigma_ann'].min():.0%}~{df['sigma_ann'].max():.0%}）", "",
             "| 方案 | 中位 | 均值 | 胜率 | p10 | p05 | 最差 | 触发率 | vs无风控 t | vs固定 t |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        t0 = "n/a" if r["t0"] != r["t0"] else f"{r['t0']:.2f}"
        t1 = "n/a" if r["t1"] != r["t1"] else f"{r['t1']:.2f}"
        lines.append(
            f"| {r['name']} | {r['median']:.2%} | {r['mean']:.2%} | {r['win']:.1%} | "
            f"{r['p10']:.2%} | {r['p05']:.2%} | {r['worst']:.2%} | {r['trigger']:.1%} | "
            f"{t0} | {t1} |")
    open("research/_task11/RESULTS.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n已写 research/_task11/RESULTS.md")


if __name__ == "__main__":
    sys.exit(main())
