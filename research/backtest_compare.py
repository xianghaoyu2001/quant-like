"""对照回测原型（独立研究，不干扰生产）。

三组策略对照（2024-08 ~ 2026-08，每 5 交易日调仓）：
  A 基线：ML 排名 top-8 满仓（现有模型打分）
  B 择时：A + 大盘状态机（中证500 MA20/60 → 仓位 100%/60%/30%）
  C 结合：B + 买入过滤（价格>MA20 且 MA20 向上 + 前20日>-30%）+ 行业≤2 + 熔断（回撤>10% 减半）

用法：python research/backtest_compare.py --years 2
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("bt")

DB = Path("E:/aiq-portable/data/aiq.db")
MODEL_DIR = Path("D:/aiq-quant-data/models")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FEE = 0.00025  # 单边佣金
SLIPPAGE = 0.0005
TOP_K = 8
HOLD_DAYS = 5  # 调仓间隔
BENCH = "510500"  # 中证500 ETF（大盘状态代理）


def load_bars(start: str, end: str) -> dict[str, pd.DataFrame]:
    import sqlite3
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT symbol, trade_date, open, high, low, close, volume, amount "
        "FROM daily_bar WHERE trade_date>=? AND trade_date<=?",
        con, params=(start, end))
    con.close()
    out = {}
    for sym, g in df.groupby("symbol"):
        g = g.sort_values("trade_date").reset_index(drop=True)
        g["trade_date"] = pd.to_datetime(g["trade_date"])
        out[sym] = g
    return out


def market_regime(bars: pd.DataFrame, dt: pd.Timestamp) -> str:
    """中证500 趋势状态：多头/震荡/空头（MA20/60 关系 + 20日收益）。"""
    b = bars[bars["trade_date"] <= dt]
    if len(b) < 60:
        return "震荡"
    close = b["close"].astype(float)
    ma20 = close.rolling(20).mean().iloc[-1]
    ma60 = close.rolling(60).mean().iloc[-1]
    px = close.iloc[-1]
    r20 = px / close.iloc[-21] - 1 if len(close) > 21 else 0.0
    if px > ma20 > ma60 and r20 > 0:
        return "多头"
    if px < ma20 < ma60:
        return "空头"
    return "震荡"


def precompute_features(bars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """预计算每只股票全历史日频特征（一次——回测提速 ~20 倍）。"""
    out = {}
    for sym, b in bars.items():
        b = b.sort_values("trade_date").reset_index(drop=True)
        close = b["close"].astype(float)
        vol = b["volume"].astype(float)
        ret1 = close.pct_change()
        ret5 = close.pct_change(5)
        ret20 = close.pct_change(20)
        ret60 = close.pct_change(60)
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        vol20 = (close / close.shift(1) - 1).rolling(20).std()
        vratio = vol / vol.shift(1).rolling(5).mean()
        d = close.diff()
        up = d.clip(lower=0).rolling(14).mean()
        dn = (-d.clip(upper=0)).rolling(14).mean()
        rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
        out[sym] = pd.DataFrame({
            "trade_date": b["trade_date"],
            "f_ret_1": ret1, "f_ret_5": ret5, "f_ret_20": ret20, "f_ret_60": ret60,
            "f_volatility_20": vol20,
            "f_ma20_dist": close / ma20 - 1, "f_ma60_dist": close / ma60 - 1,
            "f_volume_ratio_5": vratio, "f_rsi_14": rsi,
            "f_momentum_20_60": ret20 - ret60,
            "f_ma5_dist": close / close.rolling(5).mean() - 1,
            "close": close, "volume": vol,
        })
    return out


def ml_score(sym: str, feat: pd.DataFrame, dt: pd.Timestamp,
             model, model_cols, scaler, fillers, scaler_cols) -> float | None:
    """用现有 LGB 模型对单股在 dt 时点打分（预计算特征查表）。"""
    row = feat[feat["trade_date"] <= dt]
    if len(row) < 2:
        return None
    row = row.iloc[-1]
    if not np.isfinite(row["f_ret_20"]) or not np.isfinite(row["f_rsi_14"]):
        return None
    try:
        x = pd.DataFrame([{k: float(row[k]) for k in model_cols
                           if k in feat.columns}], dtype="float32")
        miss = [c for c in model_cols if c not in x.columns]
        for c in miss:
            x[c] = fillers.get(c, 0.0)
        x = x[model_cols]
        if scaler is not None and scaler_cols:
            xc = x[scaler_cols].copy()
            x[scaler_cols] = scaler.transform(xc)
        return float(model.predict(x)[0])
    except Exception as e:  # noqa: BLE001
        logger.debug("score fail %s: %s", sym, e)
        return None
        miss = [c for c in model_cols if c not in x.columns]
        for c in miss:
            x[c] = fillers.get(c, 0.0)
        x = x[model_cols]
        if scaler is not None and scaler_cols:
            xc = x[scaler_cols].copy()
            x[scaler_cols] = scaler.transform(xc)
        return float(model.predict(x)[0])
    except Exception as e:  # noqa: BLE001
        logger.debug("score fail %s: %s", sym, e)
        return None


def _rsi(close: pd.Series, n: int) -> float:
    d = close.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    rs = up / dn.replace(0, np.nan)
    v = (100 - 100 / (1 + rs)).iloc[-1]
    return 50.0 if np.isnan(v) else float(v)


def simulate(strategy: str, dates: list[pd.Timestamp], bars: dict,
             feats: dict[str, pd.DataFrame],
             model, model_cols, scaler, fillers, scaler_cols,
             bench_bars: pd.DataFrame) -> dict:
    cash = 1_000_000.0
    holdings: dict[str, tuple[int, float]] = {}  # sym -> (qty, avg_cost)
    equity_curve: list[float] = []
    trades = 0
    wins = 0
    peak_eq = 1_000_000.0
    halved = False
    last_rebalance = None

    for dt in dates:
        # 每日净值（持仓按最新价）
        mv = 0.0
        for sym, (qty, cost) in holdings.items():
            b = bars.get(sym)
            if b is not None:
                last = b[b["trade_date"] <= dt]
                if len(last):
                    px = float(last["close"].iloc[-1])
                    mv += qty * px
        equity = cash + mv
        equity_curve.append(equity)
        peak_eq = max(peak_eq, equity)
        dd = equity / peak_eq - 1

        # 熔断（仅 C）：回撤 >10% → 减半
        if strategy in ("C", "D") and dd < -0.10 and not halved:
            for sym in list(holdings):
                qty, cost = holdings[sym]
                sell_qty = qty // 2
                if sell_qty > 0:
                    b = bars.get(sym)
                    if b is not None:
                        last = b[b["trade_date"] <= dt]
                        if len(last):
                            px = float(last["close"].iloc[-1])
                            cash += sell_qty * px * (1 - FEE - SLIPPAGE)
                            holdings[sym] = (qty - sell_qty, cost)
            halved = True
            logger.info("[%s] %s 熔断减半", strategy, dt.date())

        # 调仓（每 HOLD_DAYS 交易日）
        if last_rebalance is not None and (dt - last_rebalance).days < HOLD_DAYS:
            continue
        last_rebalance = dt
        halved = False

        # 大盘状态（B/C）
        regime = market_regime(bench_bars, dt) if strategy in ("B", "C") else "多头"
        cap = {"多头": 1.0, "震荡": 0.6, "空头": 0.3}[regime]

        # 打分全市场 → top-K
        scored: list[tuple[str, float]] = []
        for sym, b in bars.items():
            if len(b) < 60 or b["trade_date"].iloc[-1] < dt - pd.Timedelta(days=7):
                continue  # 上市不足或已停牌
            s = ml_score(sym, feats.get(sym, b), dt, model, model_cols, scaler, fillers, scaler_cols)
            if s is not None and np.isfinite(s):
                scored.append((sym, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        candidates = scored[: TOP_K * 2]

        # C：买入过滤（趋势 + 深跌 + 行业≤2）
        if strategy in ("C", "D"):
            kept = []
            ind_count: dict[str, int] = {}
            for sym, s in candidates:
                b = bars[sym]
                sub = b[b["trade_date"] <= dt]
                if len(sub) < 61:
                    continue
                close = sub["close"].astype(float)
                ma20 = close.rolling(20).mean().iloc[-1]
                ma20_prev = close.rolling(20).mean().iloc[-2]
                px = close.iloc[-1]
                if not (px > ma20 and ma20 >= ma20_prev * 0.995):
                    continue
                if strategy == "C":  # D（折中）不做深跌绝对限制——保留超跌反弹机会
                    r20 = px / close.iloc[-21] - 1 if len(close) > 21 else 0.0
                    if r20 < -0.30:
                        continue
                ind = sym[:3]
                if ind_count.get(ind, 0) >= 2:
                    continue
                ind_count[ind] = ind_count.get(ind, 0) + 1
                kept.append((sym, s))
            candidates = kept
        elif strategy == "B":
            # B 无个股过滤——只仓位缩放
            pass

        n_buy = min(len(candidates), TOP_K)
        n_buy = max(1, int(n_buy * cap)) if candidates else 0
        target = {sym: s for sym, s in candidates[:n_buy]}

        # 卖出不在目标/低于目标的
        for sym in list(holdings):
            if sym not in target:
                qty, cost = holdings[sym]
                b = bars.get(sym)
                if b is not None:
                    last = b[b["trade_date"] <= dt]
                    if len(last):
                        px = float(last["close"].iloc[-1])
                        cash += qty * px * (1 - FEE - SLIPPAGE)
                        trades += 1
                        if px > cost:
                            wins += 1
                        del holdings[sym]

        # 买入
        if target:
            per = cash * 0.95 / len(target) if len(target) else 0
            for sym, s in target.items():
                if sym in holdings:
                    continue
                b = bars.get(sym)
                if b is None:
                    continue
                last = b[b["trade_date"] <= dt]
                if not len(last):
                    continue
                px = float(last["close"].iloc[-1]) * (1 + SLIPPAGE)
                qty = int(per / px / 100) * 100
                if qty <= 0:
                    continue
                cost = qty * px * (1 + FEE)
                if cost > cash:
                    qty = int(cash * 0.95 / px / 100) * 100
                    cost = qty * px * (1 + FEE)
                if qty <= 0:
                    continue
                cash -= cost
                holdings[sym] = (qty, px)
                trades += 1

    eq = pd.Series(equity_curve)
    total_ret = eq.iloc[-1] / eq.iloc[0] - 1
    n = len(eq)
    yrs = n / 244
    ann = (1 + total_ret) ** (1 / yrs) - 1 if yrs > 0 else 0.0
    max_dd = float((eq / eq.cummax() - 1).min())
    rets = eq.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(244)) if rets.std() > 0 else 0.0
    win_rate = wins / trades if trades else 0.0
    return {
        "strategy": strategy, "total_ret": total_ret, "ann": ann,
        "max_dd": max_dd, "sharpe": sharpe, "win_rate": win_rate,
        "trades": trades, "final_equity": float(eq.iloc[-1]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=2)
    ap.add_argument("--symbols", type=str, default="")
    ap.add_argument("--skip-a", action="store_true", help="跳过策略 A（结果已有时）")
    ap.add_argument("--skip-b", action="store_true", help="跳过策略 B")
    ap.add_argument("--skip-c", action="store_true", help="跳过策略 C")
    args = ap.parse_args()
    end = "2026-08-06"
    start = f"{int(end[:4]) - args.years}-08-01"

    import joblib
    # 现有 active 模型
    import sqlite3
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    path = con.execute(
        "SELECT path FROM model_registry WHERE status='active'").fetchone()[0]
    con.close()
    art = joblib.load(path)
    if isinstance(art, dict):
        model = art.get("model") or art.get("lgb_model")
        model_cols = art.get("cols", [])
        scaler = art.get("scaler")
        fillers = art.get("fillers", {})
        scaler_cols = art.get("scaler_cols", [])
    else:
        model = art.model
        model_cols = art.cols
        scaler = art.scaler
        fillers = art.fillers
        scaler_cols = art.scaler_cols

    logger.info("模型 %s | 训练列 %d | 回测区间 %s ~ %s",
                Path(path).name, len(model_cols), start, end)
    logger.info("加载日线...")
    bars = load_bars(start, end)
    logger.info("日线加载 %d 只", len(bars))
    bench = bars.get(BENCH)
    if bench is None:
        logger.warning("缺少 %s，用中证500指数代替（找 000905）", BENCH)
        bench = bars.get("000905")
    dates = sorted({d for b in bars.values() for d in b["trade_date"]})
    dates = [d for d in dates if d >= pd.Timestamp(f"{start[:4]}-08-15")]

    logger.info("预计算特征表...")
    feats = precompute_features(bars)
    logger.info("特征表完成 %d 只", len(feats))

    results = []
    strats = ("D",) if args.skip_c else (("C", "D") if args.skip_b else (("B", "C") if args.skip_a else ("A", "B", "C", "D")))
    for strat in strats:
        t0 = time.time()
        logger.info("== 策略 %s 开始（%d 个交易日）==", strat, len(dates))
        r = simulate(strat, dates, bars, feats, model, model_cols, scaler,
                     fillers, scaler_cols, bench)
        r["seconds"] = round(time.time() - t0)
        results.append(r)
        logger.info("== %s 完成: 年化 %+.1f%% 回撤 %.1f%% 夏普 %.2f 胜率 %.0f%% 交易 %d（%.0fs）==",
                    strat, r["ann"] * 100, r["max_dd"] * 100, r["sharpe"],
                    r["win_rate"] * 100, r["trades"], r["seconds"])

    out = Path("research/bt_compare_result.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n===== 结果 =====")
    print(f"{'策略':<8}{'年化':>8}{'最大回撤':>10}{'夏普':>8}{'胜率':>8}{'交易数':>8}")
    for r in results:
        print(f"{r['strategy']:<8}{r['ann']*100:>7.1f}%{r['max_dd']*100:>9.1f}%"
              f"{r['sharpe']:>8.2f}{r['win_rate']*100:>7.0f}%{r['trades']:>8}")


if __name__ == "__main__":
    main()
