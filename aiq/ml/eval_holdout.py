# -*- coding: utf-8 -*-
"""模型 A/B 评估核心（纯函数，无 DB / 无模型加载 / 无随机性）。

## 为什么需要这个模块

现有评估（`scripts/evaluate_and_register_profiles.py --fast`）有两个硬伤，导致
"IC 高 0.002 就上线"这类判断不可信：

1. **口径不完整**：`--fast` 只读特征缓存基础层（85 列），缺 25 个上下文列
   （`f_industry_code` / `f_ind_mom_*` / `f_ind_*` 状态 / `f_mkt_*` / 情绪 / 估值），
   模型看不到这些列 → 指标是**保守下界**。实测主轨 IC 下界 0.148 vs 完整口径 0.167
   （低 13%）；下界比较会系统性偏袒"不依赖上下文特征"的模型。
2. **只报 IC**：IC 高不代表赚钱——没有十分位单调性、没有 Top-K 相对中位 alpha、
   没有扣成本后的组合收益，也没有"两个模型是不是几乎一样"的判定。

本模块把评估口径收敛成一组纯函数，使 `scripts/eval_ab.py` 与测试共用同一实现。

## 口径约定（全部显式，不隐式取默认）

- `min_n=30`：逐日截面的最小样本数（A 股单日 ≥30 只有统计意义）。
- **目标列**：默认用 `ret_fwd`（毛收益，不扣成本）；成本在组合层单列扣除。
  `ret_fwd` 由 `aiq.ml.labels.forward_returns` 定义：
  `close_{t+1+h} / open_{t+1} - 1`（T 收盘出信号 → T+1 开盘入场 → T+1+h 收盘出场）。
- **alpha**：Top-K 组合收益 − 当日全截面**中位数**收益（不是均值——均值被
  少数暴涨股主导，中位数才是"随机选一只"的中位结果）。
- **成本**：`cost_rate = 2*commission + stamp_tax + 2*slippage`（买卖双边 + 印花税），
  按 `turnover` 折算（默认 1.0 = 每期全部换手，最保守）。
- **胜出判定**：净值后 Top-K alpha 为主（逐日配对 t），ICIR 为辅；
  且必须先通过"同面板 / 同口径 / 无缺列"三项前置检查。

## 护栏（为什么必须挡在指标前面）

- `check_oos`：模型 `train_end_date` 晚于评估窗口起点 → 样本内，数字再好看也是
  自欺（生产现状：两轨模型 train_end 都是数据末日，任何历史窗口都是样本内）。
- `check_same_panel`：两模型必须在**同一批 symbol / 日期**上比较，否则差异里
  混了标的池差异。
- `check_missing_cols`：缺列数 >0 → 指标是下界，不许参与"哪个模型更好"的判定。
- `pred_correlation`：两模型预测相关 >0.95 → 等价，A/B 无意义（别被 0.002 骗）。

纯函数约定：输入 `pd.Series`/`np.ndarray` + `dates`，输出 plain dict（可 JSON
序列化），不修改入参，不读全局状态。
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

MIN_N_DEFAULT = 30
N_BINS_DEFAULT = 10
CORR_EQUIVALENT = 0.95      # 预测相关性高于此 → A/B 无意义
T_CLEAR = 2.0               # 配对 t 绝对值 ≥ 此 → 明确胜出
T_WEAK = 1.0                # 1.0 ≤ |t| < 2.0 → 弱倾向
# 2026-10-26 审计 P0-4：HAC(Bartlett) 滞后阶数，取标签周期（20 日）
HAC_LAG = 20
EPS_STD = 1e-12


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------

def _frame(pred: Sequence[float], target: Sequence[float],
           dates: Sequence, keep_na_target: bool = False) -> pd.DataFrame:
    """对齐成 (p, y, d) 三列，去 NaN/inf，日期规范化为 YYYY-MM-DD 字符串。

    keep_na_target=True：**保留目标为 NaN 的行**（只丢弃预测/日期缺失）。
    topk_alpha 必须用这个口径 —— 见其 docstring 的评估前视说明。
    """
    p = pd.Series(np.asarray(pred, dtype="float64"))
    y = pd.Series(np.asarray(target, dtype="float64"))
    d = pd.Series([str(x)[:10] for x in dates])
    if not (len(p) == len(y) == len(d)):
        raise ValueError("pred/target/dates 长度不一致: %d/%d/%d"
                         % (len(p), len(y), len(d)))
    df = pd.DataFrame({"p": p, "y": y, "d": d})
    df = df.replace([np.inf, -np.inf], np.nan)
    if keep_na_target:
        return df.dropna(subset=["p", "d"])
    return df.dropna()


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman 秩相关（average rank + Pearson），常数序列返回 None。"""
    if len(a) < 3:
        return None
    ra = pd.Series(a, dtype="float64").rank()
    rb = pd.Series(b, dtype="float64").rank()
    if ra.std(ddof=0) < EPS_STD or rb.std(ddof=0) < EPS_STD:
        return None
    return float(np.corrcoef(ra.to_numpy(), rb.to_numpy())[0, 1])


def _hac_se(x: Sequence[float], lag: int = HAC_LAG) -> float | None:
    """Newey-West (HAC, Bartlett 核) 标准误——修正**重叠持有期**的自相关。

    2026-10-26 审计 P0-4：20 日标签的相邻决策日窗口高度重叠、Top-K 名单也常重复，
    日度 alpha 序列一阶自相关实测约 0.95。旧实现 `std/sqrt(n)`（独立样本假设）
    把 t 值放大约 1.8~3.8 倍（实证：配对 t=3.040 → HAC 1.648；IC t=9.754 → 2.537）。
    按 Bartlett 权重估计长期方差，返回 sqrt(long_run_var/n)；样本<3 或方差非正→None。

    2026-10-27 修复（审计 A10 / task-12 D11）：本模块此前有**两套 HAC**
    （本函数 L=min(lag,n-1)+1/n，newey_west_t 的 L=min(lags,n//2)+1/(n-1)），
    n<40 时两者结论不一致。现统一委派 newey_west_t（唯一实现，含 n//2 截断），
    本函数只保留薄封装以兼容既有调用点。
    """
    return newey_west_t(x, lag).get("se_nw")


def _mean_std(x: Sequence[float]) -> tuple[float | None, float | None]:
    arr = np.asarray([v for v in x if v is not None and np.isfinite(v)],
                     dtype="float64")
    if arr.size == 0:
        return None, None
    if arr.size == 1:
        return float(arr[0]), None
    return float(arr.mean()), float(arr.std(ddof=1))


# ---------------------------------------------------------------------------
# 1) IC / ICIR / IC>0 占比
# ---------------------------------------------------------------------------

def daily_cs_ic(pred: Sequence[float], target: Sequence[float], dates: Sequence,
                min_n: int = MIN_N_DEFAULT) -> dict:
    """逐日截面 Spearman IC → {ic_mean, ic_std, icir, ic_pos_share, n_days, ic_series}。

    min_n：当日截面样本数下限（不足则跳过该日，不计入 n_days）。
    ICIR = mean(ic) / std(ic)（ddof=1）；标准差为 0 或仅 1 天 → icir=None。
    """
    df = _frame(pred, target, dates)
    ics: list[tuple[str, float]] = []
    skipped = 0
    for d, g in df.groupby("d", sort=True):
        if len(g) < min_n or g["p"].std(ddof=0) < EPS_STD \
                or g["y"].std(ddof=0) < EPS_STD:
            skipped += 1
            continue
        r = _spearman(g["p"].to_numpy(), g["y"].to_numpy())
        if r is None:
            skipped += 1
            continue
        ics.append((str(d), r))
    vals = [v for _, v in ics]
    mean, std = _mean_std(vals)
    icir = (mean / std) if (mean is not None and std and std > EPS_STD) else None
    pos = float(np.mean([v > 0 for v in vals])) if vals else None
    return {"ic_mean": mean, "ic_std": std, "icir": icir,
            "ic_pos_share": pos, "n_days": len(vals),
            "n_skipped_days": skipped, "n_rows": int(len(df)),
            "ic_series": [[d, float(v)] for d, v in ics]}


# ---------------------------------------------------------------------------
# 2) 十分位单调性
# ---------------------------------------------------------------------------

def decile_profile(pred: Sequence[float], target: Sequence[float], dates: Sequence,
                   n_bins: int = N_BINS_DEFAULT,
                   min_n: int = MIN_N_DEFAULT) -> dict:
    """逐日按预测分位分 n_bins 组，各组的平均前向收益（跨日均值）。

    返回：
      bin_mean      : list[float|None]，第 0 组=预测最低，最后 1 组=预测最高
      monotonicity  : Spearman(bin 序号, bin 均值)——1.0 完全单调递增
      long_short    : 最高组 − 最低组（跨日平均）
      ls_hit_rate   : 最高组 > 最低组 的天数占比
      top_minus_mid : 最高组 − 全体均值
    分位切分用当日 rank(method="first")，避免 pred 大量并列时 qcut 边界报错。
    """
    df = _frame(pred, target, dates)
    acc: list[list[float]] = [[] for _ in range(n_bins)]
    ls_series: list[float] = []
    used = 0
    for _d, g in df.groupby("d", sort=True):
        if len(g) < max(min_n, n_bins):
            continue
        # 按当日预测分位指派（并列按原始出现序，等价于最小随机性打散）
        r = g["p"].rank(method="first")
        idx = np.minimum((r.to_numpy() - 1) * n_bins // len(g), n_bins - 1)
        y = g["y"].to_numpy()
        means = []
        ok = True
        for b in range(n_bins):
            v = y[idx == b]
            if v.size == 0:
                ok = False
                break
            means.append(float(v.mean()))
        if not ok:
            continue
        for b in range(n_bins):
            acc[b].append(means[b])
        ls_series.append(means[-1] - means[0])
        used += 1
    bin_mean = [(float(np.mean(v)) if v else None) for v in acc]
    mono = None
    if used >= 3 and all(v is not None for v in bin_mean):
        mono = _spearman(np.arange(n_bins, dtype=float),
                         np.array(bin_mean, dtype=float))
    ls_mean, ls_std = _mean_std(ls_series)
    all_vals = [v for v in bin_mean if v is not None]
    top = bin_mean[-1]
    mid = float(np.mean(all_vals)) if all_vals else None
    return {"n_bins": n_bins, "bin_mean": bin_mean, "n_days": used,
            "monotonicity": mono, "long_short": ls_mean,
            "long_short_std": ls_std,
            "ls_hit_rate": (float(np.mean([x > 0 for x in ls_series]))
                            if ls_series else None),
            "top_minus_mid": (top - mid) if (top is not None and mid is not None)
            else None}


# ---------------------------------------------------------------------------
# 3) Top-K 相对中位 alpha（毛/净）
# ---------------------------------------------------------------------------

def topk_alpha(pred: Sequence[float], target: Sequence[float], dates: Sequence,
               k: int = 5, min_n: int = MIN_N_DEFAULT) -> dict:
    """逐日 Top-K 组合：alpha = mean(top-K) − median(当日全截面)。

    返回 summary + `alpha_series`（逐日，供配对显著性检验）。k<=0 时用全部。
    """
    # 2026-10-26 修复（Codex 模型评估 P0-5，**评估前视**）：旧实现先用
    # `_frame(...).dropna()` 丢掉目标缺失的股票，**再**排序取 Top-K。
    # 目标缺失既可能因为评估尾部未成熟，也可能因为该股未来停牌/数据缺失——
    # 后者是"用未来结果事后把当时排第一的股票剔出候选池"，第 2 名因此获得
    # 当时不存在的补位机会（审计隔离复现：pred [.9,.8,.7]、target [NaN,10%,0%]、
    # k=1 → 返回 10%）。
    # 修法：**先按预测排序**（只用当时可见信息），再对入选股票查收益；
    # 收益未知的记入 n_unresolved，从均值中排除但**不让位**。
    df = _frame(pred, target, dates, keep_na_target=True)
    rows: list[tuple[str, float, float]] = []   # (date, topk_mean, alpha)
    used = 0
    n_unresolved = 0
    n_all_unknown = 0
    for d, g in df.groupby("d", sort=True):
        if len(g) < max(min_n, k if k > 0 else 1):
            continue
        kk = len(g) if k <= 0 else min(k, len(g))
        y = g["y"].to_numpy()
        order = np.argsort(-g["p"].to_numpy(), kind="stable")[:kk]
        y_sel = y[order]
        known = ~np.isnan(y_sel)
        n_unresolved += int((~known).sum())
        if int(known.sum()) == 0:
            n_all_unknown += 1
            continue
        top = float(y_sel[known].mean())
        y_all = y[~np.isnan(y)]
        if len(y_all) == 0:
            continue
        med = float(np.median(y_all))
        rows.append((str(d), top, top - med))
        used += 1
    tops = [r[1] for r in rows]
    alphas = [r[2] for r in rows]
    meds = [t - a for t, a in zip(tops, alphas)]     # 当日全截面中位收益
    a_mean, a_std = _mean_std(alphas)
    t_mean, _ = _mean_std(tops)
    m_mean, _ = _mean_std(meds)
    se = (a_std / math.sqrt(len(alphas))) if (a_std and len(alphas) > 1) else None
    _a_se_hac = _hac_se(alphas, lag=HAC_LAG)
    return {"k": k, "n_days": used,
            # 2026-10-26（Codex P0-5）：入选但收益未知的样本数（不让位）
            "n_unresolved": n_unresolved,
            "n_days_all_unknown": n_all_unknown,
            "topk_mean_ret": t_mean, "median_ret_mean": m_mean,
            "alpha_mean": a_mean, "alpha_std": a_std,
            "alpha_se": se,
            "alpha_t": (a_mean / se) if (a_mean is not None and se and se > 0)
            else None,
            "alpha_se_hac": _a_se_hac,
            "alpha_t_hac": (a_mean / _a_se_hac)
                           if (a_mean is not None and _a_se_hac and _a_se_hac > 0)
            else None,
            "alpha_hit_rate": (float(np.mean([a > 0 for a in alphas]))
                               if alphas else None),
            "alpha_series": [[d, float(a)] for d, _t, a in rows],
            "topk_series": [[d, float(t)] for d, t, _a in rows]}


def apply_cost(gross_ret: float | None, cost_rate: float,
               turnover: float = 1.0) -> float | None:
    """毛收益 → 扣成本净收益。

    cost_rate 是**一次完整买卖往返**的成本（2*commission + stamp + 2*slippage），
    turnover=1.0 表示每期全部换手（一次完整往返）。持有 h 日、每 h 日换一次
    即每期摊一次 cost_rate。
    """
    if gross_ret is None:
        return None
    return float(gross_ret) - float(cost_rate) * float(turnover)


# ---------------------------------------------------------------------------
# 4) 预测相关性（"两个模型是不是几乎一样"）
# ---------------------------------------------------------------------------

def pred_correlation(pred_a: Sequence[float], pred_b: Sequence[float],
                     dates: Sequence, symbols: Sequence | None = None,
                     k: int = 5, min_n: int = MIN_N_DEFAULT) -> dict:
    """两模型预测的相似度，四种视角（缺一不可）。

    - `pooled_spearman`：全部 (date,symbol) 混合后的秩相关（受跨日分数水平漂移影响）
    - `daily_spearman_mean`：**逐日**秩相关的均值（主判据，跨日可比）
    - `daily_spearman_min`：最差的一天（极端分歧可见）
    - `topk_overlap_mean`：逐日 Top-K 名单交集 / K（决策层重合度，最贴近实盘）
    - `rank_abs_diff_mean`：逐日 rank(pct) 绝对差均值（分数尺度无关）
    """
    a = pd.Series(np.asarray(pred_a, dtype="float64"))
    b = pd.Series(np.asarray(pred_b, dtype="float64"))
    if not (len(a) == len(b) == len(dates)):
        raise ValueError("pred_a/pred_b/dates 长度不一致")
    df = pd.DataFrame({"a": a, "b": b, "d": [str(x)[:10] for x in dates]})
    if symbols is not None:
        df["s"] = [str(x) for x in symbols]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["a", "b"])
    pooled = _spearman(df["a"].to_numpy(), df["b"].to_numpy()) if len(df) >= 3 else None
    daily: list[float] = []
    overlaps: list[float] = []
    rdiff: list[float] = []
    for _d, g in df.groupby("d", sort=True):
        if len(g) < min_n:
            continue
        r = _spearman(g["a"].to_numpy(), g["b"].to_numpy())
        if r is not None:
            daily.append(r)
        kk = min(k, len(g))
        if kk > 0:
            ta = set(g["a"].nlargest(kk).index)
            tb = set(g["b"].nlargest(kk).index)
            overlaps.append(len(ta & tb) / float(kk))
        ra = g["a"].rank(pct=True).to_numpy()
        rb = g["b"].rank(pct=True).to_numpy()
        rdiff.append(float(np.mean(np.abs(ra - rb))))
    dmean, dstd = _mean_std(daily)
    return {"pooled_spearman": pooled, "daily_spearman_mean": dmean,
            "daily_spearman_std": dstd,
            "daily_spearman_min": (float(min(daily)) if daily else None),
            "topk_overlap_mean": (float(np.mean(overlaps)) if overlaps else None),
            "rank_abs_diff_mean": (float(np.mean(rdiff)) if rdiff else None),
            "n_days": len(daily), "n_rows": int(len(df)),
            "equivalent": bool(dmean is not None and dmean > CORR_EQUIVALENT)}


# ---------------------------------------------------------------------------
# 5) 护栏
# ---------------------------------------------------------------------------

def check_oos(train_end_by_model: dict[str, str | None], eval_start: str,
              oos_from: str | None = None, label_h: int | None = None) -> dict:
    """样本外检查：模型训练截止日必须**早于**评估窗口起点。

    这是整套评估的第一道闸门——生产两轨模型 `train_end_date` 都等于数据末日
    （全窗回灌 `refit_full: true`），因此任何历史窗口对它们都是**样本内**，
    数字只能用于"相对比较"不能用于"绝对能力"判断。

    2026-10-27 修复（审计 A11 / task-12 D12）：传入 label_h 时增加 **h 日 purge**——
    标签是前向 h 日收益，模型训练标签的真实终点是 train_end+1+h 交易日；旧实现
    只要求 train_end < eval_start，窗口起点取 train_end+1 时仍有约 95% 的标签跨度
    落在训练内。现在要求 eval_start >= 标签终点 + 1 交易日（日历不可用回退自然日）。
    label_h=None 保持旧行为（向后兼容）。
    """
    es = str(eval_start)[:10]
    per: dict[str, dict] = {}
    for m, te in (train_end_by_model or {}).items():
        te_s = str(te)[:10] if te else ""
        if not te_s:
            per[m] = {"train_end": None, "status": "UNKNOWN"}
            continue
        min_start = None
        if label_h is not None:
            try:
                from aiq.ml.walk_forward import advance_trade_days
                terminal = advance_trade_days(te_s, int(label_h) + 1)
                min_start = advance_trade_days(terminal, 1)
            except Exception:  # noqa: BLE001
                min_start = None
        if min_start is not None:
            per[m] = {"train_end": te_s,
                      "status": ("OOS" if es >= min_start else "IN_SAMPLE"),
                      "min_oos_start": min_start,
                      "purge_days": int(label_h) + 1}
        elif te_s < es:
            per[m] = {"train_end": te_s, "status": "OOS"}
        elif te_s == es:
            per[m] = {"train_end": te_s, "status": "BOUNDARY"}
        else:
            per[m] = {"train_end": te_s, "status": "IN_SAMPLE"}
    worst = "OOS"
    for st in ("UNKNOWN", "BOUNDARY", "IN_SAMPLE"):
        if any(v["status"] == st for v in per.values()):
            worst = st
            break
    oos_ok = worst == "OOS"
    if oos_from:
        oos_ok = oos_ok and (es >= str(oos_from)[:10])
    return {"eval_start": es, "oos_from": (str(oos_from)[:10] if oos_from else None),
            "label_h": label_h,
            "per_model": per, "worst_status": worst,
            "oos_ok": bool(oos_ok),
            "message": {
                "OOS": "两模型训练标签终点均早于评估窗口 → 样本外（含 h 日 purge）",
                "BOUNDARY": "有模型训练截止日等于窗口起点 → 边界污染",
                "IN_SAMPLE": ("⚠ 有模型训练标签与评估窗口重叠（train_end + h 日 purge "
                              "后仍样本内）→ 数字只可用于相对比较"
                              if label_h is not None else
                              "⚠ 有模型训练截止日晚于/等于窗口起点 → **样本内**，"
                              "数字只可用于相对比较"),
                "UNKNOWN": "⚠ 缺少 train_end_date → 无法证明样本外",
            }[worst]}


def check_same_panel(fingerprints: Iterable[dict]) -> dict:
    """两模型必须在同一面板上比较（同一批 symbol / 日期 / 行数）。"""
    fps = list(fingerprints)
    keys = ("n_rows", "n_days", "n_symbols", "dates_key", "symbols_key")
    same = True
    detail: dict[str, list] = {}
    for k in keys:
        vals = [fp.get(k) for fp in fps]
        uniq = {str(v) for v in vals}
        detail[k] = vals
        if len(uniq) > 1:
            same = False
    return {"same": same, "detail": detail,
            "message": ("同面板" if same else "⚠ 面板不同（symbol/日期/行数不一致）")}


def check_missing_cols(model_cols: Sequence[str], present_cols: Sequence[str]) -> dict:
    """模型需要但面板缺的列数——>0 即"假下界"，不许参与胜负判定。"""
    need = list(dict.fromkeys(model_cols))
    have = set(present_cols)
    missing = [c for c in need if c not in have]
    return {"n_model_cols": len(need), "n_missing": len(missing),
            "missing": missing[:40],
            "lower_bound": bool(missing),
            "message": ("完整口径（0 缺列）" if not missing else
                        "⚠ 缺 %d 列 → 指标为**保守下界**，不得用于胜负判定"
                        % len(missing))}


# ---------------------------------------------------------------------------
# 6) A/B 判定
# ---------------------------------------------------------------------------

def _paired(a: Sequence[Sequence], b: Sequence[Sequence]) -> dict:
    """逐日配对差（按日期对齐）：{diff_mean, se, t, n}。

    t 的边界语义（重要，别把"完全一样"判成"样本不足"）：
      - n < 3              → t=None（样本不足，无法判定）
      - 逐日差全为 0        → t=0.0（完全平手）
      - 标准差为 0 但均值≠0 → t=±inf（每天都同向，一致无歧义）
    """
    da = {str(d)[:10]: v for d, v in a}
    db = {str(d)[:10]: v for d, v in b}
    common = sorted(set(da) & set(db))
    diffs = [float(da[d]) - float(db[d]) for d in common]
    n = len(diffs)
    mean, std = _mean_std(diffs)
    if n >= 1 and max(abs(x) for x in diffs) < 1e-15:
        return {"n": n, "diff_mean": 0.0, "se": 0.0, "t": 0.0}   # 逐日完全相同
    if n < 3:
        return {"n": n, "diff_mean": mean, "se": None, "t": None}
    if std is None or std <= EPS_STD:
        t = 0.0 if abs(mean or 0.0) < 1e-15 else math.copysign(math.inf, mean)
        return {"n": n, "diff_mean": mean, "se": 0.0, "t": t}
    se = std / math.sqrt(n)
    _se_hac = _hac_se(diffs, lag=HAC_LAG)
    return {"n": n, "diff_mean": mean, "se": se,
            "t": (mean / se) if se > 0 else None,
            "se_hac": _se_hac,
            "t_hac": (mean / _se_hac) if (_se_hac and _se_hac > 0) else None}


def compare_reports(rep_a: dict, rep_b: dict, *,
                    name_a: str = "A", name_b: str = "B",
                    corr: dict | None = None,
                    oos: dict | None = None,
                    panel: dict | None = None) -> dict:
    """A/B 判定（前置闸门 → 主指标配对 t → 辅指标 ICIR → 等价判定）。

    rep_x 需含 `topk`（`alpha_series`）与 `ic`。

    返回字段语义：`verdict` 里的 A/B 指**槽位**（A=第一个参数 rep_a），
    `winner` 指**模型名**（name_a/name_b）。名字与槽位相反时二者会不一致——
    这是刻意的：槽位让排序可机器解析，名字给人看。
    判定顺序（一旦命中即返回，且**明示为什么**）：
      1. 面板不同 / 有缺列 → INVALID
      2. 预测相关 >0.95 → EQUIVALENT（A/B 无意义）
      3. 配对 t ≥ 2 → A 胜；≤ -2 → B 胜
      4. |t| < 1 → 主指标平手 → 用 ICIR 差分抗（再平 → TIE）
      5. 1 ≤ |t| < 2 → 弱倾向（WEAK_*），建议扩窗口
      6. 样本内（oos 不通过）→ 所有结论附 IN_SAMPLE 标记（不改胜负，但不能当证据）
    """
    reasons: list[str] = []
    gate = {"panel": panel, "oos": oos, "corr": corr}
    if panel is not None and not panel.get("same", True):
        return {"verdict": "INVALID", "winner": None, "reasons": [panel["message"]],
                "gate": gate, "paired": None, "in_sample": None}
    # 2026-10-27 修复（审计 A7 / task-12 D7）：缺列护栏 fail-closed——
    # 列集不可读（n_missing=None + lower_bound=True）同样禁止判胜负。
    # 旧实现只查 n_missing 真值：None/0 都放行 → "读不到列集"被当成"0 缺列"。
    _mc_a = rep_a.get("missing_cols") or {}
    _mc_b = rep_b.get("missing_cols") or {}
    if (_mc_a.get("lower_bound") or _mc_b.get("lower_bound")
            or (_mc_a.get("n_missing") or 0) > 0
            or (_mc_b.get("n_missing") or 0) > 0):
        reasons.append("有模型缺列/列集不可读（fail-closed）→ 指标是下界，胜负判定无效")
        return {"verdict": "INVALID", "winner": None, "reasons": reasons,
                "gate": gate, "paired": None, "in_sample": None}

    pa = _paired(rep_a["topk"]["alpha_series"], rep_b["topk"]["alpha_series"])
    ia, ib = rep_a.get("ic") or {}, rep_b.get("ic") or {}
    icir_a, icir_b = ia.get("icir"), ib.get("icir")
    na = (rep_a.get("topk") or {}).get("alpha_mean_net")
    nb = (rep_b.get("topk") or {}).get("alpha_mean_net")
    in_sample = None
    if oos is not None:
        in_sample = not oos.get("oos_ok", False)

    # 2026-10-26 审计 P0-4：判定改用 **HAC 修正后**的 t（重叠持有期下朴素 t 会
    # 放大约 1.8~3.8 倍）。朴素 t 保留在输出里供对比，但不再驱动 verdict。
    _t_naive = pa.get("t")
    t = pa.get("t_hac") if pa.get("t_hac") is not None else _t_naive
    if corr is not None and corr.get("equivalent"):
        reasons.append("预测逐日相关 %.3f > %.2f → 两模型几乎等价，A/B 无意义"
                       % (corr.get("daily_spearman_mean") or float("nan"),
                          CORR_EQUIVALENT))
        return {"verdict": "EQUIVALENT", "winner": None, "reasons": reasons,
                "gate": gate, "paired": pa, "in_sample": in_sample,
                "primary": {"a": na, "b": nb}}

    verdict, winner = "TIE", None
    if t is None:
        reasons.append("配对样本不足 → 无法判定")
        verdict = "INCONCLUSIVE"
    elif t >= T_CLEAR:
        verdict, winner = "A_WINS", name_a
        reasons.append("净 Top-K alpha 配对 t=%.2f ≥ %.1f" % (t, T_CLEAR))
    elif t <= -T_CLEAR:
        verdict, winner = "B_WINS", name_b
        reasons.append("净 Top-K alpha 配对 t=%.2f ≤ -%.1f" % (t, T_CLEAR))
    elif abs(t) >= T_WEAK:
        verdict = "WEAK_A" if t > 0 else "WEAK_B"
        winner = name_a if t > 0 else name_b
        reasons.append("配对 t=%.2f（%.1f≤|t|<%.1f）→ 弱倾向，建议扩窗口/加样本"
                       % (t, T_WEAK, T_CLEAR))
    else:
        reasons.append("净 Top-K alpha 配对 t=%.2f（|t|<%.1f）→ 主指标平手" % (t, T_WEAK))
        if icir_a is not None and icir_b is not None and abs(icir_a - icir_b) > 1e-9:
            winner = name_a if icir_a > icir_b else name_b
            verdict = "TIE_BREAK_ICIR"
            reasons.append("ICIR 差分抗：%s %.3f vs %s %.3f"
                           % (name_a, icir_a, name_b, icir_b))
        else:
            verdict = "TIE"
    if in_sample:
        reasons.append("⚠ 样本内（train_end ≥ 评估窗口起点）→ 结论仅供相对参考")
    return {"verdict": verdict, "winner": winner, "reasons": reasons, "gate": gate,
            "paired": pa, "in_sample": in_sample,
            "t_naive": _t_naive, "t_used": t, "t_is_hac": pa.get("t_hac") is not None,
            "primary": {"a": na, "b": nb},
            "secondary": {"icir_a": icir_a, "icir_b": icir_b}}


# ===========================================================================
# 7) 规则反事实评估：逐日 Top-K × 退出规则网格
#
# 为什么需要这一段（T5 的方法论动机）
# ---------------------------------------------------------------------------
# 现有风控结论基于「recommendation 表里 214 笔推荐」——那是**经过 11 层过滤器
# 选择后**才产生的样本：能被推荐的标的本身就是"模型高分 + 未持仓 + 过了冷却/
# 趋势/利空/LLM/行业配额"的交集。用它评估"止损 8% 好还是 12% 好"，样本既小
# （214 笔、41 个日期）又带选择偏差（被推荐者天然是当日最强的一小撮）。
#
# 正确做法：拿**生产预测的逐日全截面**（prediction 表，每日 3700+ 主轨 / 555
# 科创）构造"每决策日买 top-K"的反事实组合，在同一批标的上比较不同退出规则。
# 这样 ① 候选集不受推荐环节筛选；② 规则之间是**同标的配对**，差异只来自退出
# 时点；③ 样本量按天 × K 扩张一个数量级。
#
# 三条必须守住的口径纪律
# ---------------------------------------------------------------------------
# 1. **逐日截面**：`top_k_by_day` 只在单日字典内排序，绝不跨日混池（跨日混池会
#    把"某天模型整体分数偏高"当成选股能力）。
# 2. **重叠窗口不算独立样本**：相邻决策日的 h=20 持有期高度重叠，故**绝对水平**
#    的显著性被高估（朴素 t 不可当 p 值用）；但**同日同标的的配对差**在重叠结构
#    上相互抵消，配对 t 才是这里唯一可信的推断工具。本模块因此只报配对 t，
#    不报"复利净值曲线"（会把重叠窗口错当连续收益复合）。
# 3. **买不到的不计入**：买入日一字涨停（open ≥ limit_up）或停牌 → 该标的不进
#    当日组合（由调用方过滤），避免用"买不到的价"算收益。

RULE_DEFAULTS = {
    "hold": 20,          # 持有交易日数（= 退出 close 相对入场日的索引偏移）
    "stop_loss": None,   # 成本止损（正数，如 0.08）；None=关
    "stop_sigma": None,  # σ 止损（k·σ_h，如 2.0）；None=关；优先于 stop_loss
    "take_profit": None, # 固定止盈（如 0.15）；None=关
    "trailing": None,    # 移动止盈（收盘价峰值回撤，如 0.10）；None=关
    "ma_stop": None,     # 均线止损周期（如 20）；None=关
    "ma_slope_ok": True, # 均线止损是否要求"均线走平/向上"（生产 exit_reasons 语义）
    "ma_min_day": 2,     # 均线类规则的最小持有日（生产 days_held>=2）
    "min_hold_day": 1,   # T+1 硬约束：最早入场次日卖出（设 0 也按下限 1 处理）
    # ---- 生产语义开关（默认 False/fixed = 保留"理想盘中止损"的反事实口径）----
    # 生产 `portfolio.rules.exit_reasons` 是**收盘价**判止损、移动止盈只在浮盈时
    # 启用且线随浮盈收紧（dynamic）、峰值用日内 high 维护。若直接用理想口径的
    # 结论去改实盘参数，会系统性高估止损/移动止盈的触发率（T4 实证触发率差 2~3x）。
    "stop_on_close": False,        # True=仅收盘价触发；False=盘中止损(low)/跳空(open)
    "trailing_mode": "fixed",      # "fixed"=固定比例；"dynamic"=生产动态收紧
    "trailing_profit_only": False, # True=仅 close>entry 时启用移动止盈（生产）
    "peak_from_high": False,       # True=峰值用 high 维护（生产）
}


def normalize_rule(rule: dict | None = None) -> dict:
    """补齐默认值并做取值校验（CLI 与测试共用同一套语义）。"""
    r = dict(RULE_DEFAULTS)
    r.update({k: v for k, v in (rule or {}).items() if k in RULE_DEFAULTS})
    if not isinstance(r["hold"], (int, float)) or r["hold"] < 1:
        raise ValueError("rule.hold 必须是 >=1 的交易日数")
    r["hold"] = int(r["hold"])
    for k in ("stop_loss", "take_profit", "trailing"):
        v = r[k]
        if v is not None and not (0 < float(v) < 1):
            raise ValueError(f"rule.{k} 必须是 (0,1) 或 None")
        r[k] = (float(v) if v is not None else None)
    if r["stop_sigma"] is not None:
        if float(r["stop_sigma"]) <= 0:
            raise ValueError("rule.stop_sigma 必须是 >0 的 σ 倍数或 None")
        r["stop_sigma"] = float(r["stop_sigma"])
    if r["trailing_mode"] not in ("fixed", "dynamic"):
        raise ValueError("rule.trailing_mode 必须是 fixed 或 dynamic")
    for k in ("stop_on_close", "trailing_profit_only", "peak_from_high"):
        r[k] = bool(r[k])
    r["ma_stop"] = (int(r["ma_stop"]) if r["ma_stop"] else None)
    r["ma_min_day"] = int(r["ma_min_day"])
    r["min_hold_day"] = int(r["min_hold_day"])
    r["ma_slope_ok"] = bool(r["ma_slope_ok"])
    return r


def top_k_by_day(scores_by_day: dict, k: int) -> dict:
    """{day: {symbol: score}} → {day: [symbol,...]}（逐日截面 top-K）。

    逐日**独立**排序：只在单日字典内比较，结构上不可能跨日混池。
    分值并列时按 symbol 升序（确定性，不依赖 dict 插入序）。
    """
    if k is None or int(k) <= 0:
        raise ValueError("k 必须为正整数")
    out: dict[str, list[str]] = {}
    for day in sorted(scores_by_day):
        sc = scores_by_day[day] or {}
        clean = [(s, float(v)) for s, v in sc.items()
                 if v is not None and np.isfinite(v)]
        clean.sort(key=lambda kv: (-kv[1], kv[0]))
        out[str(day)] = [s for s, _v in clean[:int(k)]]
    return out


def simulate_holding(path: dict, rule: dict | None = None,
                     cost_rate: float = 0.0) -> dict:
    """单标的一条持有路径 → 退出时点/价格/原因/净收益（纯函数）。

    path: {"open": [...], "high": [...], "low": [...], "close": [...],
           "ma": [...]?}，**索引 0 = 入场日（T+1）**，长度必须 > rule["hold"]。
    `ma` 为与 path 对齐的 as-of 均线（可含 NaN）。

    退出优先级（同日内）：成本止损 → 固定止盈 → 移动止盈 → 均线止损 → 到期。
    买入日（index 0）不可卖（T+1），故退出规则从 `min_hold_day` 起生效。

    **两种口径**：
    - 默认（stop_on_close=False/trailing_mode=fixed）= 理想反事实：盘中止损、
      固定比例移动止盈。用于研究"规则本身有没有信息"。
    - 生产语义（stop_on_close=True/trailing_mode=dynamic/trailing_profit_only=True/
      peak_from_high=True）= 复刻 `portfolio.rules.exit_reasons`：收盘价判止损、
      仅浮盈时启用移动止盈且线随浮盈收紧、峰值用日内 high。**要回答"实盘参数
      该不该改"，必须用这套口径**；理想口径会高估止损/止盈触发率。

    返回 {entry, exit_idx, exit_price, reason, gross_ret, net_ret, triggered}
    """
    r = normalize_rule(rule)
    o = np.asarray(path["open"], dtype="float64")
    h = np.asarray(path["high"], dtype="float64")
    l = np.asarray(path["low"], dtype="float64")
    c = np.asarray(path["close"], dtype="float64")
    hold = int(r["hold"])
    if len(c) <= hold:
        raise ValueError(f"路径长度 {len(c)} 不足 hold+1={hold + 1}")
    entry = float(o[0])
    if not np.isfinite(entry) or entry <= 0:
        raise ValueError("入场价非法")
    # 生产语义：峰值从**入场价**起、用日内 high 维护；理想口径用首日收盘。
    peak = float(entry if r["peak_from_high"] else c[0])
    first = max(1, int(r["min_hold_day"]))
    # 均线周期必须与规则一致：path 可同时带 ma10/ma20（多规则共用一条路径）。
    _ma_key = f"ma{int(r['ma_stop'])}" if r["ma_stop"] is not None else "ma"
    _ma_raw = path.get(_ma_key) if path.get(_ma_key) is not None else path.get("ma")
    ma = np.asarray(_ma_raw, dtype="float64") if _ma_raw is not None else None

    exit_idx, exit_price, reason = hold, float(c[hold]), "到期"
    # 成本止损线：σ 模式优先（k·σ_h，来自 path["sigma_h"]），缺 σ → 回退固定
    # 百分比（与生产 exit_reasons 的"风控不得因缺数据静默失效"一致）。
    _stop_frac = None
    _stop_tag = "成本止损"
    _sigma_h = path.get("sigma_h")
    if r["stop_sigma"] is not None and _sigma_h is not None:
        try:
            _sh = float(_sigma_h)
        except (TypeError, ValueError):
            _sh = float("nan")
        if np.isfinite(_sh) and _sh > 0:
            _stop_frac = float(r["stop_sigma"]) * _sh
            _stop_tag = "σ止损"
    if _stop_frac is None and r["stop_loss"] is not None:
        _stop_frac = float(r["stop_loss"])
        _stop_tag = "成本止损"
    for j in range(first, hold + 1):
        if _stop_frac is not None:
            trig = entry * (1.0 - _stop_frac)
            if r["stop_on_close"]:
                # 生产 exit_reasons：只看收盘价（不做盘中止损/跳空分支）
                if np.isfinite(c[j]) and c[j] <= trig:
                    exit_idx, exit_price, reason = j, float(c[j]), f"{_stop_tag}(收盘)"
                    break
            else:
                if o[j] <= trig:
                    exit_idx, exit_price, reason = j, float(o[j]), f"{_stop_tag}(跳空)"
                    break
                if l[j] <= trig:
                    exit_idx, exit_price, reason = j, float(trig), _stop_tag
                    break
        if r["take_profit"] is not None:
            trig = entry * (1.0 + r["take_profit"])
            if o[j] >= trig:
                exit_idx, exit_price, reason = j, float(o[j]), "止盈(跳空)"
                break
            if h[j] >= trig:
                exit_idx, exit_price, reason = j, float(trig), "止盈"
                break
        if r["trailing"] is not None:
            if r["peak_from_high"]:
                peak = max(peak, float(h[j]) if np.isfinite(h[j]) else float(c[j]))
            else:
                peak = max(peak, float(c[j]))
            if peak > 0 and np.isfinite(c[j]):
                # 生产：只在浮盈时启用；线随浮盈收紧（pnl 40% 封顶 → 最紧 60%×trailing）
                if not (r["trailing_profit_only"] and c[j] <= entry):
                    pnl = c[j] / entry - 1.0
                    if r["trailing_mode"] == "dynamic":
                        thr = max(0.05, r["trailing"]
                                  * (1.0 - min(max(pnl, 0.0), 0.4)))
                    else:
                        thr = r["trailing"]
                    if (c[j] / peak - 1.0) <= -thr:
                        exit_idx, exit_price, reason = j, float(c[j]), "移动止盈"
                        break
        if r["ma_stop"] is not None and ma is not None and j >= int(r["ma_min_day"]):
            mj = ma[j] if j < len(ma) else np.nan
            mp = ma[j - 1] if 0 <= j - 1 < len(ma) else np.nan
            if np.isfinite(mj) and np.isfinite(c[j]) and c[j] < mj:
                ok = True
                if r["ma_slope_ok"]:
                    ok = bool(np.isfinite(mp) and mj >= mp * 0.995)
                if ok:
                    exit_idx, exit_price, reason = j, float(c[j]), "均线止损"
                    break
    gross = exit_price / entry - 1.0
    return {"entry": entry, "exit_idx": int(exit_idx),
            "exit_price": float(exit_price), "reason": reason,
            "gross_ret": float(gross),
            "net_ret": float(gross - cost_rate),
            "triggered": bool(exit_idx < hold)}


def rule_panel_report(picks_by_day: dict, paths: dict, rule: dict | None = None,
                      cost_rate: float = 0.0, min_names: int = 1) -> dict:
    """逐日「等权买入 top-K + 统一退出规则」→ 组合收益序列与退出原因分布。

    picks_by_day: {day: [symbol,...]}（`top_k_by_day` 的输出）
    paths: {(day, symbol): path_dict}（缺该键 = 当日买不到/无行情 → 跳过该标的）
    min_names: 当日有效标的少于此数则整天跳过（避免单票日主导）

    返回 {rule, n_days, n_trades, n_skipped, daily_net:[[day,ret]],
          mean_net, std_net, hit_rate, avg_exit_idx, reason_mix, reason_share}
    """
    r = normalize_rule(rule)
    daily: list[list] = []
    reasons: dict[str, int] = {}
    exit_idxs: list[int] = []
    n_skip = 0
    for day in sorted(picks_by_day):
        rets = []
        day_reasons: dict[str, int] = {}
        day_exits: list[int] = []
        for sym in picks_by_day[day]:
            p = paths.get((day, sym))
            if not p:
                n_skip += 1
                continue
            try:
                sim = simulate_holding(p, r, cost_rate)
            except ValueError:
                n_skip += 1
                continue
            rets.append(sim["net_ret"])
            day_reasons[sim["reason"]] = day_reasons.get(sim["reason"], 0) + 1
            day_exits.append(sim["exit_idx"])
        if len(rets) < max(1, int(min_names)):
            continue
        daily.append([str(day), float(np.mean(rets))])
        # 只统计**进入面板**的交易日：min_names 剔除的日子不能算进 n_trades，
        # 否则会出现 n_days=0 却 n_trades>0 的自相矛盾样本量。
        for k, v in day_reasons.items():
            reasons[k] = reasons.get(k, 0) + v
        exit_idxs.extend(day_exits)
    vals = [v for _d, v in daily]
    mean, std = _mean_std(vals)
    tot = sum(reasons.values())
    den = tot or 1  # 仅用于比率为空时避免除零；n_trades 必须如实为 0
    ordered = sorted(reasons.items(), key=lambda kv: -kv[1])
    return {"rule": r, "n_days": len(daily), "n_trades": int(tot),
            "n_skipped": n_skip, "daily_net": daily,
            "mean_net": mean, "std_net": std,
            "hit_rate": (float(np.mean([v > 0 for v in vals])) if vals else None),
            "avg_exit_idx": (float(np.mean(exit_idxs)) if exit_idxs else None),
            "reason_mix": dict(ordered),
            "reason_share": {k: v / den for k, v in ordered}}


def newey_west_t(series: Sequence[float], lags: int) -> dict:
    """均值的 HAC(Newey-West) t —— 处理**重叠持有期**造成的自相关。

    为什么必须做：相邻决策日的 h=20 持有期共享大部分日历区间，逐期收益序列
    天然正自相关。此时朴素 t = mean/(std/√n) 把标准误低估，把"止损 12% 显著
    更好"变成假象。HAC 用 Bartlett 核修正。

    Var_NW = [γ0 + 2Σ_{j=1..L}(1 - j/(L+1))γ_j] / n，L = min(lags, n//2)
    （L 与 n 同阶时 Bartlett 权重不稳，故对 n//2 截断，返回里说明实际用的 L）。

    返回 {mean, se_nw, t_nw, lags_used, n, se_naive, t_naive}。
    """
    x = np.asarray([v for v in series if v is not None and np.isfinite(v)],
                   dtype="float64")
    n = x.size
    if n < 3:
        return {"mean": (float(x.mean()) if n else None), "se_nw": None,
                "t_nw": None, "lags_used": 0, "n": int(n),
                "se_naive": None, "t_naive": None}
    m = float(x.mean())
    e = x - m
    L = int(max(0, min(int(lags), n // 2)))
    # 自协方差统一用 1/(n-1)（与 _paired 的 ddof=1 同族）——这样 L=0 时
    # t_nw 与 _paired 的朴素 t 完全相等，报表里两列可直接对照。
    den = max(n - 1, 1)
    gamma0 = float(np.dot(e, e) / den)
    var = gamma0
    for j in range(1, L + 1):
        gj = float(np.dot(e[j:], e[:-j]) / den)
        var += 2.0 * (1.0 - j / (L + 1.0)) * gj
    var = var / n
    # 零方差容差（常数序列的浮点残差 ~1e-18，不能当成"有方差"）
    se_nw = float(math.sqrt(var)) if var > EPS_STD ** 2 else None
    # 朴素标准误与 HAC 同族（γ0/n，γ0 用 ddof=1）→ L=0 时 t_nw ≡ t_naive，
    # 也 ≡ _paired 的 t，"关闭修正"是连续端点而非另一套口径。
    se_naive = float(math.sqrt(gamma0 / n)) if gamma0 > EPS_STD ** 2 else None
    return {"mean": m, "se_nw": se_nw,
            "t_nw": (m / se_nw) if se_nw else None,
            "lags_used": L, "n": int(n), "se_naive": se_naive,
            "t_naive": (m / se_naive) if se_naive else None}


def _as_map(series: Sequence[Sequence]) -> dict:
    """[[day, val], ...] → {day: val}（配对对齐用）。"""
    return {str(d)[:10]: float(v) for d, v in series}


def compare_variants(base: dict, var: dict, name_base: str = "baseline",
                     name_var: str = "variant",
                     hac_lags: int | None = None) -> dict:
    """两个规则变体的同日配对比较（唯一可信的推断口径，见模块注释）。

    hac_lags: Newey-West 滞后阶数；None 时取持有期（持有期长度≈重叠度）。
    **判定用 HAC t**，朴素 t 一并返回供对照（两者差距大 = 重叠确实严重）。

    返回 {paired, nw, verdict, meaning, base_mean, var_mean, delta, n_days}。
    verdict：VAR_BETTER / VAR_WORSE / WEAK_* / SAME（|t|<1 视为无差异）。
    """
    # 方向：diff = var - base（t>0 ⇒ 变体更好）。方向写反会让整张表读反，务必保持。
    pa = _paired(var["daily_net"], base["daily_net"])
    da, db = _as_map(var["daily_net"]), _as_map(base["daily_net"])
    common = sorted(set(da) & set(db))
    series = [da[d] - db[d] for d in common]
    L = int(hac_lags if hac_lags is not None
            else ((var.get("rule") or {}).get("hold")
                  or (base.get("rule") or {}).get("hold") or 0))
    nw = newey_west_t(series, L) if series else None
    t = (nw or {}).get("t_nw")
    if t is None:
        t = pa.get("t")
    dm = pa.get("diff_mean")
    if t is None:
        verdict, meaning = "INCONCLUSIVE", "配对日期不足"
    elif t >= T_CLEAR:
        verdict, meaning = "VAR_BETTER", "变体更好（HAC t≥2，同日配对）"
    elif t <= -T_CLEAR:
        verdict, meaning = "VAR_WORSE", "变体更差（HAC t≤-2，同日配对）"
    elif abs(t) >= T_WEAK:
        verdict = "WEAK_BETTER" if t > 0 else "WEAK_WORSE"
        meaning = "弱倾向（1≤|t|<2），加样本/加天数再判"
    else:
        verdict, meaning = "SAME", "无统计差异（|t|<1）"
    return {"paired": pa, "nw": nw, "verdict": verdict, "meaning": meaning,
            "base_mean": base.get("mean_net"), "var_mean": var.get("mean_net"),
            "delta": dm, "n_days": pa.get("n"), "name_base": name_base,
            "name_var": name_var}
