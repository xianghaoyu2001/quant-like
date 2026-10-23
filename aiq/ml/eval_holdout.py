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
EPS_STD = 1e-12


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------

def _frame(pred: Sequence[float], target: Sequence[float],
           dates: Sequence) -> pd.DataFrame:
    """对齐成 (p, y, d) 三列，去 NaN/inf，日期规范化为 YYYY-MM-DD 字符串。"""
    p = pd.Series(np.asarray(pred, dtype="float64"))
    y = pd.Series(np.asarray(target, dtype="float64"))
    d = pd.Series([str(x)[:10] for x in dates])
    if not (len(p) == len(y) == len(d)):
        raise ValueError("pred/target/dates 长度不一致: %d/%d/%d"
                         % (len(p), len(y), len(d)))
    df = pd.DataFrame({"p": p, "y": y, "d": d})
    return df.replace([np.inf, -np.inf], np.nan).dropna()


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman 秩相关（average rank + Pearson），常数序列返回 None。"""
    if len(a) < 3:
        return None
    ra = pd.Series(a, dtype="float64").rank()
    rb = pd.Series(b, dtype="float64").rank()
    if ra.std(ddof=0) < EPS_STD or rb.std(ddof=0) < EPS_STD:
        return None
    return float(np.corrcoef(ra.to_numpy(), rb.to_numpy())[0, 1])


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
    df = _frame(pred, target, dates)
    rows: list[tuple[str, float, float]] = []   # (date, topk_mean, alpha)
    used = 0
    for d, g in df.groupby("d", sort=True):
        if len(g) < max(min_n, k if k > 0 else 1):
            continue
        kk = len(g) if k <= 0 else min(k, len(g))
        y = g["y"].to_numpy()
        order = np.argsort(-g["p"].to_numpy(), kind="stable")
        top = float(np.mean(y[order[:kk]]))
        med = float(np.median(y))
        rows.append((str(d), top, top - med))
        used += 1
    tops = [r[1] for r in rows]
    alphas = [r[2] for r in rows]
    meds = [t - a for t, a in zip(tops, alphas)]     # 当日全截面中位收益
    a_mean, a_std = _mean_std(alphas)
    t_mean, _ = _mean_std(tops)
    m_mean, _ = _mean_std(meds)
    se = (a_std / math.sqrt(len(alphas))) if (a_std and len(alphas) > 1) else None
    return {"k": k, "n_days": used,
            "topk_mean_ret": t_mean, "median_ret_mean": m_mean,
            "alpha_mean": a_mean, "alpha_std": a_std,
            "alpha_se": se,
            "alpha_t": (a_mean / se) if (a_mean is not None and se and se > 0)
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
              oos_from: str | None = None) -> dict:
    """样本外检查：模型训练截止日必须**早于**评估窗口起点。

    这是整套评估的第一道闸门——生产两轨模型 `train_end_date` 都等于数据末日
    （全窗回灌 `refit_full: true`），因此任何历史窗口对它们都是**样本内**，
    数字只能用于"相对比较"不能用于"绝对能力"判断。
    """
    es = str(eval_start)[:10]
    per: dict[str, dict] = {}
    for m, te in (train_end_by_model or {}).items():
        te_s = str(te)[:10] if te else ""
        if not te_s:
            per[m] = {"train_end": None, "status": "UNKNOWN"}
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
            "per_model": per, "worst_status": worst,
            "oos_ok": bool(oos_ok),
            "message": {
                "OOS": "两模型训练截止日均早于评估窗口 → 样本外",
                "BOUNDARY": "有模型训练截止日等于窗口起点 → 边界污染",
                "IN_SAMPLE": "⚠ 有模型训练截止日晚于/等于窗口起点 → **样本内**，"
                             "数字只可用于相对比较",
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
    if n < 3:
        return {"n": n, "diff_mean": mean, "se": None, "t": None}
    if std is None or std <= EPS_STD:
        t = 0.0 if abs(mean or 0.0) < 1e-15 else math.copysign(math.inf, mean)
        return {"n": n, "diff_mean": mean, "se": 0.0, "t": t}
    se = std / math.sqrt(n)
    return {"n": n, "diff_mean": mean, "se": se,
            "t": (mean / se) if se > 0 else None}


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
    if (rep_a.get("missing_cols") or {}).get("n_missing", 0) or \
            (rep_b.get("missing_cols") or {}).get("n_missing", 0):
        reasons.append("有模型缺列 → 指标是下界，胜负判定无效")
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

    t = pa.get("t")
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
            "primary": {"a": na, "b": nb},
            "secondary": {"icir_a": icir_a, "icir_b": icir_b}}
