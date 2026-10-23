"""T3 元标签（meta-labeling）：二级模型决定"这一笔要不要下"（2026-10-23）。

## 为什么做

一级模型已把全截面排序做到接近上限（完整口径 IC 0.17、十分位单调 1.000、多空
5.45%），但 top-K 的净 alpha 只有 +2.36%、胜率 57~66%——top-K 内部仍混着明显该
被拒的样本。二级模型的职责不是"再排一次序"，而是**对每个候选做一次下注决策**：
它的训练标签直接来自"这笔交易最终是否赚了（相对基准）"，因此优化目标与
top-K 净 alpha 同向。

## 三个必须守住的纪律（否则结论会反向）

1. **as-of 安全**：
   - 特征只用决策日 d 及之前的数据（`build_bar_features` 的滚动量在尾部对齐 d）；
   - 元标签使用 d 之后的前向收益（close[d+1+h]/open[d+1] − 1 − 成本），这也是
     唯一的未来信息；训练/评估按**决策日**分组切分（同一天几百只股票高度相关，
     不能当独立样本）。
2. **不要用一级预测概率当置信度**：生产 `prob_buy` 压缩严重（多数 ≈0.95+，几乎
   退化成常数）、`raw_score` 口径也随版本漂移（实测有的时段均值 0.50、有的时段
   −0.46）。本模块只用**池内排序位次**（`ml_score` 的池内再排序百分位）作主信号，
   外加波动率/动量/流动性/行业/轨道等上下文特征。
3. **评估口径 = 净成本后的 top-K alpha**，不是 AUC。AUC 涨而 alpha 不动是本任务
   最常见的失败模式：`evaluate_walk_forward` 同时报 AUC 与配对 t，但**结论只看
   净 alpha 的配对检验**。

成本口径与 `backtest` 段一致：双边佣金 + 印花税 + 双边滑点
（2×0.00025 + 0.0005 + 2×0.001 = 0.003，即 30bp 往返），由调用方传入。

## 数据协议的硬约束（务必先看 `research`/脚本输出）

生产 `signal` 表最早决策日 2026-07-31，20 日前向收益要到 d+21 个交易日才实现，
因此 h=20 的**可用决策日只有 ~22 天**。任何"按决策日切分 + purge h 天"的诚实
样本外协议都需要 ≥ h + min_train_days + 1 个决策日——22 天时 0 折可用。
`expanding_group_folds` 会如实返回空列表，`evaluate_walk_forward` 会返回
`n_folds=0`；此时**不能**用重叠切分凑结论（purge 不足会让训练标签与测试标签
共享同一段未来收益，指标虚高）。可行的诚实替代是把元标签窗口 h 缩短
（本模块支持任意 h），再把同一批选股的 20 日 alpha 作为次要口径报告。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# 与 config.backtest 一致：2*commission + stamp_tax + 2*slippage
DEFAULT_COST_RATE = 0.003

# 元模型特征（全部 as-of；不含任何前向信息）
CONTEXT_FEATURES = [
    "pool_rank_pct",      # 一级分在候选池（top-3K）内的再排序百分位（主信号）
    "pool_rank_topk",     # 池内名次 / K（越小越靠前，模型可学"名次靠前未必赚"）
    "score_gap_cut",      # 一级分 − 池内第 K 名分数（离入选线的距离）
    "score_std_pool",     # 池内一级分标准差（当日信号离散度）
    "vol20",              # 20 日收益波动率
    "mom5",               # 5 日动量
    "mom20",              # 20 日动量
    "dist_high20",        # 距 20 日最高收盘的距离
    "log_amount20",       # 20 日平均成交额（流动性）
    "turnover20",         # 成交额 / 流通市值（换手代理）
    "log_market_cap",     # log 流通市值
    "mkt_breadth",        # 当日全市场上涨家数占比
    "mkt_mom20",          # 当日全市场 20 日动量（等权）
    "industry_code",      # 行业（categorical）
    "profile_code",       # 轨道 main/star（categorical）
]
CATEGORICAL_FEATURES = ["industry_code", "profile_code"]


@dataclass(frozen=True)
class MetaConfig:
    """元标签/二级模型配置（默认值 = 任务书口径）。"""

    h: int = 20                       # 元标签前向窗口（交易日）
    k: int = 5                        # 目标持仓数（top-K）
    pool_size: int = 3000             # 一级初筛候选池
    cost_rate: float = DEFAULT_COST_RATE
    # 元标签口径：beat_benchmark=净收益跑赢当日同轨基准（默认，直接对齐 alpha）；
    # topk=落在当日同轨前 K 名（极不平衡，仅做对照）
    label_mode: str = "beat_benchmark"
    benchmark: str = "median"         # median|mean（beat_benchmark 口径的基准）
    purge: int | None = None          # 训练/测试标签窗口间的 purge 交易日；None=h
    min_train_days: int = 10          # 最少训练决策日数
    seed: int = 42
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 7
    min_child_samples: int = 100
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 1
    lambda_l2: float = 1.0
    valid_frac: float = 0.15          # 训练窗尾部用于早停的比例（按日切）
    early_stopping_rounds: int = 40

    def purge_days(self) -> int:
        return int(self.h if self.purge is None else self.purge)


# ---------------------------------------------------------------- 前向收益/标签

def forward_net_returns(
    bars_by_symbol: dict[str, pd.DataFrame],
    dates: list[str],
    h: int,
    cost_rate: float = DEFAULT_COST_RATE,
) -> pd.DataFrame:
    """(symbol, date) → 前向净收益（与生产标签同口径），返回长表。

    口径：决策日 d 收盘出信号 → d+1 开盘入场 → d+1+h 收盘出场：

        ret_net = close[d+1+h] / open[d+1] − 1 − cost_rate

    as-of：只用 d 之后**已实现**的 bar；窗口不完整（含停牌缺 bar）→ NaN。
    停牌/除权防护与 `aiq.ml.labels` 一致：|ret|>100% 视为污染 → NaN；
    d+1 相对 d 收盘的跳空 > 21%（除权/污染）→ NaN。
    """
    h = int(h)
    if h < 1:
        raise ValueError("h 必须 ≥ 1")
    want = {str(d) for d in dates}
    rows: list[dict] = []
    for sym, b in bars_by_symbol.items():
        if b is None or b.empty or "close" not in b.columns or "open" not in b.columns:
            continue
        bb = b[["trade_date", "open", "close"]].copy()
        bb["trade_date"] = pd.to_datetime(bb["trade_date"])
        bb = bb.sort_values("trade_date").reset_index(drop=True)
        dts = bb["trade_date"].dt.strftime("%Y-%m-%d").to_numpy()
        op = pd.to_numeric(bb["open"], errors="coerce").to_numpy(dtype=float)
        cl = pd.to_numeric(bb["close"], errors="coerce").to_numpy(dtype=float)
        n = len(bb)
        for i, ds in enumerate(dts):
            if ds not in want:
                continue
            j = i + 1
            x = j + h
            if x >= n:
                continue
            c0, o1, c1 = cl[i], op[j], cl[x]
            if not (np.isfinite(c0) and np.isfinite(o1) and np.isfinite(c1)) \
                    or c0 <= 0 or o1 <= 0:
                continue
            gap = o1 / c0 - 1.0
            ret = c1 / o1 - 1.0
            if abs(gap) > 0.21 or abs(ret) > 1.0:
                continue
            rows.append({"symbol": str(sym), "date": ds,
                         "ret_net": float(ret - cost_rate),
                         "ret_gross": float(ret)})
    return pd.DataFrame(rows, columns=["symbol", "date", "ret_net", "ret_gross"])


def make_meta_labels(
    df: pd.DataFrame,
    h: int = 20,
    k: int = 5,
    label_mode: str = "beat_benchmark",
    benchmark: str = "median",
    group_cols: tuple[str, ...] = ("date", "profile"),
) -> pd.DataFrame:
    """给候选样本打元标签 `y_meta`（0/1）。

    - `beat_benchmark`（默认）：`ret_net > 当日同轨全部已评分股票的基准`
      （median 默认；与"top-K 相对基准的 alpha"同向，正例率 ~50%，适合训练）。
    - `topk`：`ret_net` 落在当日同轨前 K 名（任务书的字面口径；正例率 ≈ K/n，
      极端不平衡，仅作对照，需要更多决策日才有统计意义）。

    前置列：`ret_net`（前向净收益）、`bench_net`（当日同轨基准净收益）。
    `topk` 口径下若组内样本 < k 则该组标签全 0（并记 `y_meta_valid=False`）。
    """
    out = df.copy()
    if "ret_net" not in out.columns:
        raise ValueError("需要 ret_net 列（先调用 forward_net_returns）")
    grp = out.groupby(list(group_cols), dropna=False)
    if label_mode == "beat_benchmark":
        bench = (out["bench_net"] if "bench_net" in out.columns
                 else grp["ret_net"].transform("median"))
        out["y_meta"] = (out["ret_net"] > bench).astype(int)
        out["y_meta_valid"] = out["ret_net"].notna() & bench.notna()
    elif label_mode == "topk":
        rank = grp["ret_net"].rank(ascending=False, method="first")
        size = grp["ret_net"].transform("count")
        out["y_meta"] = ((rank <= k) & (size >= k)).astype(int)
        out["y_meta_valid"] = out["ret_net"].notna()
    else:
        raise ValueError(f"未知 label_mode: {label_mode}")
    out.loc[~out["y_meta_valid"].fillna(False), "y_meta"] = np.nan
    return out


# ---------------------------------------------------------------- as-of 特征

def build_bar_features(
    bars_by_symbol: dict[str, pd.DataFrame],
    industry_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """逐股 as-of 技术特征长表（symbol, date, ...）；所有滚动量右对齐到 date。

    只用 `trade_date ≤ date` 的 bar —— 调用方把决策日的行 merge 出来即天然 as-of。
    """
    parts = []
    for sym, b in bars_by_symbol.items():
        if b is None or b.empty or "close" not in b.columns or len(b) < 21:
            continue
        cols = ["trade_date", "close"] + (["amount"] if "amount" in b.columns else [])
        bb = b[cols].copy()
        bb["trade_date"] = pd.to_datetime(bb["trade_date"])
        bb = bb.sort_values("trade_date").reset_index(drop=True)
        c = pd.to_numeric(bb["close"], errors="coerce").astype(float)
        ret = c.pct_change()
        f = pd.DataFrame({
            "symbol": str(sym),
            "date": bb["trade_date"].dt.strftime("%Y-%m-%d"),
            "close": c,
            "ret1": ret,
            "vol20": ret.rolling(20).std(),
            "mom5": c.pct_change(5),
            "mom20": c.pct_change(20),
            "high20": c.rolling(20).max(),
        })
        f["dist_high20"] = c / f["high20"] - 1.0
        if "amount" in bb.columns:
            amt = pd.to_numeric(bb["amount"], errors="coerce").astype(float)
            f["amount20"] = amt.rolling(20).mean()
        parts.append(f)
    if not parts:
        return pd.DataFrame(columns=["symbol", "date"])
    out = pd.concat(parts, ignore_index=True)
    if industry_map:
        out["industry"] = out["symbol"].map(industry_map).fillna("未知")
    return out


def add_market_context(feats: pd.DataFrame) -> pd.DataFrame:
    """附加大盘上下文（当日截面聚合，as-of）：breadth / 等权 20 日动量。"""
    out = feats.copy()
    g = out.groupby("date")
    out["mkt_breadth"] = g["ret1"].transform(lambda s: float((s > 0).mean()))
    out["mkt_mom20"] = g["mom20"].transform("mean")
    return out


def build_candidate_table(
    signals: pd.DataFrame,
    feats: pd.DataFrame,
    rets: pd.DataFrame,
    *,
    pool_size: int = 3000,
    k_by_profile: dict[str, int] | None = None,
    profile_col: str = "profile",
    rets_alt: pd.DataFrame | None = None,
    alt_col: str = "ret20_net",
) -> pd.DataFrame:
    """把 (决策日, 轨道, 股票) 组装成候选表：一级分 + as-of 特征 + 前向收益 + 池内位次。

    `signals` 需含 date/symbol/score/profile（score=一级分，生产 ml_score 即池内
    百分位，单调可排序即可）。返回按 (date, profile) 分组的候选表，附加：

    - `pool_rank_pct`：一级分在**候选池**内的再排序百分位（1=最高）
    - `pool_rank_topk`：池内名次 / K
    - `score_gap_cut`：一级分 − 池内第 K 名分数
    - `score_std_pool`：池内一级分标准差
    - `bench_net`：当日同轨**全部已评分股票**的前向净收益基准（median）
    - `univ_net_mean`：当日同轨全部已评分股票的净收益均值（alpha 基准）

    `rets_alt`（可选）：另一口径（如 h=20）的前向收益表 → 追加 `alt_col` 与
    `univ_net_alt_mean` 两列，供"短窗口元模型、20 日 alpha"的次要口径评估。
    """
    k_by_profile = k_by_profile or {}
    sig = signals.copy()
    sig["date"] = sig["date"].astype(str)
    sig["symbol"] = sig["symbol"].astype(str)
    if profile_col not in sig.columns:
        sig[profile_col] = "main"
    sig = sig.dropna(subset=["score"]) if "score" in sig.columns else sig
    sig = sig.sort_values(["date", profile_col, "score"], ascending=[True, True, False])

    _ret_index = {}
    for d, g in rets.groupby("date", sort=False):
        _ret_index[str(d)] = g.set_index("symbol")["ret_net"]
    _alt_index = {}
    if rets_alt is not None and not rets_alt.empty:
        for d, g in rets_alt.groupby("date", sort=False):
            _alt_index[str(d)] = g.set_index("symbol")[alt_col if alt_col in g.columns
                                                       else "ret_net"]

    parts = []
    for (d, prof), g in sig.groupby(["date", profile_col], sort=False):
        g = g.drop_duplicates("symbol").reset_index(drop=True)
        k = int(k_by_profile.get(str(prof), 5))
        univ = _ret_index.get(str(d))
        univ_net = g["symbol"].map(univ) if univ is not None else pd.Series(np.nan)
        bench = float(np.nanmedian(univ_net)) if univ is not None else np.nan
        univ_mean = float(np.nanmean(univ_net)) if univ is not None else np.nan
        univ_alt = _alt_index.get(str(d))
        univ_alt_net = (g["symbol"].map(univ_alt) if univ_alt is not None
                        else pd.Series(np.nan))
        univ_alt_mean = (float(np.nanmean(univ_alt_net)) if univ_alt is not None
                         else np.nan)
        pool = g.head(int(pool_size)).copy()
        if pool.empty:
            continue
        pool["pool_rank_pct"] = pool["score"].rank(pct=True, method="average").to_numpy()
        pool["pool_rank_topk"] = (
            np.arange(1, len(pool) + 1) / max(k, 1)).astype(float)
        cut_score = float(pool["score"].iloc[min(k, len(pool)) - 1])
        pool["score_gap_cut"] = pool["score"].astype(float) - cut_score
        pool["score_std_pool"] = float(pool["score"].std(ddof=0) or 0.0)
        pool["bench_net"] = bench
        pool["univ_net_mean"] = univ_mean
        pool["univ_net_alt_mean"] = univ_alt_mean
        pool["k_profile"] = k
        parts.append(pool)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out = out.merge(feats, on=["symbol", "date"], how="left", suffixes=("", "_f"))
    out = out.merge(rets, on=["symbol", "date"], how="left")
    if rets_alt is not None and not rets_alt.empty:
        _a = rets_alt[["symbol", "date", alt_col if alt_col in rets_alt.columns
                       else "ret_net"]].rename(
            columns={alt_col if alt_col in rets_alt.columns else "ret_net": alt_col})
        out = out.merge(_a, on=["symbol", "date"], how="left")
    # 轨道/行业编码（稳定编码：按排序后的名字）
    out["profile_code"] = pd.Categorical(out[profile_col]).codes.astype(float)
    if "industry" in out.columns:
        ind_sorted = sorted(out["industry"].dropna().astype(str).unique())
        codes = {n: i for i, n in enumerate(ind_sorted)}
        out["industry_code"] = out["industry"].astype(str).map(codes).astype(float)
    else:
        out["industry_code"] = np.nan
    return out


def add_valuation_features(
    cand: pd.DataFrame,
    valuation: pd.DataFrame,
    *,
    tol_days: int = 10,
) -> pd.DataFrame:
    """as-of 合并逐日估值（市值/换手），只用 trade_date ≤ 决策日 的最近一条。"""
    if valuation is None or valuation.empty or cand.empty:
        out = cand.copy()
        out["turnover20"] = np.nan
        out["log_market_cap"] = np.nan
        return out
    left = cand[["symbol", "date"]].copy()
    left["date"] = pd.to_datetime(left["date"])
    left = left.reset_index().sort_values("date")
    right = valuation.copy()
    if "date" not in right.columns and "trade_date" in right.columns:
        right = right.rename(columns={"trade_date": "date"})
    right = right[["symbol", "date", "turnover_rate", "market_cap"]].copy()
    right["symbol"] = right["symbol"].astype(str)
    right["date"] = pd.to_datetime(right["date"])
    right = right.dropna(subset=["date"]).sort_values("date")
    merged = pd.merge_asof(left, right, on="date", by="symbol",
                           direction="backward", tolerance=pd.Timedelta(days=tol_days))
    merged = merged.set_index("index")
    out = cand.copy()
    out["turnover_rate_v"] = merged["turnover_rate"].reindex(out.index).to_numpy()
    out["market_cap_v"] = merged["market_cap"].reindex(out.index).to_numpy()
    amt = out.get("amount20", pd.Series(np.nan, index=out.index)).astype(float)
    cap = pd.to_numeric(out["market_cap_v"], errors="coerce").astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["turnover20"] = np.where(cap > 0, amt / cap, np.nan)
    out["log_market_cap"] = np.log(cap.where(cap > 0))
    if "amount20" in out.columns:
        out["log_amount20"] = np.log(out["amount20"].clip(lower=1e-9))
    return out


# ---------------------------------------------------------------- 切分/训练/选择

def expanding_group_folds(
    dates: list[str],
    h: int,
    *,
    min_train_days: int = 10,
    purge: int | None = None,
) -> list[tuple[list[str], str]]:
    """按**决策日**分组的扩窗切分：测试日 i 的训练集 = 标签窗口在 i 之前结束的日子。

    纪律（同一天几百只股票高度相关 + 20 日前向标签跨日重叠）：
    - 同一天的样本必须整体进出（group split）；
    - 训练日 j 的标签窗口 [j+1, j+1+h] 必须整体早于测试日 i 的窗口 [i+1, ...]，
      即 j ≤ i − h − 1；`purge` 是额外的隔离天数（默认 h）。
    结果为空列表是**合法返回**（决策日太少时诚实协议下无折可用）。
    """
    d = sorted(str(x) for x in dates)
    p = int(h if purge is None else purge)
    folds = []
    for i, test_day in enumerate(d):
        train = d[:max(i - p, 0)]
        if len(train) < int(min_train_days):
            continue
        folds.append((train, test_day))
    return folds


def fit_meta_model(
    train: pd.DataFrame,
    cfg: MetaConfig,
    *,
    feature_cols: list[str] | None = None,
    categorical: list[str] | None = None,
) -> object:
    """训练二级二分类 LightGBM（小样本浅模型；无早停，固定树数，参数可复现）。

    训练窗尾部按**日**切出 `valid_frac` 做早停，避免用测试日。
    """
    import lightgbm as lgb

    feats = list(feature_cols or CONTEXT_FEATURES)
    cats = list(categorical if categorical is not None else CATEGORICAL_FEATURES)
    feats = [c for c in feats if c in train.columns]
    cats = [c for c in cats if c in feats]
    data = train.dropna(subset=["y_meta"]).copy()
    if data.empty:
        raise ValueError("训练集为空（y_meta 全 NaN）")
    train_days = sorted(data["date"].astype(str).unique())
    n_valid = max(int(round(len(train_days) * float(cfg.valid_frac))), 1) \
        if len(train_days) > 3 else 0
    valid_days = train_days[-n_valid:] if n_valid else []
    fit_df = data[~data["date"].astype(str).isin(valid_days)] if valid_days else data
    val_df = data[data["date"].astype(str).isin(valid_days)] if valid_days else None

    x = fit_df[feats].copy()
    for c in cats:
        x[c] = pd.Categorical(x[c].astype(float))
    params = dict(
        objective="binary", n_estimators=int(cfg.n_estimators),
        learning_rate=float(cfg.learning_rate), num_leaves=int(cfg.num_leaves),
        min_child_samples=int(cfg.min_child_samples),
        feature_fraction=float(cfg.feature_fraction),
        bagging_fraction=float(cfg.bagging_fraction),
        bagging_freq=int(cfg.bagging_freq), lambda_l2=float(cfg.lambda_l2),
        seed=int(cfg.seed), verbose=-1,
        metric="auc", first_metric_only=True,
    )
    model = lgb.LGBMClassifier(**params)
    y = fit_df["y_meta"].astype(int).to_numpy()
    if (not valid_days) or val_df is None or len(val_df) < 50 \
            or val_df["y_meta"].nunique() < 2:
        model.set_params(n_estimators=int(cfg.n_estimators))
        model.fit(x, y, categorical_feature=cats)
    else:
        xv = val_df[feats].copy()
        for c in cats:
            xv[c] = pd.Categorical(xv[c].astype(float))
        model.fit(x, y, eval_set=[(xv, val_df["y_meta"].astype(int).to_numpy())],
                  categorical_feature=cats,
                  callbacks=[lgb.early_stopping(int(cfg.early_stopping_rounds),
                                                verbose=False)])
    model.meta_features_ = feats          # noqa: SLF001 - 供推理侧复用同列序
    model.meta_categorical_ = cats        # noqa: SLF001
    return model


def predict_meta(model, df: pd.DataFrame) -> np.ndarray:
    """二级通过概率（列序/类别对齐训练）。"""
    feats = getattr(model, "meta_features_", CONTEXT_FEATURES)
    cats = getattr(model, "meta_categorical_", CATEGORICAL_FEATURES)
    x = df.reindex(columns=feats).copy()
    for c in cats:
        if c in x.columns:
            x[c] = pd.Categorical(x[c].astype(float))
    return np.asarray(model.predict_proba(x)[:, 1], dtype=float)


def select_top_k(
    pool: pd.DataFrame,
    k: int,
    *,
    score_col: str = "prob",
    tie_cols: tuple[str, ...] = ("score", "symbol"),
) -> pd.DataFrame:
    """从候选池选 top-K：按 `score_col` 降序，平局用 tie_cols 稳定排序（可复现）。"""
    cols = [score_col] + [c for c in tie_cols if c in pool.columns and c != score_col]
    asc = [False] + [False if c != "symbol" else True for c in cols[1:]]
    return pool.sort_values(cols, ascending=asc, kind="mergesort").head(int(k))


def group_alpha(selected: pd.DataFrame, universe_net_mean: float,
                cost_rate: float = DEFAULT_COST_RATE) -> dict:
    """单组（决策日 × 轨道）的净/毛 alpha 与命中率。

    alpha = 选中股票的平均**净**收益 − 同日同轨全部已评分股票的净收益均值。
    （成本已在 `ret_net` 中扣除；基准同样用净收益均值，保持可比。）
    """
    r = pd.to_numeric(selected["ret_net"], errors="coerce").dropna()
    if r.empty or not np.isfinite(universe_net_mean):
        return {"n": 0, "alpha_net": np.nan, "alpha_gross": np.nan,
                "hit_rate": np.nan}
    gross = pd.to_numeric(selected["ret_gross"], errors="coerce").dropna()
    return {
        "n": int(len(r)),
        "alpha_net": float(r.mean() - universe_net_mean),
        "alpha_gross": float(gross.mean() - universe_net_mean),
        "hit_rate": float((r > 0).mean()),
    }


def paired_compare(base: pd.Series, meta: pd.Series) -> dict:
    """配对比较（同一批决策日/轨道）：均值差、配对 t、p、胜率变化、样本数。

    判据：`t > 0` 且 `p < 0.05` 才叫"二级模型有用"；只看均值差不算。
    """
    from scipy import stats

    df = pd.DataFrame({"base": base, "meta": meta}).dropna()
    n = len(df)
    if n < 2:
        return {"n": n, "mean_base": np.nan, "mean_meta": np.nan,
                "delta": np.nan, "t": np.nan, "p": np.nan,
                "win_base": np.nan, "win_meta": np.nan}
    diff = df["meta"] - df["base"]
    t, p = stats.ttest_rel(df["meta"], df["base"])
    return {
        "n": int(n),
        "mean_base": float(df["base"].mean()),
        "mean_meta": float(df["meta"].mean()),
        "delta": float(diff.mean()),
        "t": float(t),
        "p": float(p),
        "win_base": float((df["base"] > 0).mean()),
        "win_meta": float((df["meta"] > 0).mean()),
    }


def evaluate_walk_forward(
    dataset: pd.DataFrame,
    cfg: MetaConfig,
    *,
    k_by_profile: dict[str, int] | None = None,
    random_control: bool = True,
    random_trials: int = 20,
    alt_col: str | None = None,
    alt_univ_col: str | None = None,
) -> dict:
    """扩窗走前评估：每个测试决策日训练二级模型 → 选 top-K → 与一级 top-K 配对。

    返回 {folds, n_groups, baseline, meta, random, auc_mean, auc_days,
    delta_detail(逐组 DataFrame)}。`folds==0` 表示诚实协议下无可用折（数据不足）。

    `alt_col`/`alt_univ_col`：可选第二口径前向收益（如短窗口元模型下的 20 日
    alpha）；给出时额外返回 {"base_alt", "meta_alt", "random_alt"} 的配对比较。
    """
    k_by_profile = k_by_profile or {}
    dates = sorted(dataset["date"].astype(str).unique())
    folds = expanding_group_folds(dates, cfg.h, min_train_days=cfg.min_train_days,
                                  purge=cfg.purge_days())
    detail_rows = []
    aucs = []
    rng = np.random.default_rng(cfg.seed)
    for train_days, test_day in folds:
        train = dataset[dataset["date"].astype(str).isin(train_days)]
        test = dataset[dataset["date"].astype(str) == test_day]
        if test.empty or train.empty or test["y_meta"].notna().sum() < 10:
            continue
        model = fit_meta_model(train, cfg)
        test = test.copy()
        test["prob"] = predict_meta(model, test)
        # 二级模型在测试日的 AUC（仅诊断，不作结论）
        lab = test.dropna(subset=["y_meta"])
        if lab["y_meta"].nunique() > 1:
            from sklearn.metrics import roc_auc_score
            aucs.append(float(roc_auc_score(lab["y_meta"].astype(int),
                                            lab["prob"])))
        for (d, prof), g in test.groupby(["date", "profile"], sort=False):
            g = g.dropna(subset=["ret_net"])
            if len(g) < 20:
                continue
            k = int(k_by_profile.get(str(prof), cfg.k))
            universe_net_mean = float(g["univ_net_mean"].iloc[0])
            base_sel = select_top_k(g, k, score_col="score")
            meta_sel = select_top_k(g, k, score_col="prob")
            base = group_alpha(base_sel, universe_net_mean, cfg.cost_rate)
            meta = group_alpha(meta_sel, universe_net_mean, cfg.cost_rate)
            # 随机对照：池内随机取 K（同一天同一池）
            rand_alpha = []
            for _ in range(int(random_trials)):
                idx = rng.choice(g.index.to_numpy(), size=min(k, len(g)),
                                 replace=False)
                rand_alpha.append(
                    group_alpha(g.loc[idx], universe_net_mean, cfg.cost_rate)["alpha_net"])
            row = {
                "date": str(d), "profile": str(prof), "k": k,
                "alpha_base": base["alpha_net"], "alpha_meta": meta["alpha_net"],
                "hit_base": base["hit_rate"], "hit_meta": meta["hit_rate"],
                "overlap": float(len(set(base_sel["symbol"]) & set(meta_sel["symbol"]))
                                 / max(len(base_sel), 1)),
                "alpha_random": float(np.nanmean(rand_alpha)),
                "auc": aucs[-1] if aucs else np.nan,
            }
            if alt_col and alt_col in g.columns and alt_univ_col in g.columns:
                alt_mean = float(g[alt_univ_col].iloc[0])
                row["alpha_base_alt"] = group_alpha(
                    base_sel.dropna(subset=[alt_col]), alt_mean, cfg.cost_rate)["alpha_net"]
                row["alpha_meta_alt"] = group_alpha(
                    meta_sel.dropna(subset=[alt_col]), alt_mean, cfg.cost_rate)["alpha_net"]
                row["alpha_random_alt"] = float(np.nanmean([
                    group_alpha(g.loc[idx].dropna(subset=[alt_col]), alt_mean,
                                cfg.cost_rate)["alpha_net"] for idx in
                    [rng.choice(g.index.to_numpy(), size=min(k, len(g)), replace=False)
                     for _ in range(int(random_trials))]]))
            detail_rows.append(row)
    detail = pd.DataFrame(detail_rows)
    out = {
        "h": cfg.h, "label_mode": cfg.label_mode, "folds": len(folds),
        "n_groups": len(detail),
        "auc_mean": float(np.mean(aucs)) if aucs else None,
        "auc_days": len(aucs),
        "baseline": {}, "meta": {}, "random": {}, "delta_detail": detail,
        "selector_agreement": (float(detail["overlap"].mean())
                               if not detail.empty else None),
    }
    if detail.empty:
        return out
    out["baseline"] = paired_compare(detail["alpha_base"], detail["alpha_base"])
    out["meta"] = paired_compare(detail["alpha_base"], detail["alpha_meta"])
    out["random"] = paired_compare(detail["alpha_base"], detail["alpha_random"])
    out["hit_base"] = float(detail["hit_base"].mean())
    out["hit_meta"] = float(detail["hit_meta"].mean())
    for tag, col in (("_alt", "alpha_base_alt"), ("meta_alt", "alpha_meta_alt"),
                     ("random_alt", "alpha_random_alt")):
        if f"{col}" in detail.columns:
            key = "base_alt" if tag == "_alt" else tag
            out[key] = paired_compare(detail["alpha_base_alt"], detail[col])
    return out


# ---------------------------------------------------------------- 组合接口（推理侧）

def combine_meta_with_primary(
    candidates: pd.DataFrame,
    model,
    *,
    k: int = 5,
    pool_size: int = 3000,
    score_col: str = "score",
) -> pd.DataFrame:
    """生产组合：一级初筛 top-`pool_size` → 二级通过概率 → 取 top-`k`。

    与 `evaluate_walk_forward` 内的选择逻辑逐字一致（评估=部署同一实现），
    返回选中行（附加 `prob` 列，按通过概率降序；**保留原索引**，便于调用方
    与候选表按 index 对齐做"选中 vs 未选中"比较）。
    """
    pool = candidates.sort_values(score_col, ascending=False, kind="mergesort") \
        .head(int(pool_size)).copy()
    pool["prob"] = predict_meta(model, pool)
    return select_top_k(pool, k, score_col="prob")
