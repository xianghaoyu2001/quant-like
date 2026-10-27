"""标签生成（searchsorted 批量实现，支持全市场大数据量）。

ret_fwd = close_{t+1+h} / open_{t+1} - 1 - cost_rate
（信号 T 收盘产生 → T+1 开盘入场，持有 h 个交易日 → T+1+h 收盘出场，
与回测/实盘成交时序一致，可扣双边交易成本，Codex P1 修复）。
注意：标签天然使用未来数据，但只用于训练目标；特征计算严格只用 <=T 数据，
两者在管线中彻底解耦，标签列绝不进入特征。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def forward_returns(bars_by_symbol: dict[str, pd.DataFrame], h: int,
                    cost_rate: float = 0.0,
                    max_abs_ret: float | None = None
                    ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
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
            # 2026-10-26 审计 P1-2：入场日可交易性——旧实现不检查 suspend/volume，
            # 合成入场日停牌、volume=0 时仍会得到有效 0 收益标签（把不可买样本当正常样本学）。
            if 'volume' in bb.columns:
                _vols = pd.to_numeric(bb['volume'], errors='coerce').to_numpy(dtype=float)
                ok = ok & (_vols[1: n - h] > 0)
            # P（2026-08-09 标签防护）：|前向收益|>100% 置 NaN——污染行
            # （指数覆盖/错误价格，|ret|>21% 的清洗漏网）会产生 ±30000% 假
            # 标签，LambdaRank 组内排名被极端值扭曲（训练退化）。清洗层 + 此处
            # 双保险：20cm 板 5 日最大真实收益 ~±85%（(1.2)^5-1），100% 安全。
            # 2026-10-26 审计 P1-2 修复：旧实现 |r| <= 1.0 按未来收益硬删样本，
            # 会删掉真实大涨（如每天平滑 +4%、20 日合计 +127.88% 的合法序列）。
            # 原注释称 20cm 板 5 日最大 +-85% 故 100% 安全，但配置是 h=20
            # （1.1^20-1=572%、1.2^20-1=3738%），该阈值前提不成立。
            # 现：gap/hold_jump 两道过滤已按路径覆盖除权与污染；这里的绝对护栏
            # 只用于拦截数据损坏造成的不可能数值（如 +-30000%），并按 h 放大。
            # 2026-10-26：上限可覆盖（ml.label_max_abs_ret）。
            # 缺省 0/None = 用 h 自适应公式；显式给值（如 1.0）用于 A/B 验证
            # "保留极端收益样本是否伤害 rank IC"——实测取消 1.0 上限后训练行数
            # +10%、cv.ic 从 0.1463 掉到 0.1351，怀疑极端样本侵蚀中段排序。
            _cap = float(max_abs_ret) if (max_abs_ret and float(max_abs_ret) > 0) else 0.0
            _max_ret = (_cap if _cap > 0
                        else float((1.25 ** max(1, int(h))) - 1.0) * 2.0)
            ok = ok & (np.abs(r) <= _max_ret)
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


MEDIAN_GROUP_MIN_SIZE = 5

# ---------------------------------------------------------------------------
# 板块分组（2026-10-27 t2 审计 B7）
# ---------------------------------------------------------------------------
# 背景：2026-10-26 起训练池改为**全 A 股**（train_boards=[]），同一个
# f_industry_code 组里混着 20cm（688/689 科创、300/301/302 创业）与 10cm
# 主板股票。label_industry_neutral 的 (date, industry) 去均值/二值化会把两类
# 波动制度混在同一个均值里：主板样本的标签被同组 20cm 股票的行业均值污染。
# 修法（默认关闭，逐字节保持旧行为）：label_board_neutral=true 时把分组键升级为
# (date, board, industry)，board 由 symbol 前缀静态映射 main/star/gem
# （无未来信息，与 make_labels 的 board 列分区一致）。
_BOARD_LABELS = ("main", "star", "gem")


def board_values(symbols) -> np.ndarray:
    """symbol 序列 → 板块标签（"main"/"star"/"gem"）；静态前缀映射，无未来信息。

    688/689→star（科创板，20cm）；300/301/302→gem（创业板，20cm）；其余→main
    （主板，10cm）。非法/空值归 main（与 make_labels 的 board 列 main 兜底一致）。
    """
    s = pd.Series(np.asarray(symbols, dtype=object)).astype(str)
    out = np.full(len(s), "main", dtype=object)
    try:
        out[s.str.startswith(("688", "689")).to_numpy()] = "star"
        out[s.str.startswith(("300", "301", "302")).to_numpy()] = "gem"
    except Exception as _e:  # noqa: BLE001
        logger.warning("板块分组计算失败（全部归 main）: %s", _e)
    return out


def binary_median_label(
    df: pd.DataFrame,
    target_col: str = "ret_fwd_ind_neutral",
    industry_col: str = "f_industry_code",
    min_group_size: int = MEDIAN_GROUP_MIN_SIZE,
    board_neutral: bool = False,
) -> tuple[np.ndarray, pd.Series, dict]:
    """把连续目标按 **(日期, 行业) 组内中位数** 二值化（P0-1 修复的唯一实现点）。

    为什么不能只用 date 分组（旧实现 `groupby("date")[target].transform("median")`）：
    target_col 若是**已按 (date, industry) 去均值**的 `ret_fwd_ind_neutral`，则组内
    残差方差 Var=(1-1/n)σ² 随行业样本数 n 单调上升——n=1 时残差恒等于 0，而全市场
    阈值均值实测 -0.00313（负）。于是 `0 > 全市场中位数` 对小行业恒成立，正例率随
    行业规模崩塌：n=1→97.6%、n=2→60.1%、n=3-4→57.2%、n=5-9→54.6%、n≥50→48.0%
    （docs/audit_20261022/C_ml.md §P0-1，4,165,786 行实测）。后果是用"该行业历史正
    例率"这一个标量预测标签就有 AUC=0.5352，与整个模型对 y_buy 的 AUC(0.526~0.536)
    同量级——模型学的是"标签的行业类别先验 + 行业规模"，恰好绕过选股配额的
    `max_per_industry_topk=2`。

    修法（与审计 §P0-1 修复方案 1+2 一致）：
    1. 分组键改为 `["date", "f_industry_code"]`（列存在时）——行业内正例率 ≤50%、
       行业先验 AUC ≡ 0.5，行业规模不再单调决定标签；
    2. 组内样本数 < `min_group_size` 时**回退该日全市场中位数**：否则 n=1 的行业
       median == 自身值，严格 `>` 恒 False → 该行业样本全负例（把 97.6% 的正例
       偏置换成了 0% 的负例偏置，同样是规模偏差）。回退后小行业与全市场比较，
       与"组太小无法做行业内比较"这一语义一致。
    3. train/valid/test 必须调用**同一个函数**（同一套分组口径），阈值在各段内按
       当日截面统计——标签定义是"相对当日同行业（或全市场）中位数"，不是跨段学习
       出来的参数，因此不存在用 valid/test 拟合阈值的问题。

    向量化：一次哈希分组 + `transform`，不做逐组 Python 循环（训练集 ~400 万行，
    实测 100 万行 0.15s）；NaN 行业码/NaN 目标按"未知组"处理，最终落入日度中位数
    回退（NaN 目标 → 标签 0，与旧实现 `NaN > median == False` 一致）。

    board_neutral: bool = False
        2026-10-27（t2 审计 B7）：true 时分组键升级为 (date, board, industry)
        —— 拆开 20cm（star/gem）与 10cm（main）的波动制度，避免行业均值跨板块
        污染。需要 symbol 列；缺列时告警并回退旧口径（默认 false = 旧行为）。

    返回 (labels:int8 数组, 阈值 Series, 口径元信息 dict——写入模型 metrics 的
    `median_group` 字段，使 DB 层可追溯"这个模型的标签是怎么二值化的")。
    """
    if target_col not in df.columns:
        raise ValueError(f"二值化目标列 {target_col} 不存在（需 make_labels 生成）")
    tgt = pd.to_numeric(df[target_col], errors="coerce")
    keys = ["date"]
    group_cols: list = [df["date"]]
    ind = None
    if industry_col in df.columns:
        keys.append(industry_col)
        # 行业码缺失的样本不应被丢弃（pandas groupby 默认丢 NaN 键）——归入哨兵
        # 值参与行业内中位数；若该哨兵组样本很少，下面的 min_group 回退兜住。
        ind = df[industry_col]
        if ind.isna().any():
            ind = ind.fillna(-1)
        group_cols.append(ind)
    brd = None
    if board_neutral:
        if "symbol" in df.columns:
            keys.append("board")
            brd = pd.Series(board_values(df["symbol"].to_numpy()), index=df.index)
            group_cols.append(brd)
        else:
            logger.warning("label_board_neutral=true 但数据缺 symbol 列 —— "
                           "板块感知二值化回退旧口径（仅 %s）", "+".join(keys))

    if len(group_cols) > 1:
        grp = tgt.groupby(group_cols, sort=False)
        med_group = grp.transform("median")
        n_group = grp.transform("size")
    else:
        med_group = tgt.groupby(df["date"], sort=False).transform("median")
        n_group = pd.Series(np.inf, index=df.index)

    market_med = tgt.groupby(df["date"], sort=False).transform("median")
    thresh = med_group.where(n_group >= min_group_size)
    fallback = thresh.isna()
    thresh = thresh.fillna(market_med)

    # 2026-10-26 复核（第 2 轮，审计 P1-3 行业组基率）：
    #   严格 `>` 让"**恰好等于组内中位数**"的样本恒为负例。奇数组（如 n=5）里
    #   中位数就是某只真实个股 → 组内正例率 40% 而非 50%；n=1/同值/小组回退
    #   又会引入各自的基率偏差。行业中性标签的本意是"比同行业中位数好"，
    #   并列的样本本身是模糊的，不该被系统性判负。
    # 修法：对"恰等于中位数"的并列样本按 (symbol, date) **确定性哈希均分**
    #   （一半判 1），使各组的期望正例率回到 ~50%，且完全可复现
    #   （不用 random，避免重训不可复现）。
    labels = (tgt > thresh).to_numpy(dtype=np.int8)
    try:
        import zlib as _zlib
        _tie = (tgt == thresh).to_numpy()
        if _tie.any() and "symbol" in df.columns:
            _keys = (df["symbol"].astype(str) + "|"
                     + df["date"].astype(str)).to_numpy()
            _hv = np.fromiter((_zlib.crc32(str(k).encode()) for k in _keys),
                              dtype=np.int64, count=len(_keys))
            _pick = _tie & ((_hv & 1) == 0)
            labels[_pick] = 1
            logger.info("中位数并列均分：%d 个并列样本中 %d 个判正（确定性哈希）",
                        int(_tie.sum()), int(_pick.sum()))
    except Exception as _e:  # noqa: BLE001
        logger.warning("并列均分失败（保留严格 > 口径）: %s", _e)
    meta = {
        "keys": keys,
        "min_group_size": int(min_group_size),
        "board_neutral": bool(brd is not None),
        "fallback": "date" if len(keys) > 1 else None,
        "n_rows": int(len(df)),
        "n_fallback_rows": int(fallback.sum()),
        "fallback_share": float(fallback.mean()) if len(df) else 0.0,
    }
    return labels, thresh, meta


def label_exit_dates(bars_by_symbol: dict[str, pd.DataFrame], h: int
                     ) -> dict[str, pd.Series]:
    """每个 symbol：决策日 → **真实出场日**（T+1+h 的交易日收盘）。

    2026-10-27 04:00（Codex 指令 D2）：`label_terminal_date` 之前取
    `labeled["date"].max()`，那还是**特征日**（甚至包含测试段）。标签是前向
    h 日收益，其真实终点是**每样本的 exit_date**；metadata 必须按
    **实际训练样本**的 max(exit_date) 计算。

    口径与 `forward_returns` 完全一致：决策日 p → T+1 开盘入场 → T+1+h 收盘出场。
    返回 {symbol: Series(index=决策日, values=出场日)}。
    """
    out: dict[str, pd.Series] = {}
    for sym, b in bars_by_symbol.items():
        if b is None or b.empty:
            continue
        bb = b.sort_values("trade_date")
        dates = pd.to_datetime(bb["trade_date"]).values
        n = len(dates)
        if n <= h + 1:
            continue
        # 决策日 0..n-h-2 的出场日 = dates[p+1+h]
        dec_idx = dates[: n - h - 1]
        exit_idx = dates[1 + h:]
        out[str(sym)] = pd.Series(
            pd.to_datetime(exit_idx).strftime("%Y-%m-%d"), index=dec_idx)
    return out


def make_labels(features: pd.DataFrame, bars_by_symbol: dict[str, pd.DataFrame],
                h: int, threshold: float, cost_rate: float = 0.0,
                max_abs_ret: float | None = None) -> pd.DataFrame:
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

    sym_bars = forward_returns(bars_by_symbol, h, cost_rate,
                               max_abs_ret=max_abs_ret)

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


# ===========================================================================
# Triple-barrier 标签（2026-10-23，任务 B）
#
# 动机：现行 `ret_fwd = close_{t+1+h}/open_{t+1} - 1 - cost` 假设"持有满 h 天
# 不动"，而实盘有止损（星 12% / 主板 8%）、移动止盈（15%/10%）、MA 止损与
# time_stop_days。模型在优化一个**与真实退出规则不同**的目标：真实持仓的右尾
# 被止盈截断、左尾被止损截断，标签的收益分布与可实现收益分布系统性不同。
# 三屏障把"先触上轨 / 先触下轨 / 到期"这三种结局直接写进标签。
#
# 语义边界（逐条定死，避免下次接手再猜）：
#   * 入场：决策日 p 的下一根 bar 的 **open**（与 forward_returns 同口径）。
#   * 持有窗口：**h+1 根 bar**（p+1 … p+1+h）。为什么是 h+1 而不是 h：
#     forward_returns 的出场价是 close[p+1+h]，从 open[p+1] 到 close[p+1+h]
#     恰好跨 h+1 根 bar 的收盘。为保证"三屏障在未触轨时与 forward_returns
#     **逐位相等**"（A/B 可比的前提），窗口必须取 h+1。窗口内含 p+1+h 这根
#     bar 的日内最高/最低——最后一根 bar 的日内触价同样算触轨。
#   * 触价判定：用 bar 的 high/low 与从**入场价**投影的固定价位比较
#     （up_px = entry×(1+up)、dn_px = entry×(1-dn)）；**不是**用逐日收盘价。
#   * 同日双触（同一根 bar 的 high≥up_px 且 low≤dn_px）：无法从 OHLC 判断
#     先后，按**保守**处理 → label=-1、按 dn_px 成交、barrier="both"。
#   * 停牌 / 无量：窗口内 volume<=0 或 high/low/close 非有限的 bar **不参与
#     触价判定**（停牌日不可能成交）；时间止损的平仓价取窗口内**最后一根可
#     交易 bar 的 close**（停牌日无法平仓 → 平仓日顺延到最近可交易日）。
#     **不做跨窗口延展**：窗口长度固定 h+1 根 bar，否则不同样本的持有期不可比。
#     入场 bar（p+1）本身不可交易时该样本无效——停牌日无法按 open 建仓。
#   * label：+1=先触上轨 / -1=先触下轨或同日双触 / 0=未触轨（时间止损）。
#     注意 0 **不代表收益为 0**，只代表"未触轨"——真实收益看 ret。
#   * 无效样本（入场价<=0、入场 bar 停牌、入场日跳空>21%、持有窗口内有
#     |单日收益|>21% 的除权/污染跳变、窗口内无可交易 bar、|ret|>100%）
#     → ret=NaN / label=0 / barrier="none"。除权守卫与 forward_returns 同一段
#     代码（核宽 h、按 p 索引），因此两个标签口径丢弃的是**同一批样本**。
#   * as-of：这是标签，允许使用 p+1…p+1+h 的未来价格；特征侧不得引用本函数
#     的任何输出（与 make_labels 同一纪律）。
# ===========================================================================

TRIPLE_BARRIER_TAGS = ("up", "dn", "both", "time", "none")


def _barrier_widths(features: pd.DataFrame, up, dn) -> tuple[np.ndarray, np.ndarray]:
    """把 up/dn 规整成"每行一个宽度"的 float 数组（NaN=该样本不做屏障）。

    up/dn 支持三种形态：
      * 标量（float）：全样本同一宽度（如 0.10 / 0.08）；
      * 与 features 等长的数组/Series：逐样本宽度——波动率自适应屏障的用法
        （例如 `up = k_up * features["f_volatility_20"]`）；
      * Series（索引对齐 features.index 时按位置取）。
    标量必须 >0；逐样本宽度允许 NaN（该样本 skip），但 <=0 视为非法宽度。
    """
    n = len(features)

    def _one(v, name: str) -> np.ndarray:
        if isinstance(v, pd.Series):
            s = pd.to_numeric(v, errors="coerce")
            arr = (s.to_numpy(dtype=float) if len(s) == n
                   else pd.to_numeric(v.reindex(features.index), errors="coerce")
                   .to_numpy(dtype=float))
        elif np.isscalar(v):
            fv = float(v)
            if not np.isfinite(fv) or fv <= 0:
                raise ValueError(f"triple_barrier：{name} 标量必须 >0，收到 {v!r}")
            return np.full(n, fv, dtype=float)
        else:
            arr = np.asarray(v, dtype=float).ravel()
            if arr.shape[0] != n:
                raise ValueError(
                    f"triple_barrier：{name} 数组长度 {arr.shape[0]} != 样本数 {n}")
        if arr.shape[0] != n:
            raise ValueError(f"triple_barrier：{name} 长度与样本数不一致")
        return arr

    return _one(up, "up"), _one(dn, "dn")


def triple_barrier_labels(
    bars_by_symbol: dict[str, pd.DataFrame],
    features: pd.DataFrame,
    h: int,
    up: float | np.ndarray | pd.Series,
    dn: float | np.ndarray | pd.Series,
    cost_rate: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """三屏障标签：先触止盈(+up)/止损(-dn)者平仓，否则窗口末收盘平仓。

    返回 `(ret, label, barrier)` 三元，**逐行对齐 `features` 的位置顺序**
    （与 make_labels 的 ret_fwd 同约定：feature 行 date 映射到"最近 <= 该日
    的 bar"作为决策日 p，与 forward_returns 的 searchsorted 一致）。

    - `ret`     : float64，扣 cost_rate 后的实现收益（NaN=无效样本）
    - `label`   : int8 ∈ {+1, 0, -1}
    - `barrier` : object，∈ {"up","dn","both","time","none"}

    参数
    ----
    bars_by_symbol : {symbol: DataFrame}，需含 trade_date/open/high/low/close，
                     可选 volume（缺失时视为全程可交易）。内部按 trade_date 排序。
    features       : 需含 symbol / date 两列。
    h              : 周期（交易日）。持有窗口 = h+1 根 bar（见模块注释）。
    up / dn        : 上/下轨宽度（标量或逐样本数组，见 _barrier_widths）。
    cost_rate      : 双边成本，从收益中扣除（与 make_labels 的 cost_rate 同义）。

    未接线到 run_training：`cfg["ml"]["label_mode"]` 仍是 "forward"，本次只交付
    标签实现与单测，A/B 由 Lead 决定后再切。
    """
    h = int(h)
    if h < 1:
        raise ValueError("triple_barrier_labels：h 必须 >= 1")
    n_row = len(features)
    ret = np.full(n_row, np.nan, dtype=float)
    label = np.zeros(n_row, dtype=np.int8)
    barrier = np.full(n_row, "none", dtype=object)
    if n_row == 0 or not bars_by_symbol:
        return ret, label, barrier
    for _c in ("symbol", "date"):
        if _c not in features.columns:
            raise ValueError(f"triple_barrier_labels：features 缺列 {_c}")

    up_row, dn_row = _barrier_widths(features, up, dn)

    n_hold = h + 1            # 与 forward_returns 对齐（见模块注释）
    date_vals = pd.to_datetime(features["date"]).values
    symbols = features["symbol"].astype(str).to_numpy()

    group_idx: dict[str, list[int]] = {}
    for i, s in enumerate(symbols):
        group_idx.setdefault(s, []).append(i)

    from numpy.lib.stride_tricks import sliding_window_view

    for sym, idxs in group_idx.items():
        b = bars_by_symbol.get(sym)
        if b is None or b.empty:
            continue
        for _c in ("trade_date", "open", "high", "low", "close"):
            if _c not in b.columns:
                raise ValueError(f"triple_barrier_labels：{sym} 日线缺列 {_c}")
        bb = b.sort_values("trade_date")
        bar_dates = pd.to_datetime(bb["trade_date"]).values
        n = len(bar_dates)
        p_max = n - n_hold - 1        # 保证 p+1+n_hold-1 = p+n_hold <= n-1
        if p_max < 0:
            continue
        o = bb["open"].astype(float).to_numpy()
        hi = bb["high"].astype(float).to_numpy()
        lo = bb["low"].astype(float).to_numpy()
        cl = bb["close"].astype(float).to_numpy()
        if "volume" in bb.columns:
            vo = bb["volume"].astype(float).to_numpy()
        else:
            vo = np.full(n, np.inf, dtype=float)   # 无 volume 列 → 视为全程可交易

        idxs_arr = np.asarray(idxs, dtype=int)
        pos = np.searchsorted(bar_dates, date_vals[idxs_arr], side="right") - 1
        ok = (pos >= 0) & (pos <= p_max)
        if not ok.any():
            continue
        rows_ok = idxs_arr[ok]
        pos = pos[ok]

        # 逐样本宽度散播到 bar 索引 p（同一 p 多行时后写覆盖——一个 symbol/date
        # 对在特征表里唯一，重复只可能来自重复特征行，可接受）
        up_by_p = np.full(n, np.nan, dtype=float)
        dn_by_p = np.full(n, np.nan, dtype=float)
        up_by_p[pos] = up_row[rows_ok]
        dn_by_p[pos] = dn_row[rows_ok]

        pos_u, inv = np.unique(pos, return_inverse=True)
        E = o[pos_u + 1]                                  # 入场价 open[p+1]
        prev = cl[pos_u]                                  # close[p]（入场日跳空守卫）
        w_up = up_by_p[pos_u]
        w_dn = dn_by_p[pos_u]
        with np.errstate(divide="ignore", invalid="ignore"):
            up_px = E * (1.0 + w_up)
            dn_px = E * (1.0 - w_dn)

        # 持有期除权/污染守卫：与 forward_returns **完全同一段代码**（核宽 = h，
        # 覆盖 dr[p+1..p+h]，即入场日之后的日间跳变），保证两个标签口径在
        # "哪些样本被丢弃"上一致——A/B 时差异只来自屏障语义，不来自清洗差异。
        with np.errstate(divide="ignore", invalid="ignore"):
            _dr = np.abs(cl[1:] / cl[:-1] - 1.0)
        _win = np.convolve(np.where(_dr > 0.21, 1.0, 0.0),
                           np.ones(h, dtype=float), mode="full")[:n]
        hold_jump = _win[h:n - 1] > 0            # 长度 n-h-1 = p_max+1，按 p 索引

        # 持有窗口切片：(P, n_hold)，列 j 对应 bar p+1+j
        _w = sliding_window_view
        W_hi = _w(hi, n_hold)[pos_u + 1]
        W_lo = _w(lo, n_hold)[pos_u + 1]
        W_cl = _w(cl, n_hold)[pos_u + 1]
        W_vo = _w(vo, n_hold)[pos_u + 1]

        usable = (np.isfinite(W_hi) & np.isfinite(W_lo) & np.isfinite(W_cl)
                  & (W_vo > 0) & (W_hi > 0) & (W_lo > 0))
        touch_u = usable & (W_hi >= up_px[:, None])
        touch_d = usable & (W_lo <= dn_px[:, None])
        any_t = touch_u | touch_d
        has = any_t.any(axis=1)
        k_first = np.argmax(any_t, axis=1)               # 无触轨时 = 0（被 has 屏蔽）
        rr = np.arange(len(pos_u))
        at_u = touch_u[rr, k_first]
        at_d = touch_d[rr, k_first]
        both = at_u & at_d
        lab = np.where(has, np.where(both, -1, np.where(at_u, 1, -1)), 0)

        # 时间止损：窗口内最后一根可交易 bar 的 close（停牌 → 平仓日顺延）
        any_usable = usable.any(axis=1)
        # 入场 bar（窗口第 0 列 = p+1）必须可交易：停牌日无法按 open 建仓
        entry_bar_ok = usable[:, 0]
        last_k = n_hold - 1 - np.argmax(usable[:, ::-1], axis=1)
        time_exit = W_cl[rr, np.clip(last_k, 0, n_hold - 1)]
        exit_px = np.where(has, np.where(at_d, dn_px, up_px), time_exit)
        tag = np.where(has, np.where(both, "both", np.where(at_u, "up", "dn")), "time")

        with np.errstate(divide="ignore", invalid="ignore"):
            r_p = exit_px / E - 1.0 - cost_rate
            gap = E / np.where(prev > 0, prev, np.nan) - 1.0
        valid = (np.isfinite(E) & (E > 0)
                 & np.isfinite(gap) & (np.abs(gap) <= 0.21)      # 入场日跳空/除权守卫
                 & ~hold_jump[pos_u]                             # 持有期跳变守卫（同 fwd）
                 & np.isfinite(w_up) & np.isfinite(w_dn) & (w_up > 0) & (w_dn > 0)
                 & entry_bar_ok & any_usable
                 & np.isfinite(r_p) & (np.abs(r_p) <= 1.0))      # 污染行守卫

        sym_ret = np.full(len(pos_u), np.nan, dtype=float)
        sym_ret[valid] = r_p[valid]
        sym_lab = np.zeros(len(pos_u), dtype=np.int8)
        sym_lab[valid] = lab[valid].astype(np.int8)
        sym_tag = np.full(len(pos_u), "none", dtype=object)
        sym_tag[valid] = tag[valid]

        ret[rows_ok] = sym_ret[inv]
        label[rows_ok] = sym_lab[inv]
        barrier[rows_ok] = sym_tag[inv]

    return ret, label, barrier


# ---------------------------------------------------------------------------
# 三屏障标签族 → 训练目标（2026-10-23，task-13 接线）
# ---------------------------------------------------------------------------

def triple_barrier_target(
    df: pd.DataFrame,
    bars_by_symbol: dict[str, pd.DataFrame],
    h: int,
    up: float,
    dn: float,
    cost_rate: float = 0.0,
    industry_neutral: bool = False,
    industry_col: str = "f_industry_code",
    top_quantile: float = 0.8,
) -> tuple[str, dict]:
    """在 `df` 上**就地**生成三屏障标签族，返回 (训练目标列名, 口径元信息)。

    生成列（命名与 make_labels 的前向标签族一一对应）：

    ==================  ====================================================
    `ret_tb`            三屏障实现收益（扣成本；NaN=无效样本）
    `ret_tb_excess`     `ret_tb` − 当日全市场等权均值（同 `ret_fwd_excess`）
    `ret_tb_ind_neutral` （`industry_neutral` 且行业列存在时）再减 (日期,行业) 均值
    `label_tb`          int8 三类：+1 先触上轨 / −1 先触下轨(含同日双触) / 0 未触轨
    `barrier_tb`        object 结局：{"up","dn","both","time","none"}
    `y_buy_q_tb`        float32：`ret_tb` 的当日截面 top-(1−top_quantile)
    ==================  ====================================================

    ## 为什么训练目标仍是「连续 ret_tb_* + binary_median 二值化」，而不是三类 label_tb

    1. **一次只改一个变量**。`fit_labels=binary_median` 是生产已验证的目标形态
       （逐日 IC +27% vs 回归）。改用三分类要同时改 `lgb_model.train` 的
       objective、`predict_proba` 路径、早停 feval、以及质量门的 `auc_fit`
       ——A/B 的差异就无法归因到"退出规则"这一个因素上。
    2. **`auc_fit` 的同源约束自动成立**。质量门用"模型真正拟合的那个二值标签"
       算 AUC（2026-10-23 误拒 6 小时重训的教训）。保持二值化 → `auc_fit`
       仍是同源标签的 AUC；三分类则要引入多分类 AUC，门的语义得重新定义。
    3. **三类信息已被二值标签部分编码**。`ret_tb` 的左尾被 −dn 截断、右尾被
       +up 截断，二值化阈值落在 `ret_tb` 分布中位附近 → "先触下轨"的样本几乎
       不可能高于同(行业)中位数。二值化在这里不是信息损失，而是把三类压成
       "这一笔是否优于同行"，与选股目标一致。

    `label_tb` / `barrier_tb` 仍**照常产出**（供 meta-labeling(t-14)、三分类实验
    与诊断复用，不必重算路径），并被 `_quality_gate` 之外的注册 metrics 记录分布。

    参数
    ----
    industry_neutral : 与 `ml.label_industry_neutral` 同义——**必须与实盘退出规则
                       无关、只与"要不要剥离行业 beta"有关**，所以沿用它而不是
                       新增开关。
    top_quantile      : `y_buy_q_tb` 的分位阈值（0.8 → top 20%，对齐 y_buy_q）。

    返回的 meta 直接进注册 metrics（`triple_barrier` 字段），使 DB 层可回答
    "这个模型是用哪种标签、什么屏障参数训的"。**注意 meta 里不含任何
    numpy/pandas 对象**（要能 `json.dumps`）。
    """
    if "date" not in df.columns or "symbol" not in df.columns:
        raise ValueError("triple_barrier_target：df 必须含 symbol/date 两列")
    ret, lab, bar = triple_barrier_labels(
        bars_by_symbol, df, int(h), float(up), float(dn), cost_rate=cost_rate)

    n = len(df)
    ok = np.isfinite(ret)
    df["ret_tb"] = ret.astype("float32")
    df["label_tb"] = lab.astype(np.int8)
    # barrier 用 category 而不是 object：全市场 500 万行时 object 数组是指针+字符串
    # 常量（~32MB 指针），category 只需 ~4MB 的 int8 code，且取值域固定 5 个。
    df["barrier_tb"] = pd.Categorical(bar, categories=list(TRIPLE_BARRIER_TAGS))

    # 分组统计一律走"临时小帧 + 位置对齐"（不依赖 df.index 唯一性）：本函数在
    # train.py 里于 reset_index 之前调用，用 Series.groupby(by=另一 Series) 的
    # 索引对齐版本会在重复索引上报 "cannot reindex on an axis with duplicate labels"。
    _tmp = pd.DataFrame({"date": df["date"].to_numpy(), "ret": ret})

    # 超额：减当日全市场等权均值——与 make_labels 的 ret_fwd_excess 完全同一约定，
    # 保证两种模式的目标只差"原始收益口径"这一件事。
    _date_mean = _tmp.groupby("date")["ret"].transform("mean").to_numpy(dtype=float)
    df["ret_tb_excess"] = np.where(
        ok, ret - _date_mean, np.nan).astype("float32")

    target_col = "ret_tb_excess"
    ind_applied = False
    if industry_neutral and industry_col in df.columns:
        _tmp["ex"] = df["ret_tb_excess"].to_numpy(dtype=float)
        _tmp["ind"] = df[industry_col].to_numpy()
        _ind_mean = (_tmp.groupby(["date", "ind"])["ex"]
                     .transform("mean").to_numpy(dtype=float))
        df["ret_tb_ind_neutral"] = (_tmp["ex"].to_numpy(dtype=float) - _ind_mean)\
            .astype("float32")
        target_col = "ret_tb_ind_neutral"
        ind_applied = True

    # 辅助 AUC 标签（与目标同源族：由 ret_tb 而非 ret_fwd 决定）。
    # 为什么需要：质量门主门是 auc_fit（同源二值），但 auc_y_buy 作为诊断字段
    # 若仍按前向绝对收益算，两种模式之间会看到一个与训练目标无关的数。
    _pct = _tmp.groupby("date")["ret"].rank(pct=True).to_numpy(dtype=float)
    df["y_buy_q_tb"] = np.where(
        ok, (_pct > float(top_quantile)).astype(float), np.nan).astype("float32")

    def _share(mask, values) -> dict:
        if not mask.any():
            return {}
        vc = pd.Series(values[mask]).value_counts(normalize=True)
        return {str(k): float(v) for k, v in vc.items()}

    # 质量点占比：触轨样本的收益恒等于 ±屏障（扣除成本），在连续目标上形成质量点。
    # 二值化/排序对这批样本的分辨力必然下降（同样触 +up 的两只股票标签相同）；
    # 把它量化出来，免得将来有人把"IC 偏低"误判成模型问题。
    _tie = 0
    if ok.any():
        _up_lvl = float(up) - float(cost_rate)
        _dn_lvl = -float(dn) - float(cost_rate)
        _r = ret[ok]
        _tie = int(((np.abs(_r - _up_lvl) < 1e-9)
                    | (np.abs(_r - _dn_lvl) < 1e-9)).sum())

    meta = {
        "mode": "triple_barrier",
        "h": int(h),
        "up": float(up),
        "dn": float(dn),
        "cost_rate": float(cost_rate),
        # 名义"持有 h 天"实际跨 h+1 根 bar（入场 open[p+1] → 时间止损 close[p+1+h]）
        "hold_bars": int(h) + 1,
        "industry_neutral": bool(ind_applied),
        "target_col": target_col,
        "n_rows": int(n),
        "n_valid": int(ok.sum()),
        "valid_share": float(ok.mean()) if n else 0.0,
        "n_none": int((bar == "none").sum()),
        "barrier_share": _share(ok, bar),
        "label_share": _share(ok, lab),
        # 质量点：ret_tb 恰等于 +(up−cost) / −(dn+cost) 的行占比（见上方注释）
        "n_barrier_pinned": _tie,
        "barrier_pinned_share": float(_tie / int(ok.sum())) if ok.any() else 0.0,
    }
    return target_col, meta
