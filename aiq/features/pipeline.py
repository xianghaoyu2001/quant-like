"""特征管线 —— 全项目唯一特征计算入口。

回测（逐决策日 T，asof=T 收盘）与实盘（asof=now）共用同一实现；
离线特征表用 compute_features_bulk（同样基于 technical.features_bulk），
与逐点计算完全一致（防实现偏斜 + 防未来函数）。
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Sequence

import numpy as np
import pandas as pd

from aiq.data.point_in_time import PointInTimeView
from aiq.features import fundamental as _fund
from aiq.features import technical as _tech

logger = logging.getLogger(__name__)

FEATURE_PREFIX = "f_"

# 行业内截面中性化候选特征（P1-7）：基本面 + 动量/估值关键项
_INDUSTRY_NEUTRAL_COLS = ["f_pe", "f_pb", "f_roe", "f_net_profit_yoy",
                          "f_ret_20", "f_ret_60"]


# 特征契约版本（2026-10-26，Codex 选股专项复核 P1-3）。
#
# 任何**改变同一列含义**的改动（公式、缺失语义、填充/缩放顺序、单位）都必须
# 提升这个版本号。模型 artifact 会持久化训练时的版本；推理时比对：
#   - 不一致 → 该模型不应在新契约下使用（旧模型吃旧语义）
#
# 为什么需要：2026-10-26 修复了 7 个公式 + 事件填充顺序 + 稀疏列缩放器，
# 而在役主板模型是用**旧定义**训练的。实测这些列占其总 gain 5.86%
# （f_volprice_corr_10 1.69%、f_ind_rsi14 1.67%、f_ind_flow_20 1.21%、
# f_downside_vol 0.97%…）—— 直接用新特征喂旧模型会改变分裂条件语义。
FEATURE_CONTRACT_VERSION = "2026-10-26"


# ---------------------------------------------------------------------------
# 关键输入列名单（A2，2026-10-27 t1 数据审计 P0-2：实盘"整列 NaN→训练均值填充"）
# ---------------------------------------------------------------------------
# 这 4 列在役模型里 gain 高、且都真实发生过"当日整列为空"的静默失效：
#   f_turnover / f_market_cap_log：依赖 daily_valuation 当日行（2026-10-27 生产
#     仅 12/5,524 行 → 覆盖率 4.8%；两列 main gain 合计 21.83%）；
#   f_amt_z60 / f_amt_z20：依赖 daily_bar.amount，而 sina_raw 行无 amount
#     （2026-10-27 全市场 amount 全 NULL → 覆盖率 0%）。
# 由 aiq/pipeline/stages/features.py 的 FeatureStage 在装配后检查覆盖率并落
# app_state（ml.min_critical_coverage / ml.critical_coverage_fatal 控制行为）。
CRITICAL_COVERAGE_COLS: tuple[str, ...] = (
    "f_turnover", "f_market_cap_log", "f_amt_z60", "f_amt_z20")


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(FEATURE_PREFIX) and c != "f_date"]


def _window_sql(col: str, start: str | None, end: str | None) -> tuple[str, tuple]:
    """构造 (WHERE 子句, 参数) —— 供情绪三表按 as-of 窗口裁剪。"""
    conds, params = [], []
    if start:
        conds.append(f"{col} >= ?")
        params.append(str(start)[:10])
    if end:
        conds.append(f"{col} <= ?")
        params.append(str(end)[:10])
    return (("WHERE " + " AND ".join(conds)) if conds else "", tuple(params))


def _cur_dv() -> str:
    """当前 data_version（延迟导入；与 extra_factors._cur_dv 同口径）。

    2026-10-26 修复（Codex 特征审计 四.2，**JOIN 无版本**）：资金流关联日线时
    未限制 data_version，双版本共存下同一条资金流会匹配多条日线金额。
    审计隔离样例：目标版本应为 10/100=0.1，实际拿到另一版本 10/200=0.05。
    """
    try:
        from aiq.ml import registry
        return registry.current_data_version()
    except Exception:  # noqa: BLE001
        return "v1"


# ---------------------------------------------------------------------------
# 事件/资金流特征的**真实可用时点**契约（2026-10-26，Codex 特征审计）
# ---------------------------------------------------------------------------
# 审计要求："每列明确数据来源、单位、可用时间、有效窗口、缺失原因和版本"。
# 下面把"事件类原始表 → 特征行日期"的可用性约束写在唯一入口处，供后续
# 改动对照（此前这些约束只散落在注释里，没有集中声明）。
#
#  表 / 字段                 含义              真实可得时间        本管线用法
#  daily_bar.close/amount    日线收盘/成交额      T 日收盘后          asof(T-1) 用于 T 决策
#  fund_flow_daily.*         主力资金流           T 日收盘后（估算）  同上
#  lhb_record.*              龙虎榜买卖额          T 日**盘后公布**    同上（T-1 用）
#  limit_up_pool.*           涨停池                T 日**盘后公布**    同上（T-1 用）
#  fundamental.*             ROE/营收/净利同比     按 announce_date   主键含披露日
#  growth.*                  业绩快报/预告         按 pub_date（抓取） 仅回填用，**不直接入特征**
#  daily_valuation.pb_mrq    估值                  T 日收盘后          asof 截断
#
# 关键不变量：**特征行的日期 = 最后一个"数据完整"的交易日**（asof），
# 由 FeatureStage 按"数据末日 + 行数回退"算出；周期在 T 日 09:35 运行时
# 库里最高只有 T-1 的完整数据 → asof=T-1 → 用到的 T-1 盘后数据在 T 开盘前
# 已经可得。**禁止**用 wall-clock today 作窗口上界（凌晨 force 周期会引入
# 未来行，见 stages/features.py `_asof_hi` 的注释）。
# ---------------------------------------------------------------------------


def load_sentiment_by_date(store, start: str | None = None,
                           end: str | None = None,
                           symbols: Sequence[str] | None = None,
                           ) -> dict[str, dict[str, dict]]:
    """从库读取情绪快照 → {date: {symbol: {f_xxx: value}}}。

    仅当日快照有数据（历史被东财封锁），故情绪特征只在快照日可用；
    未抓取到的日期返回空 dict（对应特征列保持 NaN，模型不依赖）。

    ## 为什么必须带窗口（P0，2026-10-22 审计 B）

    旧实现三张表全表读：`fund_flow_daily` 621 万行 ⟕ `daily_bar` 767 万行，
    实测 **53.4 秒 / 峰值 +5.1 GB**（dict 3185MB + DataFrame 1907MB，
    shape=(6222211, 11)）。这与交接文档里数次 OOM 的 `(6102205, 11)` 列数
    精确吻合——是 9-15/9-16/9-24/9-30 停摆的**最大单笔内存**。

    关键事实：`_add_sentiment` 按特征行的 date 精确对齐，而**实盘一个周期
    的特征帧只有 asof 那一天**——只需读那一天附近的几行，完全不需要历史。
    训练侧确实需要全历史（要与训练特征列对齐），因此 `start/end` 默认 None
    （旧行为），由调用方按需裁剪。

    2026-10-28（P1 缓存增量补算）：新增可选 `symbols` 过滤——命中缓存后只对
    缺口股票补算时，把三表查询限制到这几只（否则 10 天窗口仍要扫数万行，
    难以做到热周期 <2s）。不传时行为与旧版逐字节一致。
    """
    where_ff, p_ff = _window_sql("ff.trade_date", start, end)
    where_zt, p_zt = _window_sql("trade_date", start, end)
    where_lhb, p_lhb = _window_sql("trade_date", start, end)
    # 可选：只查指定股票（增量补算路径；不传 = 旧行为）
    _syms = [str(s) for s in (symbols or []) if str(s)]
    p_sym: tuple = ()
    if _syms:
        _ph = ",".join("?" * len(_syms))
        _ff_cond = f"ff.symbol IN ({_ph})"
        _sym_cond = f"symbol IN ({_ph})"
        where_ff = (where_ff + " AND " + _ff_cond) if where_ff else (" WHERE " + _ff_cond)
        where_zt = (where_zt + " AND " + _sym_cond) if where_zt else (" WHERE " + _sym_cond)
        where_lhb = (where_lhb + " AND " + _sym_cond) if where_lhb else (" WHERE " + _sym_cond)
        p_sym = tuple(_syms)

    def _q(sql: str, params: tuple):
        """无参时按单参调用——兼容只实现 `query(sql)` 的最小 FakeStore（单测）。"""
        return store.query(sql, params) if params else store.query(sql)

    try:
        ff = _q(
            f"""SELECT ff.trade_date AS td, ff.symbol AS sym, ff.main_net AS mn,
                       ff.super_large_net AS sln, ff.large_net AS ln,
                       b.amount AS amt
                FROM fund_flow_daily ff
                LEFT JOIN daily_bar b
                  ON b.trade_date = ff.trade_date AND b.symbol = ff.symbol
                 AND b.data_version = ?
                {where_ff}""", (_cur_dv(),) + tuple(p_ff) + p_sym)
        zt = _q("SELECT trade_date, symbol, change_pct, first_limit_time, "
                f"last_limit_time, open_times, limit_stat FROM limit_up_pool "
                f"{where_zt}", tuple(p_zt) + p_sym)
        lhb = _q("SELECT trade_date, symbol, net_buy, buy_amt, sell_amt "
                 f"FROM lhb_record {where_lhb}", tuple(p_lhb) + p_sym)
    except Exception as e:  # noqa: BLE001
        logger.warning("情绪快照读取失败: %s", e)
        return {}

    out: dict[str, dict[str, dict]] = {}
    for row in ff:
        d, s = row["td"], row["sym"]
        rec = out.setdefault(d, {}).setdefault(s, {})
        rec["f_main_net"] = row["mn"]
        rec["f_super_large_net"] = row["sln"]
        rec["f_large_net"] = row["ln"]
        # P（2026-08-22 M6）：原始绝对金额截面不可比（大盘股 ±3亿 vs 小盘 ±2千万，
        # 树模型无法用统一阈值分裂——首次训练实证增益 0.0%）。改为净流入占成交额
        # 比率（量纲自由、跨股可比）；amount 缺失或为 0 时留空。
        amt = row["amt"]
        try:
            if amt and float(amt) > 0:
                rec["f_main_net_ratio"] = float(row["mn"]) / float(amt)
        except (TypeError, ValueError):
            pass
    for row in zt:
        d = row["trade_date"]
        sym_row = out.setdefault(d, {}).setdefault(row["symbol"], {})
        sym_row["f_is_zt"] = 1.0
        sym_row["f_zt_open_times"] = row["open_times"]
        if row["limit_stat"]:
            try:
                sym_row["f_zt_cont"] = float(str(row["limit_stat"]).split("/")[0])
            except (ValueError, IndexError):
                pass
    for row in lhb:
        d = row["trade_date"]
        sym_row = out.setdefault(d, {}).setdefault(row["symbol"], {})
        sym_row["f_lhb_net"] = row["net_buy"]
        sym_row["f_lhb_buy"] = row["buy_amt"]
    return out


def _add_sentiment(df: pd.DataFrame, sentiment_by_date: dict[str, dict[str, dict]]) -> pd.DataFrame:
    """为特征表附加情绪列（as-of：按特征行 date 对齐当日快照）。

    sentiment_by_date 为空（历史段无快照）时静默返回，不产生列——
    保证历史训练特征与实盘当日特征行为一致（列缺失时不报错）。
    向量化：合并长表（date+symbol 键），替代逐行 out.loc 赋值（545 万行场景）。
    """
    if not sentiment_by_date:
        return df
    # P（2026-08-07 性能）：去掉 df.copy()——merge 本身产出新帧，原 copy
    # 造成双份大帧（5.9M 行峰值 +2GB，训练 OOM 主因）；merge 不改输入列。
    out = df
    out["_d"] = out["date"].astype(str)
    out["_s"] = out["symbol"].astype(str)
    recs = []
    for d, syms in sentiment_by_date.items():
        for s, feat in syms.items():
            recs.append({"date": d, "symbol": s, **feat})
    if not recs:
        out = out.drop(columns=["_d", "_s"])
        return out
    sent = pd.DataFrame(recs)
    new_cols = [c for c in sent.columns if c not in ("date", "symbol")]
    if not new_cols:
        out = out.drop(columns=["_d", "_s"])
        return out
    merged = out.merge(sent, how="left", left_on=["_d", "_s"],
                       right_on=["date", "symbol"], suffixes=("", "_s"))
    # 去掉 merge 引入的辅助列，保留情绪列
    merged = merged.drop(columns=["date_s", "symbol_s"])
    out = merged.drop(columns=["_d", "_s"])
    return out


def _fund_asof(fund: pd.DataFrame, date: str) -> dict:
    """公告日 <= date 的最新基本面。"""
    if fund is None or fund.empty:
        return {}
    sub = fund[fund["announce_date"].astype(str) <= str(date)]
    if sub.empty:
        return {}
    return _fund.features(sub)


def _index_ret_map(index_bars: pd.DataFrame | None) -> dict[str, dict[str, float]]:
    """沪深300 as-of 收益映射：{date: {"ret5":..., "ret20":..., "ret60":...}}。"""
    if index_bars is None or index_bars.empty:
        return {}
    df = index_bars.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values("trade_date").reset_index(drop=True)
    close = df["close"].astype(float)
    out: dict[str, dict[str, float]] = {}
    for i, d in enumerate(df["trade_date"]):
        rec = {}
        for n in (5, 20, 60):
            if i >= n and close.iloc[i - n] > 0:
                rec[f"ret{n}"] = float(close.iloc[i] / close.iloc[i - n] - 1)
        out[d] = rec
    return out


def _add_relative(row: dict, date: str, index_map: dict[str, dict[str, float]]) -> None:
    """相对指数动量特征：个股收益 − 沪深300 同期收益（同一 as-of 日期）。"""
    idx = index_map.get(date)
    if not idx:
        return
    for n in (5, 20, 60):
        k, ik = f"f_ret_{n}", f"ret{n}"
        if k in row and row[k] is not None and ik in idx:
            row[f"f_rel_ret_{n}"] = row[k] - idx[ik]


def _add_board_flags(df: pd.DataFrame) -> pd.DataFrame:
    """板块指示特征：科创板(688/689)/创业板(300/301/302)/主板，供模型学习板块差异。

    纯函数式、无未来信息（板块由代码前缀静态决定）。
    """
    if df.empty or "symbol" not in df.columns:
        return df
    syms = df["symbol"].astype(str)
    df["f_is_688"] = syms.str.startswith(("688", "689")).astype(int)
    df["f_is_300"] = syms.str.startswith(("300", "301", "302")).astype(int)
    return df


def _add_industry_cs(df: pd.DataFrame,
                     industry_map: dict[str, str] | None = None) -> pd.DataFrame:
    """行业内截面分位特征（P1-7）：按 (date, industry) 分组对关键特征做 rank(pct)。

    行业为静态分类（无未来信息），分组按 as-of 纪律；
    无行业映射时不生成列，行为与旧版一致。另输出 f_industry_code 供 LGB categorical。
    """
    if not industry_map or df.empty or "symbol" not in df.columns:
        return df
    # P（2026-08-07 性能）：去掉 df.copy()（只加列不改原列）
    # P（2026-08-12 重写 2A）：f_cs_ind_* 行业内分位移除（R2：零增量）——
    # 仅保留 f_industry_code（行业类别编码，模型最大特征）
    ind = df["symbol"].astype(str).map(industry_map).fillna("未知")
    # P（2026-08-04 三路审计 H3）：稳定行业编码——旧实现 ind.astype("category")
    # 按"当批股票"动态编号：训练批（全市场）与推理批（universe 子集）行业集合
    # 不同 → 同一行业两条路径 code 错位（XGB 分支当数值列学到的映射在推理时
    # 指错行业）。改为按 industry_map 全集唯一行业排序的固定字典（训练/推理
    # 同源全表 → 编码恒一致）；未知行业映射到专用码 max+1。
    _uniq = sorted(set(industry_map.values()))
    _ind_codes = {x: i for i, x in enumerate(_uniq)}
    _unk = len(_uniq)
    df["f_industry_code"] = (
        ind.map(lambda x: _ind_codes.get(x, _unk)).astype("float32"))
    return df


def build_industry_momentum(bars_by_symbol: dict[str, pd.DataFrame],
                            industry_map: dict[str, str] | None,
                            windows: tuple[int, ...] = (5, 10, 20, 60),
                            ) -> dict[str, dict[str, dict[str, float]]]:
    """行业动量字典（M4，2026-08-21）：{date: {industry: {f_ind_mom_k: value}}}。

    P（诊断 2026-08-21）：模型行业维度只有静态 f_industry_code（增益 15.7%），
    看不见"行业正在走强"——ρ(score, mom20)=-0.203 反转倾斜导致轮动行情
    （2026-08 医药/有色实证）系统性缺席推荐。本特征给模型装行业温度计。
    as-of 安全：shift(k) 只用 ≤T 收盘；行业均值随样本集变化——训练与实盘
    必须同口径（全市场）构建，调用方负责（参照 build_market_state 惯例：
    训练用全市场日线、实盘用 store 近 130 自然日查询）。
    """
    if not industry_map or not bars_by_symbol:
        return {}
    parts = []
    for sym, bars in bars_by_symbol.items():
        if (bars is None or bars.empty or "close" not in bars.columns
                or sym == "000300" or sym not in industry_map):
            continue
        b = bars[["trade_date", "close"]].copy()
        b["symbol"] = sym
        parts.append(b)
    if not parts:
        return {}
    close = (pd.concat(parts, ignore_index=True)
             .pivot(index="trade_date", columns="symbol", values="close")
             .sort_index())
    # P（2026-08-22 键格式修复）：调用方可能已把 trade_date 转成 datetime64
    # （train.py load 阶段统一 to_datetime）→ str() 会带 " 00:00:00" 尾巴，
    # 与特征表缓存侧的纯日期字符串全量失配 → 特征全 NaN（首次沙箱训练实证：
    # f_ind_mom_* 增益 0.0% 且被剔除）。此处强制归一为纯 YYYY-MM-DD。
    close.index = pd.Index([str(d)[:10] for d in close.index])
    ind_of = pd.Series({s: industry_map.get(s, "未知") for s in close.columns},
                       name="industry").rename_axis("symbol")
    out: dict[str, dict[str, dict[str, float]]] = {}
    for k in windows:
        ret = close / close.shift(k) - 1.0
        # 行业均值：转置 join 行业表 → groupby 均值 → 转置回 date×industry
        means = ret.T.join(ind_of).groupby("industry").mean().T
        for d, row in means.iterrows():
            rec = out.setdefault(str(d), {})
            for ind_name, v in row.items():
                if pd.notna(v):
                    rec.setdefault(str(ind_name), {})[f"f_ind_mom_{k}"] = float(v)
    return out


def _add_industry_momentum(df: pd.DataFrame,
                           industry_map: dict[str, str] | None = None,
                           industry_momentum_by_date: dict | None = None) -> pd.DataFrame:
    """行业动量列（M4）：三列**总是生成**（无数据 NaN）——列集恒一致惯例。

    industry_momentum_by_date 由调用方经 build_industry_momentum 构造
    （训练=全市场日线；实盘=store 近 130 自然日全市场收盘，均 as-of）。
    """
    _cols = ("f_ind_mom_5", "f_ind_mom_10", "f_ind_mom_20", "f_ind_mom_60")
    if (not industry_momentum_by_date or not industry_map
            or df.empty or "symbol" not in df.columns or "date" not in df.columns):
        for _c in _cols:
            df[_c] = np.nan
        return df
    flat = []
    for d, inds in industry_momentum_by_date.items():
        for ind_name, vals in inds.items():
            rec = {"_d": str(d), "_ind": ind_name}
            rec.update(vals)
            flat.append(rec)
    if not flat:
        for _c in _cols:
            df[_c] = np.nan
        return df
    lut = pd.DataFrame(flat)
    df = df.drop(columns=[c for c in _cols if c in df.columns])
    # 双侧归一（同上）：df["date"] 也可能是带时间的表示，[:10] 兜底
    df["_d"] = df["date"].astype(str).str[:10]
    df["_ind"] = df["symbol"].astype(str).map(industry_map).fillna("未知")
    df = df.merge(lut, left_on=["_d", "_ind"], right_on=["_d", "_ind"], how="left")
    df = df.drop(columns=["_d", "_ind"])
    for _c in _cols:                       # 未匹配行补 NaN（列恒存在）
        if _c not in df.columns:
            df[_c] = np.nan
    return df


# ---------------------------------------------------------------------------
# 铜动量广播的行业匹配（P0，2026-10-23 审计 B 修复）
# ---------------------------------------------------------------------------
# 旧实现是 6 个**硬编码行业名**（有色金属/工业金属/能源金属/小金属/有色冶炼/
# 金属新材料）。生产 industry_map 是申万 232 个行业，只有前 3 个存在
# （有色金属 44 只 / 工业金属 26 只 / 能源金属 2 只，≥1200 根日线的股票里共
# 72 只）→ train_df 行覆盖仅 1.87%（主板）/0.29%（科创），低于当时的 5% 门槛
# → **该族自 2026-08-24 上线起从未进入任何模型**（44 个 artifact 全部无此列）。
#
# 改为"关键词规则 + 以 industry_map 实际取值为准"：
#   - 规则稳定：不再依赖某一次抓取的板块命名，新增/改名行业自动跟随；
#   - 覆盖非贵金属有色系：有色/工业金属/能源金属/铝/锂/钼 …；
#   - 贵金属（黄金/白银/珠宝）显式排除——由金银价格驱动，与铜无关；
#   - 钢铁（普钢/板材/钢铁）不含关键词，正确排除（黑色系，铜不驱动）。
_CU_INDUSTRY_KEYWORDS: tuple[str, ...] = ("有色", "金属", "铜", "铝", "钼", "锂",
                                          "稀土", "钨", "镍", "钴", "锡", "铅", "锌")
_CU_INDUSTRY_EXCLUDE_KEYWORDS: tuple[str, ...] = ("黄金", "白银", "贵金属", "珠宝")


def is_cu_industry(name: str | None) -> bool:
    """该行业是否属于"铜驱动的非贵金属有色系"（f_cu_mom_* 的广播范围）。"""
    if not name:
        return False
    if any(k in name for k in _CU_INDUSTRY_EXCLUDE_KEYWORDS):
        return False
    return any(k in name for k in _CU_INDUSTRY_KEYWORDS)


def build_industry_state(bars_by_symbol: dict[str, pd.DataFrame],
                         industry_map: dict[str, str] | None,
                         fund_flow_df: pd.DataFrame | None = None,
                         valuation_df: pd.DataFrame | None = None,
                         commodity_df: pd.DataFrame | None = None,
                         ) -> dict[str, dict[str, dict[str, float]]]:
    """行业状态字典（P 2026-08-24）：{date: {industry: {特征名: 值}}}。

    背景：f_industry_code 17% gain = 行业贝塔的过去式（不可外推）。本组特征
    用"行业当下状态"替代静态身份——全部由已有数据表派生，零新数据源：
      f_ind_flow_5/20   行业主力净流入强度（每股均值 5/20 日和 ÷ 行业日均
                        成交额同窗和，无量纲）——资金流持续性
      f_ind_newhigh_60  行业内创 60 日新高个股占比——强度结构
      f_ind_rsi14       行业等权 RSI(14) 中位数——超买超卖温度
      f_ind_pb_pct      行业 PB 中位数的 250 日历史分位——相对估值位置
      f_cu_mom_20/60    沪铜主力 20/60 日动量 → 仅广播有色系行业（铜是有色
                        的商品驱动变量；医药/煤炭的覆盖靠行业状态特征 +
                        行业配额机制，见 docs/DESIGN_two_layer.md）。
                        广播范围由 is_cu_industry() 的关键词规则决定，且以
                        industry_map 里实际存在的行业名为准（见上方 _CU_* 注释）。
                        IC 快速验证 2026-08-24：月度 Spearman +0.242，
                        62 个月样本；仅信息特征——A 股账户不交易期货。
    as-of 安全：资金流为 T 日全天数据，盘中周期不可见 → **shift(1)** 只用
    ≤T-1；铜期货收盘与 A 股同步（15:00），盘中同理 **shift(1)**；
    NEWHIGH/RSI/PB 与 f_ret_* 同口径（T 收盘进 T+20 标签，无泄漏）。
    训练/实盘必须同口径构建（训练=全市场长表；实盘=store 近段查询）。
    """
    if not industry_map or not bars_by_symbol:
        return {}
    # 铜特征广播目标：industry_map 里实际存在且命中关键词规则的行业（排序保证
    # 输出确定性——下游 merge 的列序会受字典迭代顺序影响）
    _cu_names = sorted({n for n in set(industry_map.values()) if is_cu_industry(n)})
    parts = []
    parts_amt = []
    for sym, bars in bars_by_symbol.items():
        if (bars is None or bars.empty or "close" not in bars.columns
                or sym == "000300" or sym not in industry_map):
            continue
        parts.append(bars[["trade_date", "close"]].assign(symbol=sym))
        # 2026-10-26：行业资金流强度的分母改用**成交额**（审计 #1），需要 amount
        if "amount" in bars.columns:
            parts_amt.append(bars[["trade_date", "amount"]].assign(symbol=sym))
    if not parts:
        return {}
    close = (pd.concat(parts, ignore_index=True)
             .pivot(index="trade_date", columns="symbol", values="close")
             .sort_index())
    close.index = pd.Index([str(d)[:10] for d in close.index])
    amt = None
    if parts_amt:
        amt = (pd.concat(parts_amt, ignore_index=True)
               .pivot(index="trade_date", columns="symbol", values="amount")
               .sort_index())
        amt.index = pd.Index([str(d)[:10] for d in amt.index])
    ind_of = pd.Series({s: industry_map.get(s, "未知") for s in close.columns},
                       name="industry").rename_axis("symbol")

    def _ind_mean(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.T.join(ind_of).groupby("industry").mean().T

    def _ind_med(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.T.join(ind_of).groupby("industry").median().T

    def _ind_sum(frame: pd.DataFrame) -> pd.DataFrame:
        """行业内**求和**（skipna：只累加当时有效成分）。"""
        return frame.T.join(ind_of).groupby("industry").sum(min_count=1).T

    out: dict[str, dict[str, dict[str, float]]] = {}

    def _put(d: str, ind_name: str, key: str, v) -> None:
        if pd.notna(v):
            out.setdefault(str(d), {}).setdefault(str(ind_name), {})[key] = float(v)

    # ---- NEWHIGH 占比 + RSI 中位（均由 close 派生）----
    # 2026-10-26 修复（Codex 特征审计 #3，**未来函数**）：旧实现
    #   newhigh = close >= close.rolling(60, min_periods=40).max()
    # 对"当时还没上市"或"历史不足 40 根"的股票，rolling.max() 为 NaN →
    # 比较得 False → astype(float)=0 → **仍计入行业分母**。
    # 后果：给某个行业**加入一只未来才上市的股票**，过去某日的"新高占比"
    # 会从 1.0 变成 0.5（审计隔离复现）。这违反"未来数据不能改变历史特征"。
    # 修法：先算"有效成分掩码"（当日该股有收盘且滚动窗口满 40 根），
    # 无效位置置 NaN；_ind_mean 用 groupby.mean(skipna) → 只在有效成分上取均值。
    _nh_win = close.rolling(60, min_periods=40)
    _nh_valid = _nh_win.count().ge(40) & close.notna()
    newhigh = (close >= _nh_win.max()).astype(float).where(_nh_valid)
    nh_by_ind = _ind_mean(newhigh)                        # 行业均值 = 有效成分占比
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    # 2026-10-26 修复（Codex 特征审计 #2）：连续上涨时 avg_loss==0 →
    #   rs = gain / NaN = NaN → 整个行业 RSI 变**缺失**（个股实现却是 100）。
    # 标准 RSI 边界：单边上涨 100、单边下跌 0、全平 50。
    rs = gain / loss.where(loss > 0)
    rsi = (100 - 100 / (1 + rs)).clip(0, 100)
    _warm = gain.notna() & loss.notna()               # 滚动窗口已预热
    rsi = rsi.where(~(_warm & (loss == 0) & (gain > 0)), 100.0)   # 单边上涨
    rsi = rsi.where(~(_warm & (gain == 0) & (loss == 0)), 50.0)   # 全平
    rsi = rsi.where(_warm)                                        # 预热期保持 NaN
    rsi_med = _ind_med(rsi)
    for d in close.index:
        for ind_name, v in nh_by_ind.loc[d].items():
            _put(d, ind_name, "f_ind_newhigh_60", v)
        for ind_name, v in rsi_med.loc[d].items():
            _put(d, ind_name, "f_ind_rsi14", v)

    # ---- 资金流强度（shift(1)：盘中周期不可见 T 日全天资金流）----
    # P（2026-08-25 修复）：原分母用 fund_flow.amount——实测该列 99.7% 为空
    # （M6 回填未含成交额）→ 特征全 NaN 被剔除。改用行业收盘价和作分母：
    # 每股 k 日净流入和 ÷ 每股 k 日收盘价和 = 净流入强度（占价比，无量纲）。
    if fund_flow_df is not None and not fund_flow_df.empty \
            and {"trade_date", "symbol", "main_net"} \
            .issubset(fund_flow_df.columns):
        ff = fund_flow_df[["trade_date", "symbol", "main_net"]].copy()
        ff["trade_date"] = ff["trade_date"].astype(str).str[:10]
        ff = ff[ff["symbol"].isin(ind_of.index)]
        net = (ff.pivot(index="trade_date", columns="symbol",
                        values="main_net").sort_index())
        net.index = pd.Index([str(d)[:10] for d in net.index])
        # 2026-10-26 修复（Codex 特征审计 #1）：**分母错了**。旧实现是
        #   净流入和 ÷ 收盘价和
        # ——注释声称的却是"÷ 行业日均成交额同窗和"。审计隔离复现：把成交额
        # 放大 10 倍特征完全不变，样例算出 81,178.75，而真实净流量/成交额
        # 应为 0.01。这是"量纲算错但仍能训练"的典型（模型只是学了一个
        # 由股价倒数加权的伪强度）。
        # 修法：行业**有效成分净流量之和 ÷ 成交额之和**（都是金额，无量纲）。
        # 2026-10-27 修复（Codex 联合验收 P1-5，**分子分母人口不配对**）：
        # 旧实现 net 与 amount **各自独立**按行业求和 —— 若某股票只有资金流
        # 或只有成交额，分子分母的覆盖人口不同。审计隔离样例：行业一只
        # flow=100/amount=10000 → 0.01；加入第二只 amount=10000 但 flow 缺失的
        # 同业后变成 0.005（被稀释）。未知资金流**不能当零**；反过来若流量全、
        # 成交额缺，强度会被放大。当前生产正存在这种覆盖不对称（sina_raw 无 amount）。
        # 修法：先对**同股票、同日期**做 common-valid mask，再同窗求和，并输出覆盖率。
        if amt is None:
            logger.warning("行业资金流强度：bars 缺 amount 列 → 该特征本次不可用"
                           "（不产出，避免同名不同量）")
            net_sum = None
            amt_sum = None
        else:
            _idx = net.index.union(amt.index)
            _cols = net.columns.union(amt.columns)
            _net_a = net.reindex(index=_idx, columns=_cols)
            _amt_a = amt.reindex(index=_idx, columns=_cols)
            _common = _net_a.notna() & _amt_a.notna()
            net_sum = _ind_sum(_net_a.where(_common))
            amt_sum = _ind_sum(_amt_a.where(_common))
            _n_c = int(_common.to_numpy().sum())
            _n_all = int(((_net_a.notna()) | (_amt_a.notna())).to_numpy().sum())
            logger.info("行业资金流强度：共同有效人口 %d/%d（%.1f%%）——"
                        "分子分母已用同一批成分", _n_c, _n_all,
                        100.0 * _n_c / max(_n_all, 1))
        for k in ((5, 20) if amt_sum is not None else ()):
            flow_sum = net_sum.rolling(k, min_periods=max(2, k // 2)).sum()
            amt_win = amt_sum.reindex(flow_sum.index).rolling(
                k, min_periods=max(2, k // 2)).sum()
            strength = (flow_sum / amt_win.where(amt_win > 0)).shift(1)
            for d, row in strength.iterrows():
                for ind_name, v in row.items():
                    _put(d, ind_name, f"f_ind_flow_{k}", v)

    # ---- 行业 PB 250 日分位 ----
    if valuation_df is not None and not valuation_df.empty \
            and {"trade_date", "symbol", "pb_mrq"}.issubset(valuation_df.columns):
        pv = valuation_df[["trade_date", "symbol", "pb_mrq"]].copy()
        pv["trade_date"] = pv["trade_date"].astype(str).str[:10]
        pv = pv.dropna(subset=["pb_mrq"])
        pv = pv[pv["symbol"].isin(ind_of.index)]
        pb = pv.pivot(index="trade_date", columns="symbol",
                      values="pb_mrq").sort_index()
        pb.index = pd.Index([str(d)[:10] for d in pb.index])
        pb_med = _ind_med(pb)
        # 2026-10-26 修复（Codex 特征审计 #4）：旧 lambda 用含 NaN 的整个窗口
        #   (s.iloc[-1] >= s).mean() —— NaN 比较得 False，**计入分母**。
        # 审计隔离复现：当前 PB 其实是有效历史最高值，却算成 0.48 而非 1.0。
        # 修法：只在**有限值**上算分位；当前值本身缺失则输出 NaN。
        def _pct_rank_valid(s: "pd.Series") -> float:
            cur = s.iloc[-1]
            if pd.isna(cur):
                return float("nan")
            v = s.dropna()
            return float("nan") if len(v) == 0 else float((cur >= v).mean())

        pb_pct = pb_med.rolling(250, min_periods=120).apply(
            _pct_rank_valid, raw=False)
        for d, row in pb_pct.iterrows():
            for ind_name, v in row.items():
                _put(d, ind_name, "f_ind_pb_pct", v)

    # ---- 沪铜动量 → 全行业广播（shift(1)：盘中不可见当日铜收盘）----
    # P（2026-08-24 修正）：铜动量仅广播有色系——铜是有色的商品驱动变量；
    # 医药/煤炭的覆盖靠行业状态特征（全行业 7 列）+ 行业配额机制，
    # 不靠铜（用户澄清：避免模型被推向"只重有色"）。
    if commodity_df is not None and not commodity_df.empty \
            and {"trade_date", "symbol", "close"}.issubset(commodity_df.columns):
        cu = (commodity_df[commodity_df["symbol"] == "CU"]
              [["trade_date", "close"]].dropna().copy())
        if not cu.empty:
            cu["trade_date"] = cu["trade_date"].astype(str).str[:10]
            cu = cu.drop_duplicates("trade_date").set_index("trade_date").sort_index()
            cl = cu["close"].astype(float)
            for k in (20, 60):
                mom = (cl / cl.shift(k) - 1.0).shift(1)   # shift(1) as-of 安全
                for d, v in mom.items():
                    if pd.isna(v):
                        continue
                    for ind_name in _cu_names:
                        _put(d, ind_name, f"f_cu_mom_{k}", v)
    return out


def _add_reversal_cs(df: pd.DataFrame) -> pd.DataFrame:
    """F 阶段（2026-10-29）：行业相对反转 + 非对称负冲击（严格只用 <=T 数据）。

    依据（主板 2024-07~2026-09，533 日，行业中性 20 日前向收益）：
      · rev_5 单因子 IC 0.0409（HAC t 5.59）；行业相对 5 日反转 IC 0.0454（t 4.78）；
      · 控制现役 102008 预测后（逐日截面 rank 残差化）仍有增量 IC 0.021（t 3.5~4.0）；
      · 负向冲击单独（resid_neg_5）增量 IC 0.017（t 2.48）→ 非对称信息。

    行业基准用 f_ind_mom_5（全市场口径 build_industry_momentum，训练/实盘同源），
    标准化用 f_volatility_20·√5 —— 避免只用个股自身波动放大低波股票的噪声。
    """
    _cols = ("f_rev5_indrel", "f_rev5_indrel_z", "f_revneg5_indrel")
    _req = ("f_ret_5", "f_ind_mom_5", "f_volatility_20")
    if df.empty or any(c not in df.columns for c in _req):
        for _c in _cols:
            if _c not in df.columns:
                df[_c] = np.nan
        return df
    _den = (df["f_volatility_20"].astype(float) * np.sqrt(5.0)).replace(0, np.nan)
    _rel = df["f_ret_5"].astype(float) - df["f_ind_mom_5"].astype(float)
    df["f_rev5_indrel"] = -_rel
    df["f_rev5_indrel_z"] = -_rel / _den
    df["f_revneg5_indrel"] = np.maximum(-_rel, 0.0) / _den
    return df


def _add_industry_state(df: pd.DataFrame,
                        industry_map: dict[str, str] | None = None,
                        industry_state_by_date: dict | None = None) -> pd.DataFrame:
    """行业状态列（P 2026-08-24）：七列**总是生成**（无数据 NaN）——列集恒一致。"""
    _cols = ("f_ind_flow_5", "f_ind_flow_20", "f_ind_newhigh_60",
             "f_ind_rsi14", "f_ind_pb_pct", "f_cu_mom_20", "f_cu_mom_60")
    if (not industry_state_by_date or not industry_map
            or df.empty or "symbol" not in df.columns or "date" not in df.columns):
        for _c in _cols:
            df[_c] = np.nan
        return df
    flat = []
    for d, inds in industry_state_by_date.items():
        for ind_name, vals in inds.items():
            rec = {"_d": str(d), "_ind": ind_name}
            rec.update(vals)
            flat.append(rec)
    if not flat:
        for _c in _cols:
            df[_c] = np.nan
        return df
    lut = pd.DataFrame(flat)
    df = df.drop(columns=[c for c in _cols if c in df.columns])
    df["_d"] = df["date"].astype(str).str[:10]
    df["_ind"] = df["symbol"].astype(str).map(industry_map).fillna("未知")
    df = df.merge(lut, left_on=["_d", "_ind"], right_on=["_d", "_ind"], how="left")
    df = df.drop(columns=["_d", "_ind"])
    for _c in _cols:
        if _c not in df.columns:
            df[_c] = np.nan
    return df


def _add_market_state(df: pd.DataFrame,
                      market_state_by_date: dict[str, dict] | None) -> pd.DataFrame:
    """附加市场状态特征（日期级，广播到当日全部行）。

    P（重写）：五列**总是生成**（无数据时全 NaN）——训练/实盘列集恒一致，
    数据有无只影响 NaN 覆盖率。旧实现无数据时不生成列，导致推理列集漂移
    （predict 缺列→XGB 特征名校验失败，曾以"填充补丁"掩盖）。
    market_state_by_date: {date: {ret20, vol20, breadth, zt_count, dispersion}}，
    由调用方用 build_market_state 构造（训练用全市场日线、实盘用快照，均 as-of）。
    """
    # P（2026-08-07 性能）：原地加列 + map join 替代 copy+merge（日期级小表
    # 广播——省一份 5.9M 大帧 copy 和一次全表 merge，训练后处理峰值 -2~3GB）
    for _c in ("f_mkt_ret20", "f_mkt_vol20", "f_mkt_breadth",
               "f_mkt_zt_count", "f_mkt_dispersion", "f_mkt_regime"):
        df[_c] = np.nan
    if not market_state_by_date or df.empty:
        return df
    ms = pd.DataFrame.from_dict(market_state_by_date, orient="index")
    ms.index = ms.index.astype(str)
    rename = {"ret20": "f_mkt_ret20", "vol20": "f_mkt_vol20",
              "breadth": "f_mkt_breadth", "zt_count": "f_mkt_zt_count",
              "dispersion": "f_mkt_dispersion", "regime": "f_mkt_regime"}
    ms = ms.rename(columns={k: v for k, v in rename.items() if k in ms.columns})
    if ms.empty:
        return df
    _dkey = df["date"].astype(str)
    for _c in ("f_mkt_ret20", "f_mkt_vol20", "f_mkt_breadth",
               "f_mkt_zt_count", "f_mkt_dispersion", "f_mkt_regime"):
        if _c in ms.columns:
            df[_c] = _dkey.map(ms[_c])
    return df


def _add_snapshot_features(df: pd.DataFrame,
                           snapshot: pd.DataFrame | None) -> pd.DataFrame:
    """快照特征列（统一生成；无快照/无该股数据 → NaN）。

    P（重写）：列**总是存在**——训练（snapshot=None，全 NaN，模型自动剔除）
    与实盘（当日快照）列集恒一致，根治 predict 缺列补丁。
    """
    df["f_change_pct_today"] = np.nan
    df["f_turnover_today"] = np.nan
    if snapshot is None or snapshot.empty or "symbol" not in snapshot.columns:
        return df
    syms = snapshot["symbol"].astype(str).str.zfill(6)
    chg = pd.to_numeric(snapshot.get("change_pct"), errors="coerce")
    turn = pd.to_numeric(snapshot.get("turnover_rate"), errors="coerce")
    df["f_change_pct_today"] = df["symbol"].astype(str).map(
        dict(zip(syms, chg)))
    df["f_turnover_today"] = df["symbol"].astype(str).map(
        dict(zip(syms, turn)))
    return df


# ---------------------------------------------------------------------------
# 逐日估值特征列（P0，2026-10-23 审计 B）
# ---------------------------------------------------------------------------
# 前 4 列无条件生成（它们在模，列集契约不能动）；`f_ps_ttm` 是"可选列"——
# 生产 `daily_valuation.ps_ttm` **全表 NULL**（6,560,728 行里非空 = 0，实测
# 2026-10-23），旧实现仍无条件生成该列 → 每帧白背一列全 NaN。审计 B 起初
# 怀疑它"混进了模型"，扫描全部 44 个 model artifact 后确认：**它从未入模**
# （`dropna_cols` 覆盖率 0 < 0.5 自然剔除），所以这是纯卫生问题而非正确性问题。
# 改为"源数据无值 → 整列不生成"，源侧一旦回补该列会自动恢复（单调，不需要
# 改配置）。
_VALUATION_COLS: tuple[str, ...] = ("f_pe_ttm", "f_pb_mrq", "f_ps_ttm",
                                    "f_turnover", "f_market_cap_log")
_VALUATION_OPTIONAL_COLS: tuple[str, ...] = ("f_ps_ttm",)
# 需要 ffill 的列（半月频源）；market_cap/turnover 本身日频
_VALUATION_FFILL_COLS: tuple[str, ...] = ("f_pe_ttm", "f_pb_mrq", "f_ps_ttm")
# A2（2026-10-27 t1 数据审计 P0-2）：日频估值列的 **as-of 回退上限**。
# 旧实现 exact-date merge：当日 daily_valuation 断供（10-27 仅 12 行）→ 整列 NaN
# → 推理用训练均值填充，两列最高 gain 特征变常数。改为 backward as-of，
# tolerance=7 自然日 ≈ 最多回退 5 个交易日（跨周末/节假日仍只取 <= 当日的值）。
_VALUATION_ASOF_TOLERANCE_DAYS: int = 7
_VALUATION_ASOF_TOLERANCE_COLS: tuple[str, ...] = ("f_turnover", "f_market_cap_log")


def _source_has_values(valuation_by_symbol: dict[str, pd.DataFrame] | None,
                       col: str) -> bool:
    """源数据里该字段是否存在任何非空值（决定可选特征列是否生成）。

    性能：生产 `ps_ttm` 全 NULL → 最坏情况要扫完全部 5,533 只的 DataFrame。
    先用廉价的 `notna().any()`（numpy 布尔短路）筛，只有确实有非空值时才做
    `to_numeric` 校验，避免每周期多花秒级 CPU。
    """
    for v in (valuation_by_symbol or {}).values():
        if v is None or getattr(v, "empty", True):
            continue
        if col not in getattr(v, "columns", ()):
            continue
        s = v[col]
        if not bool(s.notna().any()):
            continue                       # 廉价短路：整列空
        if pd.to_numeric(s, errors="coerce").notna().any():
            return True
    return False


def _add_valuation(df: pd.DataFrame,
                   valuation_by_symbol: dict[str, pd.DataFrame] | None) -> pd.DataFrame:
    """逐日估值特征（无条件生成 4 列；`f_ps_ttm` 仅当源有值时生成）。

    P（2026-08-13 补数据）：fundamental 表 pe/pb/market_cap 历史全 NULL，估值维度
    缺失；baostock 提供逐日 peTTM/pbMRQ/psTTM/换手率。实证（research/eval_valuation.py）：
    pb_mrq 低市净率价值效应单因子 IC -0.032、模型级 +5% IC。
    """
    emit = [c for c in _VALUATION_COLS
            if c not in _VALUATION_OPTIONAL_COLS
            or _source_has_values(valuation_by_symbol, "ps_ttm")]
    for _c in emit:
        df[_c] = np.nan
    if not valuation_by_symbol or df.empty:
        return df
    parts = []
    for sym, v in valuation_by_symbol.items():
        if v is None or v.empty:
            continue
        v = v.copy()
        v["date"] = pd.to_datetime(v["trade_date"]).dt.strftime("%Y-%m-%d")
        # 源缺列时补 NaN，保证下游列名稳定（旧实现硬取 7 列，源缺列即 KeyError）
        for _need in ("pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate", "market_cap"):
            if _need not in v.columns:
                v[_need] = np.nan
        v = v[["symbol", "date", "pe_ttm", "pb_mrq", "ps_ttm",
               "turnover_rate", "market_cap"]]
        # P（2026-08-13 补市值）：流通市值 log——fundamental.market_cap 全 NULL 的替代，
        # 由新浪 outstanding_share × close 反推。市值是 A 股最强因子之一（小市值效应），
        # 此前因数据缺失无法中性化；log 平滑长尾。
        v["f_market_cap_log"] = np.log(pd.to_numeric(v["market_cap"], errors="coerce"))
        v = v.rename(columns={"pe_ttm": "f_pe_ttm", "pb_mrq": "f_pb_mrq",
                              "ps_ttm": "f_ps_ttm", "turnover_rate": "f_turnover"})
        v = v.drop(columns=["market_cap"])
        if "f_ps_ttm" not in emit:
            v = v.drop(columns=["f_ps_ttm"])
        parts.append(v)
    if not parts:
        return df
    val = pd.concat(parts, ignore_index=True)
    # P（2026-08-13 列名一致性修复）：merge 时左表已初始化 f_* 占位列、右表同名
    # → pandas 自动加 _val 后缀（f_turnover_val），训练侧学到带后缀列名；而实盘
    # FeatureStage 未传 valuation_by_symbol 时走 init-NaN 分支生成无后缀列 → 训练/
    # 推理列名不一致，估值特征在生产全失效。merge 后统一用右表实际值列名（无后缀）。
    out = df.merge(val, on=["symbol", "date"], how="left", suffixes=("", "_val"))
    for _c in emit:
        _suff = f"{_c}_val"
        if _suff in out.columns:
            out[_c] = out[_suff]
            out = out.drop(columns=[_suff])
    # 2026-10-27 04:00 修复（Codex 指令 C1：**估值 as-of 种子丢失**）：
    # 旧实现是 exact merge（on date）后 `groupby("symbol").ffill()` ——
    # 若估值在特征窗口**之前**有值（例如 10-10 PE=12/PB=1.2），而特征帧只留
    # 10-20 / 10-26，merge 当天全 NaN，ffill 在窗口内**找不到种子** → 丢失。
    # 现在改为 **backward as-of 对齐**（pd.merge_asof direction="backward"）：
    #   * 自然带入窗口前最近一条估值（种子）
    #   * 只用 <= 当日的记录 → **未来值不可见**（无前视）
    #   * 每个字段各自 as-of（pe 与 pb 的缺失互不牵连）
    # market_cap/turnover 是日频，仍走 exact merge（不做 as-of 携带）。
    out = out.sort_values(["symbol", "date"], kind="mergesort")
    _ff = [c for c in _VALUATION_FFILL_COLS if c in out.columns
           and c in val.columns]
    if _ff:
        _r = val[["symbol", "date"] + _ff].copy().dropna(subset=_ff, how="all")
        if not _r.empty:
            _r["date"] = pd.to_datetime(_r["date"])
            _l = out[["symbol", "date"]].copy()
            _l["date"] = pd.to_datetime(_l["date"])
            _l["_ord"] = np.arange(len(_l))
            _l = _l.sort_values(["date", "symbol"], kind="mergesort")
            _r = _r.sort_values(["date", "symbol"], kind="mergesort")
            try:
                _m = pd.merge_asof(_l, _r, on="date", by="symbol",
                                   direction="backward")
                _m = _m.sort_values("_ord")
                for _c in _ff:
                    if _c not in _m.columns:
                        continue
                    _asof = pd.to_numeric(_m[_c], errors="coerce") \
                        .to_numpy(dtype="float64")
                    _cur = pd.to_numeric(out[_c], errors="coerce") \
                        .to_numpy(dtype="float64")
                    out[_c] = np.where(np.isnan(_cur), _asof, _cur)
            except Exception as _e:  # noqa: BLE001
                logger.warning("估值 as-of 对齐失败（退回逐 symbol ffill）: %s", _e)
                for _c in _ff:
                    out[_c] = out.groupby("symbol")[_c].ffill()
    # A2（2026-10-27 t1 数据审计 P0-2）：日频估值列（f_turnover / f_market_cap_log）
    # 的 **as-of 回退**。旧实现 exact-date merge：daily_valuation 当日断供
    # （生产 2026-10-27 仅 12/5,524 行）→ 这两列对 99.8% 的行是 NaN → 推理被
    # 训练均值填充（两列 main gain 合计 21.83%）。改为 backward as-of + 最多回退
    # 5 个交易日：仍然只用 <= 当日的记录（无前视），不新增列、不改列名/列集契约。
    _tol = [c for c in _VALUATION_ASOF_TOLERANCE_COLS
            if c in out.columns and c in val.columns]
    if _tol:
        _r2 = val[["symbol", "date"] + _tol].copy().dropna(subset=_tol, how="all")
        if not _r2.empty:
            _r2["date"] = pd.to_datetime(_r2["date"])
            _l2 = out[["symbol", "date"]].copy()
            _l2["date"] = pd.to_datetime(_l2["date"])
            _l2["_ord"] = np.arange(len(_l2))
            _l2 = _l2.sort_values(["date", "symbol"], kind="mergesort")
            _r2 = _r2.sort_values(["date", "symbol"], kind="mergesort")
            try:
                _m2 = pd.merge_asof(
                    _l2, _r2, on="date", by="symbol", direction="backward",
                    tolerance=pd.Timedelta(days=_VALUATION_ASOF_TOLERANCE_DAYS))
                _m2 = _m2.sort_values("_ord")
                for _c in _tol:
                    if _c not in _m2.columns:
                        continue
                    _asof2 = pd.to_numeric(_m2[_c], errors="coerce") \
                        .to_numpy(dtype="float64")
                    _cur2 = pd.to_numeric(out[_c], errors="coerce") \
                        .to_numpy(dtype="float64")
                    out[_c] = np.where(np.isnan(_cur2), _asof2, _cur2)
            except Exception as _e:  # noqa: BLE001
                logger.warning("日频估值 as-of 回退失败（保留 exact merge 结果）: %s",
                               _e)
    return out


def build_market_state_from_db(store, data_version: str, end_date: str,
                               lookback_days: int = 45) -> dict[str, dict]:
    """从 daily_bar 直接算近 N 个交易日**全市场宽度/离散度**（训练同口径）。

    2026-10-26 复核 P0-2 补：实盘 FeatureStage 的现有调用
      `build_market_state(index_bars, sentiment_by_date=..., snapshot=ctx.snapshot, asof_date=...)`
    既**没有 bars_by_symbol**（历史分支不跑），`ctx.snapshot` 又**没有 ts 列**
    （快照分支不跑）→ `f_mkt_breadth` / `f_mkt_dispersion` 在生产恒 NaN
    （两列训练覆盖率 1.0，推理被钉成训练均值 = 因子实盘失效）。

    这里用窄窗口查询补齐：5500 只 × 45 日 ≈ 25 万行，几十毫秒。
    口径与训练完全一致：`close.pct_change()` 的**小数**收益，
    breadth = 上涨占比，dispersion = 截面标准差。
    """
    try:
        dates = [str(r["trade_date"]) for r in store.query(
            "SELECT DISTINCT trade_date FROM daily_bar "
            "WHERE data_version=? AND trade_date<=? "
            "ORDER BY trade_date DESC LIMIT ?",
            (data_version, end_date, int(lookback_days)))]
        if len(dates) < 2:
            return {}
        lo = min(dates)
        rows = list(store.query(
            "SELECT trade_date, symbol, close FROM daily_bar "
            "WHERE data_version=? AND trade_date>=? AND trade_date<=?",
            (data_version, lo, end_date)))
        if not rows:
            return {}
        df = pd.DataFrame(rows)
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df = df[df["close"] > 0]
        df = df.sort_values(["symbol", "trade_date"])
        df["ret"] = df.groupby("symbol")["close"].pct_change()
        g = df.dropna(subset=["ret"]).groupby("trade_date")["ret"]
        out: dict[str, dict] = {}
        for d, x in g:
            if len(x) < 100:
                continue
            out[str(d)] = {"breadth": float((x > 0).mean()),
                           "dispersion": float(x.std())}
        return out
    except Exception:  # noqa: BLE001
        return {}


def build_market_state(index_bars: pd.DataFrame | None = None,
                       bars_by_symbol: dict[str, pd.DataFrame] | None = None,
                       sentiment_by_date: dict | None = None,
                       snapshot: pd.DataFrame | None = None,
                       asof_date: str | None = None) -> dict[str, dict]:
    """按日构造市场状态表（as-of，无未来数据）。

    - ret20/vol20：沪深300 20 日动量/波动（指数日线）
    - breadth/dispersion：当日上涨家数占比 / 涨跌幅离散度
      （实盘=盘中快照，asof_date 供无 ts 列的快照定位日期；
       训练=全市场日线 T 日已实现，口径差异同 f_change_pct_today）
    - zt_count：当日涨停家数（limit_up_pool 情绪快照）
    """
    out: dict[str, dict] = {}
    # P（2026-08-14 方案A 统一口径）：regime 判定与推理侧 detect_regime 完全一致——
    # 此前训练侧 build_market_state 只用指数趋势腿（MA20/60），推理侧 MlStage 用
    # detect_regime 三腿（趋势+宽度+涨停热度，score≥2 bull / ≤-2 bear），一致率仅 65.8%
    # （tr_bull 311 天里仅 130 天推理判 bull）→ 分 regime 模型在生产大量日子被错用。
    # 修复：先逐日算 breadth/zt_avg，再对每个日期调用 detect_regime（单一判法来源）。
    # 注意：历史段 sentiment_by_date 稀疏（涨停池仅近 16 天）→ zt_avg 大多 None，
    # detect_regime 内部对 None 腿自动跳过，语义与推理一致（推理同样可能缺涨停数据）。
    from aiq.signals.regime import detect_regime

    # 1) 先算各日期的 breadth（宽度：实盘快照 / 训练全市场日线，as-of）
    # 2026-10-26 审计 P0-2 修复（两个独立缺陷）：
    #
    # ① **单位差 100 倍**：快照 change_pct 是百分数（3.0），历史分支
    #    close.pct_change() 是小数（0.03），旧实现两边都直接 .std()。
    #    同一组 -3%~+3% 收益：历史 dispersion=0.0197、盘中=1.9667。
    #    六个在役模型都用 f_mkt_dispersion，训练分布均值≈0.0272/std≈0.0064，
    #    盘中输入 1.97 经缩放截断后落到边界 → 该特征实盘等于失效。
    #    修法：快照归一化为小数（/100）再求 std。
    #
    # ② **快照顶掉历史 + 日期错位**：旧实现 `if snap_ok: ... elif bars_by_symbol:`
    #    使盘中永不走历史分支；且快照无 ts 时 d0 回退成 asof_date（上一完整交易日），
    #    把**今天**的市场状态写进**昨日**行 → 训练/实盘日期语义不一致。
    #    修法：历史分支始终计算（基础），快照只写自己的真实日期且不覆盖历史值。
    snap_ok = snapshot is not None and not snapshot.empty
    if bars_by_symbol:
        frames = []
        for _s, b in bars_by_symbol.items():
            if b is None or b.empty:
                continue
            bb = b.copy()
            bb["trade_date"] = pd.to_datetime(bb["trade_date"]).dt.strftime("%Y-%m-%d")
            bb["ret"] = bb["close"].astype(float).pct_change()
            frames.append(bb[["trade_date", "ret"]])
        if frames:
            allr = pd.concat(frames, ignore_index=True)
            g = allr.groupby("trade_date")["ret"]
            for d, (br, dp) in g.agg([lambda x: float((x > 0).mean()), "std"]).iterrows():
                rec = out.setdefault(str(d), {})
                rec["breadth"] = float(br)
                if not np.isnan(dp):
                    rec["dispersion"] = float(dp)
    # 快照分支（修复后）：单位归一化为小数，写入快照自己的日期，不覆盖历史值。
    if snap_ok:
        d0 = None
        if "ts" in snapshot.columns:
            try:
                _ts0 = pd.to_datetime(snapshot["ts"].iloc[0])
                if pd.notna(_ts0):
                    d0 = str(_ts0.date())
            except Exception:  # noqa: BLE001
                d0 = None
        # 无 ts 时不回退 asof_date —— 否则又把今天的状态写进昨日行
        if d0:
            chg = pd.to_numeric(snapshot.get("change_pct"), errors="coerce").dropna()
            if len(chg) > 10:
                rec = out.setdefault(d0, {})
                rec.setdefault("breadth", float((chg > 0).mean()))
                if "dispersion" not in rec:
                    rec["dispersion"] = float(chg.std() / 100.0)
    # 2) 先算各日期 zt_count（涨停家数，from sentiment_by_date）
    zt_series: dict[str, float] = {}
    if sentiment_by_date:
        for d, syms in sentiment_by_date.items():
            n = sum(1 for f in syms.values() if f.get("f_is_zt"))
            if n:
                zt_series[str(d)] = float(n)
                out.setdefault(str(d), {})["zt_count"] = float(n)
    # 3) 逐日 regime：用 detect_regime（单一判法），输入 asof 指数 + 当日宽度 + 近20日涨停均值
    if index_bars is not None and len(index_bars) >= 70:
        idx = index_bars.copy()
        idx["trade_date"] = pd.to_datetime(idx["trade_date"]).dt.strftime("%Y-%m-%d")
        idx = idx.sort_values("trade_date").reset_index(drop=True)
        c = idx["close"].astype(float)
        ret20 = c.pct_change(20)
        vol20 = c.pct_change().rolling(20).std()
        _ma20 = c.rolling(20).mean()
        _ma60 = c.rolling(60).mean()
        # 涨停近 20 日均值（as-of：只用 <= d 的 zt_count）
        zt_dates = sorted(zt_series.keys())
        zt_arr = np.array([zt_series[d] for d in zt_dates])
        for i, d in enumerate(idx["trade_date"]):
            rec: dict = {}
            if not np.isnan(ret20.iloc[i]):
                rec["ret20"] = float(ret20.iloc[i])
            if not np.isnan(vol20.iloc[i]):
                rec["vol20"] = float(vol20.iloc[i])
            # as-of 涨停均值（d 及之前最近 20 个有涨停数据的日期）
            zt_avg = None
            pos = np.searchsorted(np.array(zt_dates, dtype="datetime64[D]"),
                                  np.datetime64(d, "D"), side="right") - 1
            if pos >= 0:
                _w = zt_arr[max(0, pos - 19):pos + 1]
                zt_avg = float(np.mean(_w)) if len(_w) >= 5 else None
            # 宽度：优先当日计算值，否则用 bars_by_symbol 的当日值（循环内已填）
            br = out.get(d, {}).get("breadth")
            # 调用 detect_regime（与推理侧同一判法）
            reg = detect_regime(idx.iloc[:i + 1], breadth=br, zt_avg=zt_avg)
            rec["regime"] = {"bull": 1.0, "neutral": 0.0, "bear": -1.0}[reg]
            out[str(d)] = {**out.get(d, {}), **rec}
    return out


def compute_features(asof: datetime, view: PointInTimeView,
                     universe: Sequence[str], feature_version: str,
                     workers: int | None = None,
                     sentiment_by_date: dict | None = None,
                     industry_map: dict[str, str] | None = None,
                     market_state_by_date: dict[str, dict] | None = None,
                     valuation_by_symbol: dict[str, pd.DataFrame] | None = None,
                     industry_momentum_by_date: dict | None = None,
                     industry_state_by_date: dict | None = None) -> pd.DataFrame:
    """单决策点特征（P 重写）：bulk 的当日切片——训练/实盘同一实现，列集恒一致。

    根因：旧版逐点实现与批量实现是两套代码，快照/市场状态列生成条件不同，
    导致推理列集漂移（predict 缺列→XGB 校验失败→以填充补丁掩盖）。
    重写后唯一入口是 compute_features_bulk（含统一列集），此处只做切片。
    P（2026-08-13 估值透传）：实盘也必须传 valuation_by_symbol——否则估值特征
    走 init-NaN 分支（列集虽一致但全 NaN，估值因子实盘失效）。
    P（2026-08-21 M4 行业动量透传）：同估值逻辑——实盘必须传
    industry_momentum_by_date（FeatureStage 用 store 全市场近 130 自然日构建），
    否则列全 NaN、行业动量因子实盘失效。
    P（2026-08-24 行业状态透传）：同上——实盘必须传 industry_state_by_date。
    """
    snapshot = view.snapshot()
    bars_map = view.bars_bulk_map(universe)
    fund_map = view.fundamentals_bulk_map(list(bars_map.keys()))
    index_bars = view.market_index("000300")
    df = compute_features_bulk(
        bars_map, fund_map, feature_version, index_bars=index_bars,
        industry_map=industry_map, sentiment_by_date=sentiment_by_date,
        market_state_by_date=market_state_by_date, snapshot=snapshot,
        valuation_by_symbol=valuation_by_symbol,
        industry_momentum_by_date=industry_momentum_by_date,
        industry_state_by_date=industry_state_by_date,
        # 只需决策日前后窗口（截面分位在当日切片上计算，与全史一致）
        min_date=(pd.Timestamp(asof) - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    d_today = asof.date().isoformat()
    if df.empty:
        return df
    return df[df["date"].astype(str) == d_today].reset_index(drop=True)


def _neutralize_snapshot_features(df: pd.DataFrame) -> pd.DataFrame:
    """快照特征横截面中性化（8-3 横跳治本）：f_change_pct_today/f_turnover_today
    减当日全市场均值——模型输出对市场整体涨跌敏感导致原始分分布随时段漂移，
    相对分位随之剧变（实测 605566 两时点原始分 0.2529 不变但归一化 0.998→0.006）。
    中性化后模型学的是相对市场的强弱而非市场整体状态，跨时段稳定。
    注意：训练与实盘同一实现（防实现偏斜），需重训后生效。"""
    if df.empty:
        return df
    for col in ("f_change_pct_today", "f_turnover_today"):
        if col in df.columns:
            m = df.groupby("date")[col].transform("mean")
            df[col] = (df[col] - m).astype("float32")
    return df



def _add_legacy_cross_sectional(df: pd.DataFrame,
                                industry_map: dict[str, str] | None = None) -> pd.DataFrame:
    """兼容旧模型的特征：生成已弃用的 f_cs_* / f_cs_ind_* 列。

    新训练/实盘不再使用这些列；仅回测/回放需要让 2026-08-12 之前训练的
    历史模型按训练时口径预测，否则旧模型缺列后只能用训练均值填充。
    """
    if df.empty:
        return df
    _feats = [c for c in feature_columns(df)
              if c not in ("f_industry_code", "f_mkt_regime")]
    _dkey = df["date"].astype(str)
    _cs_parts = {}
    for _c in _feats:
        if _c in df.columns:
            _cs_parts[f"f_cs_{_c}"] = df.groupby(_dkey)[_c].rank(pct=True)
    if industry_map:
        _ind = df["symbol"].astype(str).map(industry_map).fillna("未知")
        for _c in _INDUSTRY_NEUTRAL_COLS:
            if _c in df.columns:
                _legacy_name = _c[2:] if _c.startswith("f_") else _c
                _cs_parts[f"f_cs_ind_{_legacy_name}"] = (
                    df.groupby([_dkey, _ind])[_c].rank(pct=True))
    if _cs_parts:
        df = pd.concat([df, pd.DataFrame(_cs_parts, index=df.index)], axis=1)
    return df


def _to_float32(df: pd.DataFrame) -> pd.DataFrame:
    """数值列统一转 float32（大表内存减半；symbol/date 等非数值列不动）。"""
    if df.empty:
        return df
    num_cols = [c for c in df.columns
                if c not in ("symbol", "date") and df[c].dtype.kind in "fiub"]
    if num_cols:
        df[num_cols] = df[num_cols].astype("float32")
    return df


def _fund_lookup(fund: pd.DataFrame | None):
    """预构建公告日 as-of 查找表：返回 (announce_dates, raw_rows)。

    不再为每行预计算 features（原实现对每股 ~36 行各调一次 features，
    而实际只取最新公告行）——改为存原始行，_fund_asof_fast 命中后再算。

    P（2026-09-10 修复 roe 遮蔽根因）：入库前对基本面各字段做**逐字段前向填充**
    （f_ffill）——as-of 语义是"每字段各自取最近一次已公告的非空值"，而非
    "取最新公告行的各字段"。fundamental 表混存财务行（roe 有值）与每日估值行
    （roe=None），估值行 announce_date 更新会遮住财报的 roe；前向填充后，
    任一行已携带"截至该行各字段的最新有效值"，单行取出即为正确 as-of 结果。
    """
    if fund is None or fund.empty:
        return None
    f = fund.sort_values("announce_date", kind="stable").reset_index(drop=True)
    fcols = [c for c, _ in _fund._FUND_COLS if c in f.columns]
    if fcols:
        f = f.copy()
        f[fcols] = (f[fcols].apply(pd.to_numeric, errors="coerce")
                    .ffill())
    announce = pd.to_datetime(f["announce_date"]).values
    raw = [r for _, r in f.iterrows()]
    return announce, raw


def _fund_asof_fast(lookup, date: str) -> dict:
    if lookup is None:
        return {}
    announce, raw_rows = lookup
    pos = int(np.searchsorted(announce, np.datetime64(date), side="right")) - 1
    if pos < 0:
        return {}
    return _fund.features(raw_rows[pos].to_frame().T)


def _raw_rows_from_fb(symbol: str, fb: pd.DataFrame, lookup, index_map: dict,
                      min_date: str | None = None) -> list[dict]:
    """features_bulk 输出 → 原始特征行（不含横截面/情绪/行业内分位后处理）。
    min_date: 只保留 date >= min_date 的行（实盘单决策点切片用）。"""
    dates = pd.to_datetime(fb["trade_date"]).dt.strftime("%Y-%m-%d").tolist()
    out: list[dict] = []
    for i, r in enumerate(fb.itertuples(index=False)):
        if min_date is not None and dates[i] < min_date:
            continue
        row = {"symbol": symbol, "date": dates[i],
               **{c: (None if pd.isna(v) else float(v))
                  for c, v in r._asdict().items() if c != "trade_date"}}
        row.update({f"f_{k}": v for k, v in _fund_asof_fast(lookup, dates[i]).items()})
        _add_relative(row, dates[i], index_map)
        out.append(row)
    return out


def _bulk_one_serial(symbol: str, bars: pd.DataFrame | None,
                     fund: pd.DataFrame | None, index_map: dict,
                     min_date: str | None = None) -> list[dict]:
    """单只股票的批量特征行（串行实现，显式传参）。"""
    if bars is None or bars.empty or symbol == "000300":
        return []
    fb = _tech.features_bulk(bars)
    if fb.empty:
        return []
    return _raw_rows_from_fb(symbol, fb, _fund_lookup(fund), index_map, min_date=min_date)


# P（2026-08-12 ReviewFeatures P2）：incremental.py 的 _drop_polluted/
# _normalize_bars 直接影响 raw 特征值——清洗/归一化变更必须使缓存失效
_FEATURE_SRC_FILES = ("pipeline.py", "technical.py", "fundamental.py", "incremental.py")


def _data_fingerprint(bars_by_symbol: dict) -> str:
    """输入数据的指纹：标的数 | 总行数 | 最大交易日 | **内容取样哈希**。

    P0-2（2026-10-25）：缓存键原先只有 `data_version | 特征源码 mtime`，**不含
    数据内容**。补齐数据后缓存不会失效——把指数 000300 复制进 v2 后训练仍复用
    旧缓存，三个特征永远不出现，直到手工删缓存。

    2026-10-26 复核（第一性原理评估第 4 条）：上一版指纹是
    `标的数|总行数|最大交易日`——**价格修订而数量/日期不变时不会失效**。
    隔离复现中修订价格后缓存没更新，重算却得到不同收益特征。
    现在对每只股票再取样 **首/中/尾三个收盘价** 一起哈希：
      - 复权重算会改写历史价格 → 首/中取样点必然变化 → 捕获；
      - 仍只遍历股票数（几千次），不遍历千万行，构建缓存时开销可忽略。
    """
    import hashlib as _hl

    n_sym = n_rows = 0
    dmax = ""
    _h = _hl.md5()
    for _s, _b in sorted((bars_by_symbol or {}).items()):
        if _b is None or len(_b) == 0:
            continue
        n_sym += 1
        n_rows += len(_b)
        try:
            _m = str(_b["trade_date"].max())[:10]
            if _m > dmax:
                dmax = _m
            # 2026-10-26 复核（第 2 轮）：取样 3 个收盘价的版本仍会漏掉
            # "只改中间某日"和"只改开盘价"的修订。改为**整列字节流哈希**：
            # 对 close + open 两列各 7.7M 个 float32 ≈ 120MB，约 0.2~0.5 秒，
            # 缓存构建本身要几分钟，这点开销可忽略，但能捕获**任何**价格修订。
            # NaN 的 float32 位模式是确定的（0x7fc00000），不会造成指纹抖动。
            _h.update(f"{_s}|{len(_b)}|{_m}|".encode())
            # 2026-10-26 复核（第 3 轮）：上一版只哈希 close+open，审计指出
            # **最高价/最低价/成交量**的修订仍会漏。这些列直接参与技术特征
            # （f_high_/f_low_/f_hl_/f_vol_*/f_amihud 等），漏检会让缓存与数据
            # 不一致。现在哈希全部 OHLCV 列（含 amount 若存在）。
            # 全市场 ≈ 5 列 × 7.7M float32 ≈ 150MB，哈希约 0.3~0.6 秒，可接受。
            for _col in ("open", "high", "low", "close", "volume", "amount"):
                if _col in _b.columns:
                    _arr = pd.to_numeric(_b[_col], errors="coerce")\
                        .to_numpy(dtype="float32")
                    _h.update(_arr.tobytes())
        except Exception:  # noqa: BLE001
            _h.update(f"{_s}|err".encode())
    return f"{n_sym}|{n_rows}|{dmax}|{_h.hexdigest()[:16]}"


def _valuation_fingerprint(val_by_symbol) -> str:
    """daily_valuation 内容指纹（2026-10-27）。

    ## 为什么必须加

    缓存键此前 = `_data_fingerprint(daily_bar) + "|f:" + _fund_fingerprint(fundamental)`，
    **daily_valuation 完全不在指纹里**。于是修正 turnover_rate 量纲
    （2026-08-17 起从 2.9 改成 0.029，差 100 倍）后，缓存**没有失效**，
    重训直接复用了污染特征 —— 实测两次训练的 rank_ic **逐位完全相同**
    （0.126127 / 0.128322 / 0.127031 / 0.144615 …），等于白跑 90 分钟。

    pe/pb/ps/turnover/market_cap 任一列被修订都会改变 f_pe_ttm / f_pb_mrq /
    f_ps_ttm / f_turnover / f_market_cap_log 的取值 → 必须让缓存作废。

    与 _fund_fingerprint 同样只遍历股票数（几千次），开销可忽略。
    """
    import hashlib as _hl
    _h = _hl.md5()
    _cols = ("pe_ttm", "pb_mrq", "ps_ttm", "turnover_rate", "market_cap")
    for _s, _v in sorted((val_by_symbol or {}).items()):
        if _v is None or len(_v) == 0:
            continue
        _h.update(str(len(_v)).encode())
        for _c in _cols:
            if _c in _v.columns:
                _arr = pd.to_numeric(_v[_c], errors="coerce").to_numpy(dtype="float64")
                _h.update(_arr.tobytes())
    return _h.hexdigest()



def _fund_fingerprint(fund_by_symbol: dict) -> str:
    """财务数据内容指纹（2026-10-26，Codex 特征审计 四.5）。

    问题：缓存键 = data_version | 特征源码 mtime，侧车指纹 = 日线内容；**两者
    都不含财务数据内容**。于是源 ROE 从 1 改为 99 后，缓存仍返回 1（审计隔离
    复现），重算才返回 99。财务修订由公告驱动、不改变日线 → 必须纳入失效判据。

    用 `pd.util.hash_pandas_object` 对每只股票的财务帧整体哈希（列+索引+值），
    仍是 O(股票数×财务行数)，财务帧很小，开销可忽略。
    """
    import hashlib as _hl
    h = _hl.md5()
    for sym, f in sorted((fund_by_symbol or {}).items()):
        if f is None or len(f) == 0:
            continue
        try:
            hv = pd.util.hash_pandas_object(f, index=True).to_numpy(dtype="uint64")
            h.update(str(sym).encode())
            h.update(hv.tobytes())
        except Exception:  # noqa: BLE001
            h.update(f"{sym}|err".encode())
    return h.hexdigest()[:16]


def _fp_sidecar(cache_path) -> "Path":
    from pathlib import Path as _P
    return _P(str(cache_path) + ".datafp")


def feature_cache_path(data_dir, data_version: str) -> "Path":
    """特征缓存文件路径：键 = 数据版本 + 特征代码 mtime（改特征自动失效）。

    不含训练窗口（缓存覆盖全历史，增量追加新日期，训练按窗口切分）。
    """
    import hashlib as _hl
    from pathlib import Path as _Path
    here = _Path(__file__).resolve().parent
    _fc_src = "".join(
        str((here / f).stat().st_mtime) if (here / f).exists() else "0"
        for f in _FEATURE_SRC_FILES)
    key = _hl.md5(f"{data_version}|{_fc_src}".encode()).hexdigest()[:16]
    return _Path(data_dir) / "cache" / f"features_{key}.pkl"


# ---------------------------------------------------------------------------
# 日内「日频特征」缓存（P1 提效，2026-10-27）
# ---------------------------------------------------------------------------
# 生产实测：单次 cycle ~8 分钟，其中 ~6 分钟耗在特征阶段（bars_bulk_map +
# 行业/市场状态 + compute_features 全市场重算）。而**同一交易日的第 2~4 个
# 盘中周期**里 asof（上一完整交易日 15:00）与源表都没变 → compute_features
# 的结果逐位相同，却每周期重算一遍。
#
# 这里缓存 compute_features 的产物（已切片到 asof 当日、覆盖 ctx.universe）：
#   * 缓存键 = (asof, data_version, FEATURE_CONTRACT_VERSION, daily_bar 最大日期,
#     源表指纹, universe 指纹, 特征相关配置指纹)；任一变化即失效重算；
#   * **盘中快照列不进缓存**：落盘前把 f_change_pct_today / f_turnover_today
#     置 NaN，命中后用当前周期快照重算（_add_snapshot_features + 中性化）；
#   * 滚动保留最近 LIVE_FEATURE_CACHE_KEEP 份（按 asof 新→旧），防占满磁盘。
#
# 正确性不变量：命中帧与重算帧必须逐位一致（tests/test_live_feature_cache.py
# 用 pandas.testing.assert_frame_equal 锁住）。任何缓存异常 → 按未命中重算，
# 不允许因缓存本身让周期失败。
LIVE_FEATURE_CACHE_PREFIX = "live_features_"
LIVE_FEATURE_CACHE_KEEP = 5
# 盘中快照类特征：不缓存（每次用当前快照重算）
LIVE_SNAPSHOT_COLS: tuple[str, ...] = ("f_change_pct_today", "f_turnover_today")

# 参与指纹的源表（表名, 时间列, 是否带 data_version 列, 窗口自然日上限）。
# **窗口化**（2026-10-28 实盘未命中修复 B）：只统计 [asof-N, asof] 的行，
# 历史回填/清理旧行不再导致无谓 miss（旧实现 count(*) 全表 → 回填旧数据必 miss）。
# N 取"该表在特征里被读到的最大回看"：daily_bar 由 compute_features 的
# bars_bulk_map(lookback=600 自然日) 决定 → 620；daily_valuation 还要供
# f_ind_pb_pct 的 3 年（365*v_years）分位窗口 → 1100；fund_flow/行业状态 130
# 自然日 → 150；limit_up_pool/lhb 只当天/近 10 日情绪 → 30。fundamental 的
# 字段是**逐字段 ffill**（会一直往后带），故只做 announce_date<=asof 上界、
# 不设下界（表仅 42.8 万行，成本 0.14s，可忽略）。
_LIVE_FP_WINDOW_DAYS: dict[str, int] = {
    "daily_bar": 620,
    "daily_valuation": 1100,
    "fundamental": 0,          # 0 = 不设下界（只卡 <= asof）
    "fund_flow_daily": 150,
    "limit_up_pool": 30,
    "lhb_record": 30,
}
_LIVE_FP_TABLES: tuple[tuple[str, str, bool], ...] = (
    ("daily_bar", "trade_date", True),
    ("daily_valuation", "trade_date", True),
    ("fundamental", "announce_date", True),
    ("fund_flow_daily", "trade_date", False),
    ("limit_up_pool", "trade_date", False),
    ("lhb_record", "trade_date", False),
)


# 2026-10-29（数据修复根因）：daily_bar 指纹必须含 **amount 缺失数**。
# 事故：指纹只算 COUNT(*)+MAX(date)，而 amount 回填/被日更清零**只改内容不改
# 行数/日期** → 指纹不变 → 实盘特征缓存命中旧帧，f_amt_z20/60 整列 NaN 被
# 训练均值填充（13:00 周期实测 ERROR）。加上缺失数后，回填/断供都会使缓存失效。
_LIVE_FP_EXTRAS: dict[str, str] = {
    "daily_bar": "SUM(CASE WHEN amount IS NULL THEN 1 ELSE 0 END)",
}


# 指纹进程内 memo：键 = 主库/WAL 文件的 (size, mtime_ns) + data_version。
# 动机（2026-10-27 实测，生产库 5GB）：6 张表的 COUNT(*) 热态合计 ~5.8s、冷态
# ~49s。同日第 2~4 个周期 / replay 逐日回放时源表根本没变，不该反复扫全表；
# 文件 stat 变化 ⇒ 一定有写入 ⇒ 重算完整指纹。memo 只影响"是否重算指纹"，
# 写进缓存键的仍是 count+max 的内容哈希。
_LIVE_FP_MEMO: dict[str, object] = {}


def live_source_hints(store) -> dict:
    """数据文件写入指纹（廉价）：(db, -wal, -shm) 的 size + mtime_ns。

    任何写入（含其他进程/回填）都会改变 WAL 或主库的 size/mtime → 提示"源可能
    变了"；配合 count+max 指纹使用：hints 不变 → 直接复用上次指纹（省 ~5.8s/次），
    hints 变化 → 重算完整指纹判断是否真的变了。
    """
    from pathlib import Path as _P
    _db = getattr(store, "db_path", None)
    if not _db:
        return {}
    _out: dict[str, tuple[int, int]] = {}
    for _tag, _suffix in (("db", ""), ("wal", "-wal"), ("shm", "-shm")):
        try:
            _st = _P(str(_db) + _suffix).stat()
            _out[_tag] = (int(_st.st_size), int(_st.st_mtime_ns))
        except Exception:  # noqa: BLE001
            _out[_tag] = (0, 0)
    return _out


def live_feature_fingerprint(store, data_version: str,
                             asof=None) -> str:
    """源表内容指纹：每表在 **[asof-N, asof] 窗口内** 的 COUNT(*) + MAX(date)。

    2026-10-27 P1 日频特征缓存；2026-10-28 实盘未命中修复：
      * **窗口化**（N 见 _LIVE_FP_WINDOW_DAYS）：只统计特征真正会读到的区间，
        清理/回填窗口外旧行不再让缓存无谓失效；
      * asof=None 时退回全表（单测/无 asof 场景），语义与旧版一致；
      * 单表查询失败按 "err" 计入（宁可失效，不可误命中）；
      * 进程内 memo（键含文件 stat + data_version + asof）命中时不重复扫表。
    """
    import hashlib as _hl
    _asof = "" if asof is None else str(pd.Timestamp(asof).strftime("%Y-%m-%d"))
    _hints = live_source_hints(store)
    _memo_key = ""
    if _hints:
        _memo_key = "|".join(f"{k}={v[0]},{v[1]}"
                             for k, v in sorted(_hints.items()))
        _memo_key += f"|dv={data_version}|asof={_asof}"
        if _LIVE_FP_MEMO.get("k") == _memo_key:
            return str(_LIVE_FP_MEMO.get("v") or "")
    parts: list[str] = []
    for _tbl, _col, _has_dv in _LIVE_FP_TABLES:
        _conds: list[str] = []
        _params: list[object] = []
        if _has_dv:
            _conds.append("data_version=?")
            _params.append(str(data_version))
        if _asof:
            _days = int(_LIVE_FP_WINDOW_DAYS.get(_tbl, 0) or 0)
            if _days > 0:
                _conds.append(f"{_col} >= ?")
                _params.append((pd.Timestamp(_asof)
                                - pd.Timedelta(days=_days)).strftime("%Y-%m-%d"))
            _conds.append(f"{_col} <= ?")
            _params.append(_asof)
        _where = (" WHERE " + " AND ".join(_conds)) if _conds else ""
        _extra = _LIVE_FP_EXTRAS.get(_tbl)
        _sel = f"SELECT COUNT(*) AS n, MAX({_col}) AS mx"
        _sel += f", {_extra} AS x" if _extra else ""
        try:
            _row = store.query_one(
                f"{_sel} FROM {_tbl}{_where}",
                tuple(_params)) or {}
            _part = (f"{_tbl}:{int(_row.get('n') or 0)}:"
                     f"{_row.get('mx') or ''}")
            if _extra:
                _part += f":{int(_row.get('x') or 0)}"
            parts.append(_part)
        except Exception as _e:  # noqa: BLE001
            logger.warning("特征缓存指纹查询失败 %s: %s", _tbl, _e)
            parts.append(f"{_tbl}:err")
    _fp = _hl.md5("|".join(parts).encode()).hexdigest()[:16]
    if _memo_key:
        _LIVE_FP_MEMO.update({"k": _memo_key, "v": _fp})
    return _fp


def live_feature_universe_fp(universe: Sequence[str]) -> str:
    """**稳定宇宙**指纹（instrument+profile boards；main/star 不串读）。

    2026-10-28 实盘未命中修复 A：缓存键里**不再包含实时快照 universe**（价格/
    市值/涨跌停过滤让成员在 2261~2300 间漂移 → 每周期必 miss）。改为对
    "instrument 在册 + 当前 profile boards" 的稳定股票池取指纹；快照成员变化
    只影响命中后的切片，不影响缓存键。
    """
    import hashlib as _hl
    raw = ",".join(sorted(str(s) for s in (universe or [])))
    return _hl.md5(raw.encode()).hexdigest()[:8]


def live_feature_cache_key(asof, data_version: str, contract_version: str,
                           bars_max_date: str, fingerprint: str,
                           stable_universe_fp: str = "",
                           config_fp: str = "") -> str:
    """缓存键：(asof, dv, 契约版本, 日线末日, 窗口指纹, **稳定宇宙**, 配置) → md5[:16]。

    注意：stable_universe_fp 是**稳定宇宙**（instrument+profile boards）的指纹，
    **不是**实时快照 universe —— 后者每周期的成员漂移会让缓存永不命中。
    """
    import hashlib as _hl
    raw = "|".join([
        pd.Timestamp(asof).strftime("%Y-%m-%dT%H:%M"),
        str(data_version or ""),
        str(contract_version or ""),
        str(bars_max_date or "")[:10],
        str(fingerprint or ""),
        str(stable_universe_fp or ""),
        str(config_fp or ""),
    ])
    return _hl.md5(raw.encode()).hexdigest()[:16]


def live_feature_cache_components(asof, data_version: str,
                                  contract_version: str,
                                  bars_max_date: str, fingerprint: str,
                                  stable_universe_fp: str = "",
                                  config_fp: str = "",
                                  stable_size: int = 0,
                                  universe_size: int = 0) -> str:
    """命中/未命中日志用的键分量字符串（2026-10-28 修复 C：定位哪个分量变了）。"""
    return ("|".join([
        f"asof={pd.Timestamp(asof).strftime('%Y-%m-%dT%H:%M')}",
        f"dv={data_version}",
        f"contract={contract_version}",
        f"bar_max={str(bars_max_date or '')[:10]}",
        f"fp={fingerprint}",
        f"stable_univ={stable_universe_fp}({int(stable_size)})",
        f"univ={int(universe_size)}",
        f"cfg={config_fp}",
    ]))


def live_feature_cache_path(cache_dir, key: str):
    """缓存文件路径：<cache_dir>/live_features_<key>.pkl。"""
    from pathlib import Path as _Path
    return _Path(cache_dir) / f"{LIVE_FEATURE_CACHE_PREFIX}{key}.pkl"


def _to_portable_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """把 pandas 扩展 dtype（str/string/category/pyarrow）转成 numpy/object。

    2026-10-28 部署事故：pandas 3 的 str dtype 由 pyarrow 支撑，pickle 落盘后
    加载需要 pyarrow；打包版为体积/稳定性已排除 pyarrow → 生产读缓存直接报
    "No module named 'pyarrow'"，热周期退化回全量重算（缓存等于没开）。
    落盘前统一转便携 dtype：缓存只存数值 + object 字符串，任何环境都能读。
    """
    _out = df.copy(deep=False)
    for _c in _out.columns:
        _dt = str(_out[_c].dtype)
        if _dt in ("str", "string", "category") or "pyarrow" in _dt:
            _out[_c] = _out[_c].astype(object)
    return _out


def save_live_feature_cache(cache_path, features: pd.DataFrame, *,
                            key: str, asof: str,
                            feature_version: str = "",
                            context: dict | None = None,
                            known_missing: Sequence[str] | None = None,
                            ) -> None:
    """落盘一份日频特征缓存（原子写；快照列置 NaN —— 快照不进缓存）。

    2026-10-28（P1 增量补算）：额外持久化
      * context：{asof 日的 market_state / industry_momentum / industry_state}，
        缺口股票补算时复用（否则重建行业状态/市场状态要几十秒，热周期无法 <2s）；
      * known_missing：本 key 下"补算后仍无行"的股票（新上市/无K线）——下次命中
        直接视为已覆盖，避免每周期重复补算。
    """
    import pickle
    from pathlib import Path as _Path
    _p = _Path(cache_path)
    _p.parent.mkdir(parents=True, exist_ok=True)
    _frame = _to_portable_dtypes(features)
    for _c in LIVE_SNAPSHOT_COLS:          # 快照特征不缓存
        if _c in _frame.columns:
            _frame[_c] = np.nan
    _ctx = {}
    for _k, _v in (context or {}).items():  # context 内的 DataFrame 同样要便携化
        _ctx[_k] = _to_portable_dtypes(_v) if isinstance(_v, pd.DataFrame) else _v
    _payload = {
        "key": str(key),
        "asof": str(asof)[:10],
        "feature_version": str(feature_version or ""),
        "rows": int(len(_frame)),
        "cols": list(_frame.columns),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "context": _ctx,
        "known_missing": sorted(str(s) for s in (known_missing or [])),
        "frame": _frame,
    }
    _tmp = _p.with_suffix(_p.suffix + ".tmp")
    with open(_tmp, "wb") as _f:
        pickle.dump(_payload, _f, protocol=pickle.HIGHEST_PROTOCOL)
    _tmp.replace(_p)                       # 原子替换：进程被杀不留半个文件


def load_live_feature_cache_payload(cache_path, *, key: str) -> dict | None:
    """读取完整 payload（frame + context + known_missing）；不存在/键不符/损坏 → None。"""
    import pickle
    from pathlib import Path as _Path
    _p = _Path(cache_path)
    if not _p.exists():
        return None
    try:
        with open(_p, "rb") as _f:
            _payload = pickle.load(_f)
        if not isinstance(_payload, dict):
            return None
        if str(_payload.get("key")) != str(key):
            return None                    # 键不符（hash 截断/手工改名）→ 不串读
        _frame = _payload.get("frame")
        if not isinstance(_frame, pd.DataFrame) or _frame.empty:
            return None
        return _payload
    except Exception as _e:  # noqa: BLE001
        logger.warning("日频特征缓存读取失败（按未命中原样重算）: %s", _e)
        return None


def load_live_feature_cache(cache_path, *, key: str) -> pd.DataFrame | None:
    """读取缓存帧（兼容旧调用）；不存在/键不符/损坏 → None。"""
    _payload = load_live_feature_cache_payload(cache_path, key=key)
    if _payload is None:
        return None
    _frame = _payload.get("frame")
    return _frame if isinstance(_frame, pd.DataFrame) else None


def prune_live_feature_cache(cache_dir,
                             keep: int = LIVE_FEATURE_CACHE_KEEP) -> int:
    """滚动清理：只保留最近 keep 份（按 asof 新→旧，其次 mtime）。返回删除数。"""
    import pickle
    from pathlib import Path as _Path
    try:
        _files = list(_Path(cache_dir).glob(f"{LIVE_FEATURE_CACHE_PREFIX}*.pkl"))
    except Exception:  # noqa: BLE001
        return 0
    if len(_files) <= max(1, int(keep)):
        return 0
    _metas = []
    for _p in _files:
        _asof = ""
        try:
            with open(_p, "rb") as _f:
                _asof = str((pickle.load(_f) or {}).get("asof") or "")
        except Exception:  # noqa: BLE001
            _asof = ""
        try:
            _metas.append((_asof, _p.stat().st_mtime, _p))
        except Exception:  # noqa: BLE001
            continue
    _metas.sort(key=lambda t: (t[0], t[1]), reverse=True)
    _deleted = 0
    for _, _, _p in _metas[max(1, int(keep)):]:
        try:
            _p.unlink()
            _deleted += 1
        except Exception as _e:  # noqa: BLE001
            logger.warning("特征缓存清理失败 %s: %s", _p, _e)
    return _deleted


def _incr_worker_payload(payload: dict) -> list[dict]:
    """进程池 worker（模块级——Windows spawn 可 pickle；每任务只带自己块的 bars）。"""
    from aiq.features import technical as _tech
    out: list[dict] = []
    for sym in payload["chunk"]:
        try:
            bars = payload["bars"][sym]
            fund = payload["fund"].get(sym)
            lookup = _fund_lookup(fund)
            last_date = payload["last"].get(sym)
            if last_date:
                # P（2026-08-12 ReviewFeatures P1）：250 日窗口因子
                # （f_dist_high_250/low_250）需要完整前置——原 tail(min_new)
                # 截断产生偏差/NaN/永久丢行（数值复现：缺口 100 根时 50-79 行
                # 与全历史重算分歧）。扩 250 根保证任何追加行窗口完整。
                fb = _tech.features_bulk(bars.tail(int(payload["min_new"]) + 250))
                if fb.empty:
                    continue
                rows = _raw_rows_from_fb(sym, fb, lookup, payload["index_map"])
                out.extend(r for r in rows if r["date"] > last_date)
            else:
                fb = _tech.features_bulk(bars)
                if fb.empty:
                    continue
                out.extend(_raw_rows_from_fb(sym, fb, lookup, payload["index_map"]))
        except Exception as e:  # noqa: BLE001
            logger.warning("特征增量计算失败 %s: %s", sym, e)
    return out


def _rotation_cutoff_after(cache_path) -> str | None:
    """P0-2：返回特征缓存需要回算的起始日期（None 表示无需回算）。

    日线前复权轮转在**同一 data_version 下原地改写**最近 N 个自然日的 close。
    若轮转发生时间晚于缓存文件 mtime，则缓存里落在轮转窗口内的行是用改写前的
    旧价算的，必须丢弃重算。窗口起点由 incremental.rotate_daily_bars_qfq 写入
    `app_state['bars_rotate_window_start']`。
    """
    try:
        from pathlib import Path as _P

        cp = _P(cache_path)
        if not cp.exists():
            return None
        cache_mtime = cp.stat().st_mtime
        from aiq.config import load_config
        from aiq.data.sqlite_store import SqliteStore

        cfg = load_config()
        store = SqliteStore(_P(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
        at = store.query_one("SELECT v FROM app_state WHERE k='bars_rotate_at'")
        ws = store.query_one(
            "SELECT v FROM app_state WHERE k='bars_rotate_window_start'")
        if not at or not at.get("v"):
            return None
        raw_ts = str(at["v"]).split("|")[0]
        ts = pd.Timestamp(raw_ts)
        # 2026-10-26 修复：**必须保持 tz-aware 再取 epoch**。
        # 旧实现 `tz_convert("Asia/Shanghai").tz_localize(None)` 把时间戳变成
        # naive 的上海本地时间，而 naive Timestamp 的 `.timestamp()` 被 pandas
        # 按 **UTC** 解释 → 整体偏晚 8 小时 → "轮转是否晚于缓存写盘"的判断系统性
        # 偏向"晚"。后果：更早的轮转会被误判成更晚 → 无谓全量重算（安全方向，
        # 但每次训练都白算）。测试 test_feature_cache_rotation 实测暴露。
        if ts.tzinfo is None:
            ts = ts.tz_localize("Asia/Shanghai")
        else:
            ts = ts.tz_convert("Asia/Shanghai")
        if float(ts.timestamp()) <= float(cache_mtime):
            return None          # 轮转早于缓存写盘 → 缓存已是新价
        if not ws or not ws.get("v"):
            return None
        return str(ws["v"])[:10]
    except Exception:  # noqa: BLE001
        return None


def postprocess_features(
    df: pd.DataFrame,
    *,
    sentiment_by_date: dict | None = None,
    industry_map: dict[str, str] | None = None,
    industry_momentum_by_date: dict | None = None,
    industry_state_by_date: dict | None = None,
    market_state_by_date: dict[str, dict] | None = None,
    snapshot: pd.DataFrame | None = None,
    valuation_by_symbol: dict[str, pd.DataFrame] | None = None,
    include_legacy_cs: bool = False,
    to_float32: bool = True,
) -> pd.DataFrame:
    """特征后处理链（**单一实现**：训练缓存 / 实时 / 评估面板共用）。

    2026-10-29 结构性修复（t4 评估口径 C2）：此前 `compute_features_bulk`、
    `compute_features_cached` 各写一份链，`scripts/eval_ab.py` 又抄了第三份——
    新增 `_add_*` 时遗漏会让面板缺列、被训练均值填充 → 系统性低估新特征
    （F 阶段 rev3 差点因此被误判）。三处统一调用本函数后，新增后处理只改这里。
    """
    if df is None or df.empty:
        return df
    df = _add_board_flags(df)
    df = _add_sentiment(df, sentiment_by_date or {})
    df = _add_industry_cs(df, industry_map)
    df = _add_industry_momentum(df, industry_map, industry_momentum_by_date)
    df = _add_reversal_cs(df)
    df = _add_industry_state(df, industry_map, industry_state_by_date)
    df = _add_market_state(df, market_state_by_date)
    df = _add_snapshot_features(df, snapshot)
    df = _add_valuation(df, valuation_by_symbol)
    df = _neutralize_snapshot_features(df)
    if include_legacy_cs:
        df = _add_legacy_cross_sectional(df, industry_map)
    if to_float32:
        df = _to_float32(df)
    return df


def compute_features_cached(bars_by_symbol: dict[str, pd.DataFrame],
                            fund_by_symbol: dict[str, pd.DataFrame],
                            cache_path: "Path",
                            index_bars: pd.DataFrame | None = None,
                            industry_map: dict[str, str] | None = None,
                            sentiment_by_date: dict | None = None,
                            market_state_by_date: dict[str, dict] | None = None,
                            valuation_by_symbol: dict[str, pd.DataFrame] | None = None,
                            industry_momentum_by_date: dict | None = None,
                            industry_state_by_date: dict | None = None,
                            feature_version: str = "train",
                            min_new_bars: int = 260,
                            workers: int | None = None) -> pd.DataFrame:
    """增量特征表：缓存已算日期的原始特征，只对每只股票的新日期重算。

    滚动特征窗口最长 ~185 根（ret_120 + 前 60 行丢弃），增量计算只需
    尾部 min_new_bars 根 bar。缓存存"原始特征"（技术+基本面+相对指数），
    情绪/横截面分位/行业内分位/快照中性化在读取时统一后处理（向量化、秒级）
    ——情绪回填后无需删缓存，比旧 pkl 全量缓存严格更优。

    返回后处理完成的完整特征表（全部历史日期，调用方按窗口切分）。
    """
    from pathlib import Path as _Path
    from aiq.data.incremental import _drop_polluted
    bars_by_symbol = {sym: _drop_polluted(bars) if (bars is not None and not bars.empty)
                      else bars for sym, bars in bars_by_symbol.items()}
    index_map = _index_ret_map(index_bars)
    syms = [sym for sym, bars in bars_by_symbol.items()
            if bars is not None and not bars.empty and sym != "000300"]
    if not syms:
        return pd.DataFrame()

    raw: pd.DataFrame | None = None
    # 2026-10-26：指纹 = 日线内容 + **财务内容**（审计 四.5：财务修订此前
    # 不会使缓存失效）
    _cur_fp = (_data_fingerprint(bars_by_symbol)
               + "|f:" + _fund_fingerprint(fund_by_symbol)
               # 2026-10-27：daily_valuation 也必须进指纹 —— 否则修正
               # turnover_rate 量纲后缓存不失效，重训复用污染特征
               + "|v:" + _valuation_fingerprint(valuation_by_symbol))
    _sc = _fp_sidecar(cache_path)
    if _Path(cache_path).exists():
        try:
            raw = pd.read_pickle(cache_path)
            # P0-2 补充：数据内容变了（补齐标的/指数/修正价格）→ 缓存必须作废
            _old_fp = _sc.read_text(encoding="utf-8").strip() if _sc.exists() else ""
            if _old_fp and _old_fp != _cur_fp:
                logger.info("特征缓存数据指纹变化（%s -> %s）→ 全量重算",
                            _old_fp, _cur_fp)
                raw = None
        except Exception as e:  # noqa: BLE001
            logger.warning("特征缓存读取失败，全量重算: %s", e)
            raw = None

    last_by_symbol: dict[str, str] = {}
    if raw is not None and not raw.empty:
        # P0-2（2026-10-25 审查，已复核·证实）：轮转原地改写最近 N 天的 close，
        # 而缓存只按 symbol 最大日期增量。轮转晚于缓存写盘时，窗口内的缓存行
        # 是用旧价算出来的 → 必须丢弃重算，否则训练特征与库内真实价格不一致。
        _cut = _rotation_cutoff_after(cache_path)
        if _cut:
            _n0 = len(raw)
            raw = raw[raw["date"].astype(str) < str(_cut)]
            logger.info("特征缓存：轮转改写覆盖 %s 起，丢弃 %d 行后回算"
                        "（剩余 %d 行）", _cut, _n0 - len(raw), len(raw))
        try:
            last_by_symbol = raw.groupby("symbol")["date"].max().astype(str).to_dict()
        except Exception:  # noqa: BLE001
            last_by_symbol = {}

    new_dfs: list[pd.DataFrame] = []

    if workers and workers > 1:
        # P（2026-08-09 修复）：分块进程池——每任务只 pickle 自己块的 bars
        # （~25MB/worker）。修复两个 bug：①局部函数 _incr_one 无法 pickle
        # （Windows spawn）→ 模块级 _incr_worker_payload；②原 ex.map 只映射
        # _chunks[0]（并行从未真正工作）→ 逐块 payload。
        from concurrent.futures import ProcessPoolExecutor
        _chunks = [syms[i::workers] for i in range(workers)]
        _payloads = [{"chunk": _chunks[i],
                      "bars": {s: bars_by_symbol[s] for s in _chunks[i]},
                      "fund": {s: fund_by_symbol.get(s) for s in _chunks[i]},
                      "index_map": index_map, "last": last_by_symbol,
                      "min_new": min_new_bars} for i in range(workers)]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for _res in ex.map(_incr_worker_payload, _payloads):
                if _res:
                    new_dfs.append(_to_float32(pd.DataFrame(_res)))
    else:
        # P（2026-08-13 OOM 修复）：串行路径按符号分块构建 DataFrame——旧实现
        # 把全市场 ~546 万行 dict 一次性累积成 list 再 pd.DataFrame()，中间
        # object 数组峰值 3.38 GiB（16GB 机器全量重建缓存必 OOM；缓存此前靠
        # 每日增量 append，从未被全量重建过，改特征代码触发缓存失效即暴露）。
        # 分块后每块 dict→float32 DataFrame 立即释放，峰值降至块级（~300MB）。
        _CHUNK_SYMS = 400
        for _i in range(0, len(syms), _CHUNK_SYMS):
            _chunk = syms[_i:_i + _CHUNK_SYMS]
            _payload = {"chunk": _chunk, "bars": bars_by_symbol, "fund": fund_by_symbol,
                        "index_map": index_map, "last": last_by_symbol,
                        "min_new": min_new_bars}
            _rows = _incr_worker_payload(_payload)
            if _rows:
                new_dfs.append(_to_float32(pd.DataFrame(_rows)))

    if new_dfs:
        ndf = pd.concat(new_dfs, ignore_index=True)
        raw = ndf if raw is None else pd.concat([raw, ndf], ignore_index=True)
        try:
            _Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            raw.to_pickle(cache_path)
            # P0-2 补充：同时写数据指纹旁车，供下次判定缓存是否仍对应这份数据
            _fp_sidecar(cache_path).write_text(_cur_fp, encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            logger.warning("特征缓存写入失败: %s", e)
    if raw is None or raw.empty:
        return pd.DataFrame()

    # 后处理统一走 postprocess_features（单一实现，2026-10-29 结构性修复）。
    df = postprocess_features(
        raw,
        sentiment_by_date=sentiment_by_date,
        industry_map=industry_map,
        industry_momentum_by_date=industry_momentum_by_date,
        industry_state_by_date=industry_state_by_date,
        market_state_by_date=market_state_by_date,
        snapshot=None,
        valuation_by_symbol=valuation_by_symbol,
        to_float32=True,
    )
    df.attrs["feature_version"] = feature_version
    return df


def _bulk_chunk_task(chunk: list[str], bars_chunk: dict, fund_chunk: dict, *,
                     index_map: dict, min_date: str | None = None) -> list[dict]:
    """多进程分块任务（**模块级**：Windows spawn 下可 pickle）。

    2026-10-28（P1c）：旧实现把 _chunk_task 定义在 compute_features_bulk 内部，
    局部函数无法被 pickle（spawn 子进程按 "模块.qualname" 导入）→ workers>1 时
    ProcessPoolExecutor 必抛 BrokenProcessPool/AttributeError，多进程从未工作。
    提到模块级后，每个任务只 pickle 自己那块的 bars（~25MB×并发），远程大内存
    机器可真正用 ml.feature_workers=N 获得近线性加速。
    """
    rows: list[dict] = []
    for sym in chunk:
        rows.extend(_bulk_one_serial(sym, bars_chunk.get(sym),
                                     fund_chunk.get(sym), index_map, min_date))
    return rows

def compute_features_bulk(bars_by_symbol: dict[str, pd.DataFrame],
                          fund_by_symbol: dict[str, pd.DataFrame],
                          feature_version: str,
                          index_bars: pd.DataFrame | None = None,
                          workers: int | None = None,
                          sentiment_by_date: dict | None = None,
                          industry_map: dict[str, str] | None = None,
                          market_state_by_date: dict[str, dict] | None = None,
                          snapshot: pd.DataFrame | None = None,
                          min_date: str | None = None,
                            include_legacy_cs: bool = False,
                          valuation_by_symbol: dict[str, pd.DataFrame] | None = None,
                          industry_momentum_by_date: dict | None = None,
                          industry_state_by_date: dict | None = None) -> pd.DataFrame:
    """批量特征表（唯一实现，P 重写：训练/实盘/回测共用，列集恒一致）。

    快照列（f_change_pct_today/f_turnover_today）与市场状态列**总是生成**
    （无数据 NaN）——列集由代码统一决定，数据有无只影响覆盖率；
    推理不再可能缺列（根治 predict 缺列填充补丁）。
    snapshot: 实盘当日快照（训练传 None → 快照列全 NaN，模型自动剔除）。
    min_date: 只计算该日期起的行（实盘单决策点切片，控制 post-process 规模）。
    """
    """离线批量特征表（训练/回测用）。与 compute_features 逐点结果一致。

    ProcessPool 并行（pandas/numpy 计算释放 GIL，多进程对 CPU 密集的
    features_bulk 有效）。每只股票的日线/基本面数据经 initializer 传入，
    避免每任务重复 pickling 大 DataFrame。
    sentiment_by_date: 可选情绪快照，默认 None 不附加（历史段无快照）。
    industry_map: 可选 {symbol: 行业}（P1-7），生成行业内截面分位特征。
    """
    from aiq.data.incremental import _drop_polluted
    bars_by_symbol = {sym: _drop_polluted(bars) if (bars is not None and not bars.empty)
                      else bars for sym, bars in bars_by_symbol.items()}
    index_map = _index_ret_map(index_bars)
    syms = [sym for sym, bars in bars_by_symbol.items()
            if bars is not None and not bars.empty and sym != "000300"]
    if not syms:
        return pd.DataFrame()

    # 串行实现（本机 Windows 默认）：ProcessPool 在本机 16GB 下反复 OOM/死锁
    # （每 worker pickle 全量数据）。P（重写）：workers>1 时启用**分块进程池**——
    # 每任务只 pickle 自己那块的 bars（~25MB × 并发），远程大内存机器（64 核/251GB）
    # 可配置 ml.feature_workers=N 获得近线性加速（25 分钟 → 2-3 分钟）。
    # 大表内存控制：全部数值特征列转 float32（545 万行 × 250 列场景必需）
    # P（2026-08-13 OOM 修复）：串行路径分块构建——全市场 ~546 万行 dict 一次性
    # pd.DataFrame() 的 object 数组峰值 3.38 GiB，16GB 机器 OOM（与
    # compute_features_cached 同款，2026-08-13 RL 评估实测 MemoryError）。
    frames: list[pd.DataFrame] = []
    if workers and workers > 1:
        # 2026-10-28（P1c）：任务函数必须是**模块级** _bulk_chunk_task（可 pickle）；
        # 旧实现是函数内局部 def → Windows spawn 无法导入 → workers>1 必崩。
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial
        # 2026-10-28（P1c）：先压 BLAS 线程数再 spawn —— 子进程会重新 import numpy，
        # 默认线程数 = 核数（16）在 16GB 机器上每个 worker 抢 OpenBLAS 缓冲，
        # 实测直接 OpenBLAS alloc failed → BrokenProcessPool。子进程继承父进程 env，
        # 这里 setdefault 只在用户未显式设置时生效（远程大内存仍可自行调大）。
        import os as _os
        for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                   "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            _os.environ.setdefault(_k, "1")

        chunks = []
        for i in range(workers):
            cs = syms[i::workers]
            chunks.append((cs,
                           {s: bars_by_symbol[s] for s in cs},
                           {s: fund_by_symbol[s] for s in cs if s in fund_by_symbol}))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(
                    partial(_bulk_chunk_task, index_map=index_map,
                            min_date=min_date),
                    (c[0] for c in chunks), (c[1] for c in chunks),
                    (c[2] for c in chunks)):
                if res:
                    frames.append(_to_float32(pd.DataFrame(res)))
    else:
        _CHUNK_SYMS = 400
        for _i in range(0, len(syms), _CHUNK_SYMS):
            _chunk = syms[_i:_i + _CHUNK_SYMS]
            _rows = []
            for _sym in _chunk:
                _rows.extend(_bulk_one_serial(_sym, bars_by_symbol.get(_sym),
                                              fund_by_symbol.get(_sym), index_map,
                                              min_date=min_date))
            if _rows:
                frames.append(_to_float32(pd.DataFrame(_rows)))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not df.empty:
        # 2026-10-28（P1c 一致性）：行序归一 —— 按 syms 顺序、同日按日期升序。
        # 串行路径本来就是该顺序（本排序幂等）；并行路径 ex.map 按块交错，
        # 归一后 workers=1 与 workers=N 的产物 assert_frame_equal 逐位相等，
        # 回测/回放结果也可复现（不因 --workers 改变行序）。
        _sym_ord = {str(s): i for i, s in enumerate(syms)}
        df["_sym_ord"] = (df["symbol"].astype(str).map(_sym_ord)
                          .fillna(len(_sym_ord)).astype("int64"))
        df = (df.sort_values(["_sym_ord", "date"], kind="mergesort")
              .drop(columns=["_sym_ord"]).reset_index(drop=True))
    # P（2026-08-13 一致性修复）：不再调用 _add_cross_sectional——f_cs_* 已弃用
    # （R2 审计：树模型可拟合任意单调变换，预分位零增量，44 列副本）。此前
    # compute_features_bulk 仍调用它、compute_features_cached 不调用 → 训练列集
    # 与实盘/回测列集漂移；统一为"两条路径都不生成 f_cs_*"。
    # 后处理统一走 postprocess_features（与训练缓存/实时/评估面板同一实现）。
    df = postprocess_features(
        df,
        sentiment_by_date=sentiment_by_date,
        industry_map=industry_map,
        industry_momentum_by_date=industry_momentum_by_date,
        industry_state_by_date=industry_state_by_date,
        market_state_by_date=market_state_by_date,
        snapshot=snapshot,
        valuation_by_symbol=valuation_by_symbol,
        include_legacy_cs=include_legacy_cs,
        to_float32=True,
    )
    df.attrs["feature_version"] = feature_version
    return df
