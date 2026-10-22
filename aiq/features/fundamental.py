"""基本面特征（按公告日对齐，杜绝用报告期未来值）。"""

from __future__ import annotations

import numpy as np

import pandas as pd

# 列名 → 输出特征名（单一清单，features() 与 _pack 复用）
_FUND_COLS: tuple[tuple[str, str], ...] = (
    ("pe", "pe"), ("pb", "pb"), ("roe", "roe"),
    ("net_profit_yoy", "net_profit_yoy"), ("revenue_yoy", "revenue_yoy"),
    ("dividend_yield", "dividend_yield"), ("market_cap", "market_cap"),
)


def _pack(values: dict) -> dict:
    """{列名: 最近非空值} → 特征字典（含 market_cap_log）。

    None/NaN/inf 一律跳过——inf 透传会污染 residual_neutral_size 回归与后续
    清洗（np.float32 NaN 不满足 isinstance(v, float)——统一用 np.isfinite 判断）。
    """
    out: dict = {}
    for col, name in _FUND_COLS:
        v = values.get(col)
        if v is None:
            continue
        try:
            vf = float(v)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(vf):
            continue
        out[name] = vf
    if "market_cap" in out and np.isfinite(out["market_cap"]) and out["market_cap"] > 0:
        out["market_cap_log"] = float(np.log(out["market_cap"]))
    return out


def features(fund_df: pd.DataFrame) -> dict:
    """fund_df 来自 view.fundamentals（announce_date <= T，已按公告日升序）。

    P（2026-09-10 修复 roe 遮蔽根因）：原实现取 iloc[-1]（最新公告行）的各字段。
    但 fundamental 表混存两类行——财务摘要行（roe/revenue_yoy 有值，report_date=
    报告期末）与每日估值行（pe/pb 有值，roe/revenue_yoy 写 None，report_date=
    写入日，2026-08-10 起每日新增）。估值行 announce_date 恒为最新 → iloc[-1]
    取到 roe=None 的估值行，roe/revenue_yoy 在实盘推理时恒缺失；而训练窗口
    （截至 2026-08-06）无估值行故 roe 有值——训练-推理特征分布不一致，是
    2026-08 中旬起实盘模型失效的确切机制。

    改为逐字段向历史回溯取最近非空值：pe/pb/market_cap 取最新估值行，
    roe/revenue_yoy 取最近一期财报；各字段独立，且均满足 announce_date<=T
    （无未来函数）。
    """
    if fund_df is None or fund_df.empty:
        return {}
    values: dict = {}
    for col, _name in _FUND_COLS:
        if col not in fund_df.columns:
            continue
        s = pd.to_numeric(fund_df[col], errors="coerce")
        s = s[np.isfinite(s)]
        if not s.empty:
            values[col] = float(s.iloc[-1])
    return _pack(values)
