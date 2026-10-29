"""2026-10-29 结构性修复回归：特征后处理链单一实现（训练/实时/评估面板同源）。"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd


def _tiny_df():
    return pd.DataFrame({
        "symbol": ["600000", "000001"],
        "date": ["2026-01-05", "2026-01-05"],
        "f_ret_5": [0.02, -0.03],
        "f_volatility_20": [0.02, 0.03],
    })


def test_postprocess_features_produces_chain_columns():
    from aiq.features.pipeline import postprocess_features
    ind_mom = {"2026-01-05": {"银行": {"f_ind_mom_5": 0.01, "f_ind_mom_10": 0.01,
                                        "f_ind_mom_20": 0.01, "f_ind_mom_60": 0.01}}}
    out = postprocess_features(_tiny_df(), industry_map={"600000": "银行", "000001": "银行"},
                              industry_momentum_by_date=ind_mom, to_float32=False)
    for c in ("f_industry_code", "f_rev5_indrel", "f_rev5_indrel_z",
              "f_revneg5_indrel", "f_ind_mom_5"):
        assert c in out.columns, c
    assert out["f_rev5_indrel"].notna().all()


def test_pipeline_paths_call_shared_postprocess():
    from aiq.features import pipeline as P
    for fn in (P.compute_features_cached, P.compute_features_bulk):
        src = inspect.getsource(fn)
        assert "postprocess_features(" in src, fn.__name__


def test_eval_ab_uses_shared_postprocess():
    p = Path(__file__).resolve().parent.parent / "scripts" / "eval_ab.py"
    txt = p.read_text(encoding="utf-8")
    assert "postprocess_features(" in txt
    assert "_add_board_flags(" not in txt, "eval_ab 不应再硬编码后处理链"
