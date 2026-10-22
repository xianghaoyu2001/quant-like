# -*- coding: utf-8 -*-
"""审计 C-5：已注册模型的特征增益（f_industry_code 主导度）——行业中性化前后对照。

只读 joblib.load；不覆盖任何文件。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import joblib
import numpy as np

MODEL_DIR = Path("E:/aiq-portable/data/models")

VERSIONS = [
    "lgb_20260825_214717",      # 行业中性化之前（binary_median + ret_fwd_excess）
    "lgb_20260826_014104",      # 首次行业中性标签
    "lgb_20260908_120801",      # 行业中性 + 后续
    "lgb_20260910_202625",      # 当前生产 full
]
TOP = 12


def gain_table(ver: str) -> None:
    f = MODEL_DIR / f"lgb_{ver}.joblib"   # 生产文件名是 lgb_<gen_version>.joblib，gen_version 已含 lgb_ 前缀
    if not f.exists():
        print(f"\n[{ver}] 文件缺失：{f}")
        return
    art = joblib.load(f)   # 只读
    model = art["model"]
    cols = art["cols"]
    booster = getattr(model, "booster_", None)
    print(f"\n{'='*78}\n[{ver}]  {f.stat().st_size/1e6:.1f}MB  n_features={len(cols)}  "
          f"fit_labels={art.get('fit_labels')}  n_seeds={art.get('n_seeds')}  "
          f"engine={art.get('engine')}  calibrator={'yes' if art.get('calibrator') else 'no'}")
    if booster is None:
        print("  无 booster_，跳过")
        return
    g = np.asarray(booster.feature_importance("gain"), dtype=float)
    tot = float(g.sum()) or 1.0
    order = np.argsort(g)[::-1]
    print(f"  {'排名':<4}{'特征':<26}{'gain%':>8}")
    for r, i in enumerate(order[:TOP], 1):
        print(f"  {r:<4}{cols[i]:<26}{g[i]/tot*100:>7.2f}%")
    # f_industry_code 专项
    if "f_industry_code" in cols:
        i = cols.index("f_industry_code")
        rank = int((g > g[i]).sum()) + 1
        print(f"  → f_industry_code: 排名 {rank}/{len(cols)}  gain {g[i]/tot*100:.2f}%")
    else:
        print("  → f_industry_code 不在特征列表中（已被剔除或该模型为 regime 桶模型）")
    # 行业类特征合计
    ind_like = [i for i, c in enumerate(cols) if "ind_" in c or c == "f_industry_code"]
    if ind_like:
        print(f"  → 行业类特征（f_industry_code + f_ind_*）合计 gain "
              f"{sum(g[i] for i in ind_like)/tot*100:.2f}%（{len(ind_like)} 列）")
    # 市值/规模类
    size_like = [i for i, c in enumerate(cols) if "market_cap" in c or "amount" in c
                 or "turnover" in c or "vol_to_amount" in c]
    if size_like:
        print(f"  → 规模/流动性类特征合计 gain "
              f"{sum(g[i] for i in size_like)/tot*100:.2f}%（{len(size_like)} 列）")


def main():
    print("特征增益对照（gain 归一化到 100%）")
    for v in VERSIONS:
        try:
            gain_table(v)
        except Exception as e:  # noqa: BLE001
            print(f"\n[{v}] 加载失败: {type(e).__name__}: {e}")
    # regime 桶模型（含剔除 f_mkt_regime 的对照）
    for v in ("lgb_20260910_202625_bull", "lgb_20260910_202625_bear"):
        try:
            gain_table(v)
        except Exception as e:  # noqa: BLE001
            print(f"\n[{v}] 加载失败: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
