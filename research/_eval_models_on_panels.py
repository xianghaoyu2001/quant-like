# -*- coding: utf-8 -*-
"""在两轨面板上评估任意一组模型，并做逐日配对比较。

用途：判定"联合训练（两轨合并）是否优于分轨训练"。

    python research/_eval_models_on_panels.py            # 默认评 star/main/union
    python research/_eval_models_on_panels.py --models star main union_mkt

判定口径（与矩阵一致）：
- 主指标 = 逐日 Rank IC（面板的 raw_target 列，即原始 20 日收益）
- 比较 = **逐日配对** t 检验（日 IC 高度自相关，不能当独立样本）
- 只有 |t| >= 2.5 且方向稳定才算"更好/更差"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiq.data.sqlite_store import SqliteStore
from aiq.ml.lgb_model import predict as lgb_predict
from aiq.ml.registry import resolve_model_path

CACHE = Path(r"E:\aiq-portable\data\cache")
DATA = Path(r"E:\aiq-portable\data")


def latest_model(s: SqliteStore, key: str) -> dict | None:
    """key='star'/'main' → 该轨最新；key 以 'union' 开头 → profile IS NULL 的最新。"""
    if key.startswith("union"):
        rows = s.query(
            "SELECT model_version, path, metrics_json, train_end_date "
            "FROM model_registry WHERE kind='lgb' AND regime IS NULL AND profile IS NULL "
            "AND status!='retired' ORDER BY trained_at DESC LIMIT 1")
    else:
        rows = s.query(
            "SELECT model_version, path, metrics_json, train_end_date "
            "FROM model_registry WHERE kind='lgb' AND regime IS NULL AND profile IS ? "
            "AND status!='retired' ORDER BY trained_at DESC LIMIT 1", (key,))
    return rows[0] if rows else None


def load_panel(track: str) -> dict | None:
    cands = sorted(CACHE.glob(f"eval_panel_{track}_100d*.pkl"))
    return joblib.load(cands[-1]) if cands else None


def daily_ic(frame: pd.DataFrame, pred, tgt_col: str) -> dict:
    d = frame[["date", "symbol"]].copy()
    d["pred"] = np.asarray(pred, dtype=float)
    d["tgt"] = pd.to_numeric(frame[tgt_col], errors="coerce").to_numpy(dtype=float)
    rows = []
    for dt, g in d.groupby("date"):
        g = g[np.isfinite(g["pred"]) & np.isfinite(g["tgt"])]
        if len(g) < 20 or g["pred"].nunique() < 3:
            continue
        ic, _ = spearmanr(g["pred"], g["tgt"])
        if np.isfinite(ic):
            rows.append((str(dt)[:10], float(ic)))
    arr = np.array([v for _, v in rows], dtype=float)
    return {"series": dict(rows), "n": len(rows),
            "mean": float(arr.mean()) if len(arr) else float("nan")}


def paired(a: dict, b: dict) -> tuple[float, float, int]:
    """逐日配对 (a - b)：返回 (Δ均值, t, 共同天数)。"""
    common = sorted(set(a["series"]) & set(b["series"]))
    if len(common) < 10:
        return float("nan"), float("nan"), len(common)
    da = np.array([a["series"][d] for d in common])
    db = np.array([b["series"][d] for d in common])
    diff = da - db
    sd = diff.std(ddof=1)
    t = float(diff.mean() / (sd / np.sqrt(len(diff)))) if sd > 0 else 0.0
    return float(diff.mean()), t, len(common)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["star", "main", "union"])
    a = ap.parse_args()

    s = SqliteStore(DATA / "aiq.db")
    panels = {t: load_panel(t) for t in ("star", "main")}
    models = {}
    for k in a.models:
        r = latest_model(s, k)
        if not r:
            print(f"!! 取不到模型 {k}（可能尚未注册）")
            continue
        models[k] = r
        print(f"模型 {k:12s} = {r['model_version']}")

    # 各模型 × 各面板
    res: dict[tuple[str, str], dict] = {}
    print()
    hdr = f"{'面板':6s}{'模型':12s}{'IC(raw)':>10s}{'天数':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for ptrack, p in panels.items():
        if p is None:
            continue
        fr = p["frame"]
        col = p["raw_target"] if isinstance(p.get("raw_target"), str) else None
        if not col or col not in fr.columns:
            print(f"  面板 {ptrack} 缺目标列 {col}")
            continue
        for k, r in models.items():
            try:
                pred = lgb_predict(resolve_model_path(r["path"], DATA), fr)
            except Exception as e:  # noqa: BLE001
                print(f"{ptrack:6s}{k:12s}  predict 失败: {type(e).__name__}: {str(e)[:50]}")
                continue
            d = daily_ic(fr, pred, col)
            res[(k, ptrack)] = d
            # 口径护栏（2026-10-23 再次踩到）：训练集若覆盖评估窗口，IC 是样本内的，
            # 不可与"排除 test 重训"的模型比较。旧 union 模型 train_end=2026-09-10
            # 而面板到 2026-09-16 → 样本内，IC 虚高到 0.22/0.31。
            te = str(r.get("train_end_date") or "")[:10]
            in_sample = sum(1 for dt in d["series"] if dt <= te) if te else 0
            d["in_sample"] = in_sample
            flag = f"  ⚠样本内 {in_sample}/{d['n']}日 (train_end={te})" if in_sample else ""
            print(f"{ptrack:6s}{k:12s}{d['mean']:>+10.4f}{d['n']:>6d}{flag}")

    # 判定：联合 vs 自轨（在同一面板上）
    print("\n== 逐日配对：联合模型 vs 该轨自轨模型（正 Δ = 联合更好）")
    for ptrack in ("star", "main"):
        own = res.get((ptrack, ptrack))
        uni_keys = [k for k in models if k.startswith("union")]
        for uk in uni_keys:
            u = res.get((uk, ptrack))
            if not own or not u:
                continue
            if u.get("in_sample") or own.get("in_sample"):
                print(f"  {ptrack:5s} 面板: 跳过 {uk} vs {ptrack} —— 有一方样本内，比较无效")
                continue
            d, t, n = paired(u, own)
            if np.isfinite(t):
                verdict = ("联合更好" if t >= 2.5 else
                           ("自轨更好" if t <= -2.5 else
                            ("倾向联合" if t >= 1.5 else
                             ("倾向自轨" if t <= -1.5 else "无差异"))))
                print(f"  {ptrack:5s} 面板: {uk} − {ptrack} → ΔIC={d:+.4f}  "
                      f"t={t:+.2f}  n={n}日  【{verdict}】")

    out = Path(r"E:\aiq-portable\data\cache") / "_eval_models_on_panels.json"
    try:
        out.write_text(json.dumps(
            {f"{k[0]}@{k[1]}": {"mean": v["mean"], "n": v["n"]} for k, v in res.items()},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n已写 {out}")
    except Exception as e:  # noqa: BLE001
        print(f"\n写结果失败: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
