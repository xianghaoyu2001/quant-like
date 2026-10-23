# -*- coding: utf-8 -*-
"""汇总服务器实验矩阵：表格 + **逐日配对检验**（2026-10-23）。

## 为什么必须配对

同一轨、同一时间切分下的各变体，用的是**同一批测试日、同一批股票**。日 IC 之间
高度相关（同数据、同特征、只是标签/损失/早停不同，实测相邻重训的预测相关 0.98）。
如果按"两组独立样本"去算 t（`sqrt(2)·SE`），会严重**高估**差异显著性——
今天已经用这条教训否掉了两个假设，所以这里必须做**逐日配对**：

    Δ_t = IC_t(A) - IC_t(B)        # 同一天相减
    t   = mean(Δ) / (std(Δ)/sqrt(n))

即用差值序列自身的波动做分母，天然消掉了两组的共同波动。

## 用法

    python scripts/server_report.py --dir ~/aiq-run/results [--baseline base_bin]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path


def _load(results_dir: str) -> dict[str, dict]:
    out = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 解析失败 {p}: {e}")
            continue
        key = f"{d.get('track')}__{d.get('name')}"
        out[key] = d
    return out


def _series(d: dict) -> dict[str, float]:
    """取逐日 IC 序列 {(date): ic}；兼容 metrics_json 里嵌套的位置。"""
    m = d.get("metrics") or {}
    s = m.get("ic_test_series") or d.get("ic_test_series") or []
    return {str(k): float(v) for k, v in s if v is not None and not _is_nan(v)}


def _is_nan(v) -> bool:
    try:
        return math.isnan(float(v))
    except (TypeError, ValueError):
        return True


def _paired(a: dict[str, float], b: dict[str, float]) -> dict:
    """逐日配对差统计。返回 n / Δ均值 / t / 95%CI。"""
    common = sorted(set(a) & set(b))
    if len(common) < 5:
        return {"n": len(common), "delta": None, "t": None, "ci": None}
    diffs = [a[d] - b[d] for d in common]
    n = len(diffs)
    mean = sum(diffs) / n
    if n > 1:
        var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
        sd = math.sqrt(var)
    else:
        sd = 0.0
    se = sd / math.sqrt(n) if n > 1 and sd > 0 else 0.0
    t = mean / se if se > 0 else 0.0
    ci = 1.96 * se
    return {"n": n, "delta": mean, "t": t, "ci": ci, "sd": sd}


def _verdict(t: float | None, delta: float | None) -> str:
    """判定档位（与 eval_holdout 的命名保持一致）。"""
    if t is None or delta is None:
        return "N/A"
    if abs(t) >= 2.5:
        return "BETTER" if t > 0 else "WORSE"
    if abs(t) >= 1.5:
        return ("weak_better" if t > 0 else "weak_worse")
    return "same"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.expanduser("~/aiq-run/results"))
    ap.add_argument("--baseline", default="base_bin")
    ap.add_argument("--out", default=None, help="另存 markdown 报告")
    args = ap.parse_args()

    res = _load(args.dir)
    if not res:
        print(f"目录 {args.dir} 下没有结果 JSON")
        return 1
    print(f"读取 {len(res)} 个结果：{', '.join(sorted(res))}\n")

    lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    for track in ("star", "main"):
        keys = [k for k in sorted(res) if k.startswith(f"{track}__")]
        if not keys:
            continue
        emit("=" * 108)
        emit(f"轨 {track}   （共 {len(keys)} 个变体）")
        emit("=" * 108)
        emit(f"{'变体':14s}{'IC':>9}{'ICIR':>8}{'days':>6}{'auc_fit':>9}"
             f"{'best_iter中位':>13}{'种子极差':>9}{'用时min':>9}  覆盖")
        emit("-" * 108)
        base_key = f"{track}__{args.baseline}"
        base_series = _series(res[base_key]) if base_key in res else {}
        for k in keys:
            d = res[k]
            if "error" in d:
                emit(f"{d.get('name', k):14s}  ERROR: {str(d['error'])[:70]}")
                continue
            m = d.get("metrics") or {}
            bi = m.get("best_iteration_by_seed") or []
            med_bi = sorted(bi)[len(bi) // 2] if bi else None
            emit(f"{d.get('name', k.split('__')[-1]):14s}"
                 f"{_f(m.get('ic_test')):>9}{_f(m.get('icir_test')):>8}"
                 f"{str(m.get('test_days') or '-'):>6}"
                 f"{_f(m.get('auc_fit'), 3):>9}"
                 f"{str(med_bi or '-'):>13}"
                 f"{_f(d.get('bi_spread_rel'), 2):>9}"
                 f"{_f((d.get('seconds') or 0) / 60, 1):>9}"
                 f"  {'/'.join(d.get('overrides') or [])[:46]}")
        # ---- 配对检验 ----
        if base_series:
            emit("")
            emit(f"逐日配对检验（vs {args.baseline}；Δ>0 = 该变体更好）")
            emit(f"{'变体':14s}{'n日':>5}{'ΔIC':>10}{'t':>8}{'95%CI':>10}   判定")
            emit("-" * 108)
            for k in keys:
                if k == base_key:
                    continue
                s = _series(res[k])
                if not s:
                    emit(f"{res[k].get('name', k):14s}  （无逐日序列，需重跑该变体）")
                    continue
                st = _paired(s, base_series)
                emit(f"{res[k].get('name', k.split('__')[-1]):14s}"
                     f"{st['n']:>5}{_f(st['delta'], 4):>10}{_f(st['t'], 2):>8}"
                     f"{_f(st['ci'], 4):>10}   {_verdict(st['t'], st['delta'])}")
        emit("")

    # ---- 尾注：比较次数与阈值按实际数量动态算（不要写死） ----
    n_cmp = sum(max(len([k for k in res if k.startswith(f"{t}__")]) - 1, 0)
                for t in ("star", "main"))
    _bonf = _bonferroni_z(n_cmp)
    emit("=" * 108)
    emit("判定口径：|t|>=2.5 → BETTER/WORSE；1.5~2.5 → weak_*；<1.5 → same")
    _eff = max(2.5, _bonf)
    if _bonf > 2.5:
        emit(f"多重检验：本轮共 {n_cmp} 次比较（每轨 vs 基线）→ "
             f"Bonferroni 阈值 |t| >= {_bonf:.2f}；")
        emit(f"          因此 |t| 在 2.5~{_bonf:.2f} 之间一律视为『待复验』，不据此上线。")
    else:
        emit(f"多重检验：本轮 {n_cmp} 次比较 → Bonferroni 阈值 {_bonf:.2f} "
             f"低于主判据 2.5，采用 |t| >= {_eff:.2f}。")
    emit("")
    emit("⚠️ 关键限制：本表主指标是**全截面 IC**，而实盘收益来自 **top-K**。")
    emit("   2026-10-23 实测过 IC 与 top-K alpha 反向的案例：行业编码正则化让")
    emit("   ic_test 从 0.1589→0.1650 的同时，净 top-K alpha 从 +0.75%→+2.34%")
    emit("   （配对 t=3.04，不过那次对照物是样本内的，仅说明二者会背离）。")
    emit("   → 上榜候选**必须再用 scripts/eval_ab.py 复核净 top-K alpha** 才能上线。")
    emit("=" * 108)

    if args.out:
        Path(args.out).write_text("\n".join(lines), encoding="utf-8")
        print(f"\n已写入 {args.out}")
    return 0


def _bonferroni_z(n_cmp: int) -> float:
    """n 次比较、双侧 alpha=0.05 的 Bonferroni 临界 |t|（用正态近似）。"""
    if n_cmp <= 0:
        return 1.96
    try:
        from scipy.stats import norm
        return float(norm.ppf(1 - 0.025 / n_cmp))
    except Exception:  # noqa: BLE001
        # 无 scipy 时的粗近似：1.96 + 0.5*ln(n)
        return 1.96 + 0.5 * math.log(max(n_cmp, 1))


def _f(v, nd: int = 4) -> str:
    if v is None or _is_nan(v):
        return "-"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "-"


if __name__ == "__main__":
    sys.exit(main())
