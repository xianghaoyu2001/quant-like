import pathlib, re

# ============ 1) eval_holdout: topk 增加 median_ret_mean（alpha 的可读锚点）============
p = pathlib.Path(r"E:\ai-quant\aiq\ml\eval_holdout.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'''    tops = [r[1] for r in rows]
    alphas = [r[2] for r in rows]
    a_mean, a_std = _mean_std(alphas)
    t_mean, _ = _mean_std(tops)''',
'''    tops = [r[1] for r in rows]
    alphas = [r[2] for r in rows]
    meds = [t - a for t, a in zip(tops, alphas)]     # 当日全截面中位收益
    a_mean, a_std = _mean_std(alphas)
    t_mean, _ = _mean_std(tops)
    m_mean, _ = _mean_std(meds)''')
s = s.replace(
'''    return {"k": k, "n_days": used,
            "topk_mean_ret": t_mean, "alpha_mean": a_mean, "alpha_std": a_std,''',
'''    return {"k": k, "n_days": used,
            "topk_mean_ret": t_mean, "median_ret_mean": m_mean,
            "alpha_mean": a_mean, "alpha_std": a_std,''')
# verdict 语义补文档（verdict=槽位，winner=模型名）
s = s.replace(
'''    rep_x 需含 `topk`（`alpha_series`）与 `ic`。''',
'''    rep_x 需含 `topk`（`alpha_series`）与 `ic`。

    返回字段语义：`verdict` 里的 A/B 指**槽位**（A=第一个参数 rep_a），
    `winner` 指**模型名**（name_a/name_b）。名字与槽位相反时二者会不一致——
    这是刻意的：槽位让排序可机器解析，名字给人看。''')
p.write_text(s, encoding="utf-8")
print("eval_holdout patched: median_ret_mean + verdict 文档")

# ============ 2) eval_ab 多项修复 ============
q = pathlib.Path(r"E:\ai-quant\scripts\eval_ab.py")
t = q.read_text(encoding="utf-8")

# 2a) 窗口 off-by-one：--days 必须是 **N 个可完整计算前向收益的决策日**
t = t.replace(
'''    if len(ds) < days + h + 1:
        raise SystemExit(f"交易日不足：需要 {days + h + 1}，实际 {len(ds)}（end={end}）")
    return ds[-(days + h):-h]''',
'''    # 关键 off-by-one：ret_fwd = close_{t+1+h}/open_{t+1}，t 之后需要 h+1 根 bar，
    # 故窗口末端必须再退 h+1 个交易日（旧脚本退 h → 最后一天永远算不出标签，
    # 声明 days=100 实际只有 99 个有效日）。
    need = days + h + 1
    if len(ds) < need:
        raise SystemExit(f"交易日不足：需要 {need}（days+h+1），实际 {len(ds)}（end={end}）")
    return ds[-need:-h - 1]''')

# 2b) 百分比/整数格式化
t = t.replace(
'''def _f(v, fmt="%.4f", none="—"):
    if v is None:
        return none
    try:
        if isinstance(v, float) and not np.isfinite(v):
            return "±inf" if abs(v) == np.inf else none
        return fmt % v
    except (TypeError, ValueError):
        return str(v)''',
'''def _f(v, fmt="%.4f", none="—"):
    """格式化（fmt 可为 printf 风格串或 callable）。"""
    if v is None:
        return none
    if callable(fmt):
        try:
            return fmt(v)
        except (TypeError, ValueError):
            return str(v)
    try:
        if isinstance(v, float) and not np.isfinite(v):
            return "±inf" if abs(v) == np.inf else none
        return fmt % v
    except (TypeError, ValueError):
        return str(v)


_PCT0 = lambda v: f"{v:.0%}"      # noqa: E731
_PCT1 = lambda v: f"{v:.1%}"      # noqa: E731
_INT = lambda v: f"{int(v)}"      # noqa: E731''')

# 2c) 稳定的面板指纹（hash() 受 PYTHONHASHSEED 影响，跨进程不可复现）
t = t.replace(
'''    syms = sorted(lab["symbol"].unique())
    panel_fp = {"n_rows": int(len(lab)), "n_days": int(lab["date"].nunique()),
                "n_symbols": len(syms),
                "dates_key": f"{lab['date'].min()}~{lab['date'].max()}",
                "symbols_key": str(abs(hash(tuple(syms))) % (10 ** 12))}''',
'''    import hashlib
    syms = sorted(lab["symbol"].unique())
    panel_fp = {"n_rows": int(len(lab)), "n_days": int(lab["date"].nunique()),
                "n_symbols": len(syms),
                "dates_key": f"{lab['date'].min()}~{lab['date'].max()}",
                # sha1 而非 hash()：后者受 PYTHONHASHSEED 影响，跨进程不可复现
                "symbols_key": hashlib.sha1(
                    ",".join(syms).encode()).hexdigest()[:16]}''')

# 2d) 表格：百分比格式 + 增加中位收益锚点
t = t.replace(
'''    row("IC 均值（主目标）", lambda r: r["ic"]["ic_mean"])
    row("ICIR（主目标）", lambda r: r["ic"]["icir"], "%.3f")
    row("IC>0 占比", lambda r: r["ic"]["ic_pos_share"], "%.1%")
    row("IC 天数", lambda r: r["ic"]["n_days"], "%d")
    row("IC 均值（毛收益）", lambda r: r["ic_raw"]["ic_mean"])
    row("十分位单调性（主）", lambda r: r["decile"]["monotonicity"], "%.3f")
    row("多空价差(顶-底, 主)", lambda r: r["decile"]["long_short"], "%.4f")
    row("多空胜率", lambda r: r["decile"]["ls_hit_rate"], "%.1%")
    row("Top-K 毛收益(主)", lambda r: r["topk"]["topk_mean_ret"])
    row("Top-K alpha 毛(主)", lambda r: r["topk"]["alpha_mean"])
    row("**Top-K alpha 净**(主)", lambda r: r["topk"]["alpha_mean_net"])
    row("alpha 配对 t(主)", lambda r: r["topk"]["alpha_t"], "%.2f")
    row("alpha>0 天数占比", lambda r: r["topk"]["alpha_hit_rate"], "%.1%")
    row("Top-K alpha 净(毛收益)", lambda r: r["topk_raw"]["alpha_mean_net"])
    row("十分位单调性（毛）", lambda r: r["decile_raw"]["monotonicity"], "%.3f")''',
'''    row("IC 均值（主目标）", lambda r: r["ic"]["ic_mean"])
    row("ICIR（主目标）", lambda r: r["ic"]["icir"], "%.3f")
    row("IC>0 占比", lambda r: r["ic"]["ic_pos_share"], _PCT1)
    row("IC 天数", lambda r: r["ic"]["n_days"], _INT)
    row("IC 均值（毛收益）", lambda r: r["ic_raw"]["ic_mean"])
    row("十分位单调性（主）", lambda r: r["decile"]["monotonicity"], "%.3f")
    row("多空价差(顶-底, 主)", lambda r: r["decile"]["long_short"], "%.4f")
    row("多空胜率", lambda r: r["decile"]["ls_hit_rate"], _PCT0)
    row("当日中位收益(均值)", lambda r: r["topk"]["median_ret_mean"])
    row("Top-K 组合收益 毛(主)", lambda r: r["topk"]["topk_mean_ret"])
    row("Top-K alpha 毛(主)", lambda r: r["topk"]["alpha_mean"])
    row("**Top-K alpha 净**(主)", lambda r: r["topk"]["alpha_mean_net"])
    row("alpha 单样本 t(主)", lambda r: r["topk"]["alpha_t"], "%.2f")
    row("alpha>0 天数占比", lambda r: r["topk"]["alpha_hit_rate"], _PCT0)
    row("Top-K alpha 净(毛收益)", lambda r: r["topk_raw"]["alpha_mean_net"])
    row("十分位单调性（毛）", lambda r: r["decile_raw"]["monotonicity"], "%.3f")''')

# 2e) 判定段落里的百分比/格式化
t = t.replace(
'''              f"  Top-K 名单重合 {_f(c['topk_overlap_mean'], '%.0%')}"''',
'''              f"  Top-K 名单重合 {_f(c['topk_overlap_mean'], _PCT0)}"''')

q.write_text(t, encoding="utf-8")
print("eval_ab patched: 窗口 off-by-one / 百分比 / sha1 指纹 / 表格")
