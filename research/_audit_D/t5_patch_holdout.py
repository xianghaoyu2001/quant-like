import pathlib

# ============================================================================
# 追加：规则反事实评估（task-12 / T5）
# ============================================================================
'''
extra = r'''

# ===========================================================================
# 7) 规则反事实评估：逐日 Top-K × 退出规则网格
#
# 为什么需要这一段（T5 的方法论动机）
# ---------------------------------------------------------------------------
# 现有风控结论基于「recommendation 表里 214 笔推荐」——那是**经过 11 层过滤器
# 选择后**才产生的样本：能被推荐的标的本身就是"模型高分 + 未持仓 + 过了冷却/
# 趋势/利空/LLM/行业配额"的交集。用它评估"止损 8% 好还是 12% 好"，样本既小
# （214 笔、41 个日期）又带选择偏差（被推荐者天然是当日最强的一小撮）。
#
# 正确做法：拿**生产预测的逐日全截面**（prediction 表，每日 3700+ 主轨 / 555
# 科创）构造"每决策日买 top-K"的反事实组合，在同一批标的上比较不同退出规则。
# 这样 ① 候选集不受推荐环节筛选；② 规则之间是**同标的配对**，差异只来自退出
# 时点；③ 样本量按天 × K 扩张一个数量级。
#
# 三条必须守住的口径纪律
# ---------------------------------------------------------------------------
# 1. **逐日截面**：`top_k_by_day` 只在单日字典内排序，绝不跨日混池（跨日混池会
#    把"某天模型整体分数偏高"当成选股能力）。
# 2. **重叠窗口不算独立样本**：相邻决策日的 h=20 持有期高度重叠，故**绝对水平**
#    的显著性被高估（朴素 t 不可当 p 值用）；但**同日同标的的配对差**在重叠结构
#    上相互抵消，配对 t 才是这里唯一可信的推断工具。本模块因此只报配对 t，
#    不报"复利净值曲线"（会把重叠窗口错当连续收益复合）。
# 3. **手数/涨跌停**：买入日一字涨停（open ≥ limit_up）或停牌 → 该标的不计入
#    当日组合（由调用方过滤），避免用"买不到的价"算收益。

RULE_DEFAULTS = {
    "hold": 20,          # 持有交易日数（= 退出 close 相对入场日的索引偏移）
    "stop_loss": None,   # 成本止损（正数，如 0.08）；None=关
    "take_profit": None, # 固定止盈（如 0.15）；None=关
    "trailing": None,    # 移动止盈（收盘价峰值回撤，如 0.10）；None=关
    "ma_stop": None,     # 均线止损周期（如 20）；None=关
    "ma_slope_ok": True, # 均线止损是否要求"均线走平/向上"（生产 exit_reasons 语义）
    "ma_min_day": 2,     # 均线/时间类规则的最小持有日（生产 days_held>=2）
    "min_hold_day": 1,   # T+1：最早可在入场次日卖出（0=允许当日，仅用于消融）
}


def normalize_rule(rule: dict | None) -> dict:
    """补齐默认值并做取值校验（CLI 与测试共用同一套语义）。"""
    r = dict(RULE_DEFAULTS)
    r.update({k: v for k, v in (rule or {}).items() if k in RULE_DEFAULTS})
    if not isinstance(r["hold"], (int, float)) or r["hold"] < 1:
        raise ValueError("rule.hold 必须是 >=1 的交易日数")
    r["hold"] = int(r["hold"])
    for k in ("stop_loss", "take_profit", "trailing"):
        v = r[k]
        if v is not None and not (0 < float(v) < 1):
            raise ValueError(f"rule.{k} 必须是 (0,1) 或 None")
        r[k] = (float(v) if v is not None else None)
    r["ma_stop"] = (int(r["ma_stop"]) if r["ma_stop"] else None)
    r["ma_min_day"] = int(r["ma_min_day"])
    r["min_hold_day"] = int(r["min_hold_day"])
    r["ma_slope_ok"] = bool(r["ma_slope_ok"])
    return r


def top_k_by_day(scores_by_day: dict, k: int) -> dict:
    """{day: {symbol: score}} → {day: [symbol,...]}（逐日截面 top-K）。

    逐日**独立**排序：只在单日字典内比较，结构上不可能跨日混池。
    分值并列时按 symbol 升序（确定性，不依赖 dict 插入序）。
    """
    if k is None or int(k) <= 0:
        raise ValueError("k 必须为正整数")
    out: dict[str, list[str]] = {}
    for day in sorted(scores_by_day):
        sc = scores_by_day[day] or {}
        clean = [(s, float(v)) for s, v in sc.items()
                 if v is not None and np.isfinite(v)]
        clean.sort(key=lambda kv: (-kv[1], kv[0]))
        out[str(day)] = [s for s, _v in clean[:int(k)]]
    return out


def simulate_holding(path: dict, rule: dict | None = None,
                     cost_rate: float = 0.0) -> dict:
    """单标的一条持有路径 → 退出时点/价格/原因/净收益（纯函数）。

    path: {"open": [...], "high": [...], "low": [...], "close": [...],
           "limit_up": [...]?, "ma": [...]?}，**索引 0 = 入场日（T+1）**，
    长度必须 > rule["hold"]。`ma` 为与 path 对齐的 as-of 均线（可含 NaN）。

    退出优先级（同日内）：成本止损 → 止盈 → 移动止盈 → 均线止损 → 到期。
    买入日（index 0）不可卖（T+1），故所有退出规则从 `min_hold_day` 起生效。

    返回 {entry, exit_idx, exit_price, reason, gross_ret, net_ret, triggered}
    """
    r = normalize_rule(rule)
    o = np.asarray(path["open"], dtype="float64")
    h = np.asarray(path["high"], dtype="float64")
    l = np.asarray(path["low"], dtype="float64")
    c = np.asarray(path["close"], dtype="float64")
    hold = int(r["hold"])
    if len(c) <= hold:
        raise ValueError(f"路径长度 {len(c)} 不足 hold+1={hold + 1}")
    entry = float(o[0])
    if not np.isfinite(entry) or entry <= 0:
        raise ValueError("入场价非法")
    peak = float(c[0])
    first = max(1, int(r["min_hold_day"]))
    ma = np.asarray(path.get("ma", []), dtype="float64") if path.get("ma") else None

    exit_idx, exit_price, reason = hold, float(c[hold]), "到期"
    for j in range(first, hold + 1):
        # 1) 成本止损：跳空开盘优先按开盘成交（更差），否则按触发价
        if r["stop_loss"] is not None:
            trig = entry * (1.0 - r["stop_loss"])
            if o[j] <= trig:
                exit_idx, exit_price, reason = j, float(o[j]), "成本止损(跳空)"
                break
            if l[j] <= trig:
                exit_idx, exit_price, reason = j, float(trig), "成本止损"
                break
        # 2) 固定止盈：跳空高开按开盘（更好），否则按触发价
        if r["take_profit"] is not None:
            trig = entry * (1.0 + r["take_profit"])
            if o[j] >= trig:
                exit_idx, exit_price, reason = j, float(o[j]), "止盈(跳空)"
                break
            if h[j] >= trig:
                exit_idx, exit_price, reason = j, float(trig), "止盈"
                break
        # 3) 移动止盈（收盘价峰值回撤）——先更新峰值再检查，新高日 dd=0 不触发
        if r["trailing"] is not None:
            peak = max(peak, float(c[j]))
            if peak > 0 and (c[j] / peak - 1.0) <= -r["trailing"]:
                exit_idx, exit_price, reason = j, float(c[j]), "移动止盈"
                break
        # 4) 均线止损（可要求均线走平/向上——生产 exit_reasons:66 的语义）
        if r["ma_stop"] is not None and ma is not None and j >= int(r["ma_min_day"]):
            mj = ma[j] if j < len(ma) else np.nan
            mp = ma[j - 1] if 0 <= j - 1 < len(ma) else np.nan
            if np.isfinite(mj) and np.isfinite(c[j]) and c[j] < mj:
                ok = True
                if r["ma_slope_ok"]:
                    ok = bool(np.isfinite(mp) and mj >= mp * 0.995)
                if ok:
                    exit_idx, exit_price, reason = j, float(c[j]), "均线止损"
                    break
        if j == hold:
            break
    gross = exit_price / entry - 1.0
    return {"entry": entry, "exit_idx": int(exit_idx),
            "exit_price": float(exit_price), "reason": reason,
            "gross_ret": float(gross),
            "net_ret": float(gross - cost_rate),
            "triggered": bool(exit_idx < hold)}


def rule_panel_report(picks_by_day: dict, paths: dict, rule: dict | None = None,
                      cost_rate: float = 0.0, min_names: int = 1) -> dict:
    """逐日「等权买入 top-K + 统一退出规则」→ 组合收益序列与退出原因分布。

    picks_by_day: {day: [symbol,...]}（`top_k_by_day` 的输出）
    paths: {(day, symbol): path_dict}（缺该键 = 当日买不到/无行情 → 跳过该标的）
    min_names: 当日有效标的少于此数则整天跳过（避免单票日主导）

    返回 {rule, n_days, n_trades, n_skipped, daily_net:[[day,ret]],
          mean_net, std_net, hit_rate, avg_exit_idx, hold_win_rate,
          reason_mix: {reason: n}, reason_share}
    """
    r = normalize_rule(rule)
    daily: list[list] = []
    reasons: dict[str, int] = {}
    exit_idxs: list[int] = []
    n_skip = 0
    for day in sorted(picks_by_day):
        rets = []
        for sym in picks_by_day[day]:
            p = paths.get((day, sym))
            if not p:
                n_skip += 1
                continue
            try:
                sim = simulate_holding(p, r, cost_rate)
            except ValueError:
                n_skip += 1
                continue
            rets.append(sim["net_ret"])
            reasons[sim["reason"]] = reasons.get(sim["reason"], 0) + 1
            exit_idxs.append(sim["exit_idx"])
        if len(rets) < max(1, int(min_names)):
            continue
        daily.append([str(day), float(np.mean(rets))])
    vals = [v for _d, v in daily]
    mean, std = _mean_std(vals)
    tot = sum(reasons.values()) or 1
    return {"rule": r, "n_days": len(daily), "n_trades": int(tot),
            "n_skipped": n_skip, "daily_net": daily,
            "mean_net": mean, "std_net": std,
            "hit_rate": (float(np.mean([v > 0 for v in vals])) if vals else None),
            "avg_exit_idx": (float(np.mean(exit_idxs)) if exit_idxs else None),
            "reason_mix": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
            "reason_share": {k: v / tot for k, v in
                             sorted(reasons.items(), key=lambda kv: -kv[1])}}


def compare_variants(base: dict, var: dict, name_base: str = "baseline",
                     name_var: str = "variant") -> dict:
    """两个规则变体的同日配对比较（唯一可信的推断口径，见模块注释）。

    返回 {paired:{n,diff_mean,se,t}, verdict, meaning, base_mean, var_mean}。
    verdict：VAR_BETTER / VAR_WORSE / WEAK_* / SAME（|t|<1 视为无差异）。
    """
    pa = _paired(base["daily_net"], var["daily_net"])
    t = pa.get("t")
    dm = pa.get("diff_mean")
    if t is None:
        verdict, meaning = "INCONCLUSIVE", "配对日期不足"
    elif t >= T_CLEAR:
        verdict, meaning = "VAR_BETTER", "变体更好（t≥2，同日配对）"
    elif t <= -T_CLEAR:
        verdict, meaning = "VAR_WORSE", "变体更差（t≤-2，同日配对）"
    elif abs(t) >= T_WEAK:
        verdict = "WEAK_BETTER" if t > 0 else "WEAK_WORSE"
        meaning = "弱倾向（1≤|t|<2），加样本/加天数再判"
    else:
        verdict, meaning = "SAME", "无统计差异（|t|<1）"
    return {"paired": pa, "verdict": verdict, "meaning": meaning,
            "base_mean": base.get("mean_net"), "var_mean": var.get("mean_net"),
            "delta": dm, "name_base": name_base, "name_var": name_var}
'''
p = pathlib.Path(r"E:\ai-quant\aiq\ml\eval_holdout.py")
s = p.read_text(encoding="utf-8")
assert "def simulate_holding" not in s, "already patched"
s = s.rstrip() + "\n" + extra
p.write_text(s, encoding="utf-8")
print("appended rule-eval section; total lines:", len(s.splitlines()))
