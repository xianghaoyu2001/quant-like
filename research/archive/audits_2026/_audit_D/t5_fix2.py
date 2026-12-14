import pathlib
p = pathlib.Path(r"E:\ai-quant\tests\test_eval_holdout.py")
s = p.read_text(encoding="utf-8")

# 2) 止盈：改成盘中触发（open 低于触发价、high 超过）
s = s.replace(
"""    p = _path(opens=[10.0, 10.5, 11.0, 11.6, 11.2],
              highs=[10.1, 10.6, 11.2, 12.0, 11.3],
              lows=[9.9, 10.4, 10.9, 11.5, 11.1],
              closes=[10.0, 10.6, 11.1, 11.8, 11.2])""",
"""    p = _path(opens=[10.0, 10.5, 11.0, 11.4, 11.2],
              highs=[10.1, 10.6, 11.2, 12.0, 11.3],
              lows=[9.9, 10.4, 10.9, 11.3, 11.1],
              closes=[10.0, 10.6, 11.1, 11.8, 11.2])""")

# 3) T+1 是硬约束：min_hold_day=0 也不能当日卖（测试锁定该安全语义）
s = s.replace(
"""    # 允许当日卖（消融）→ 当日即触发
    s2 = simulate_holding(p, {"hold": 2, "stop_loss": 0.08, "min_hold_day": 0},
                          cost_rate=0.0)
    assert s2["exit_idx"] == 0 and s2["triggered"] is True""",
"""    # T+1 是硬约束：即使 min_hold_day=0 也不允许当日卖出（防 T+0 前视）
    s2 = simulate_holding(p, {"hold": 2, "stop_loss": 0.08, "min_hold_day": 0},
                          cost_rate=0.0)
    assert s2["exit_idx"] >= 1""")

# 4) ma_min_day：ma[0] 给值才能算斜率，否则 NaN 挡住第 1 天
s = s.replace(
"""              ma=[float("nan"), 10.0, 10.0, 10.0])
    s0 = simulate_holding(p, {"hold": 3, "ma_stop": 20, "ma_min_day": 0},
                          cost_rate=0.0)""",
"""              ma=[10.0, 10.0, 10.0, 10.0])
    s0 = simulate_holding(p, {"hold": 3, "ma_stop": 20, "ma_min_day": 0},
                          cost_rate=0.0)""")

# 5) min_names：两天都只剩 1 只 → 两天都被跳过
s = s.replace(
"""    # 只剩 1 只却要求 2 只 → 该日整天跳过
    rep2 = rule_panel_report(picks, paths, {"hold": 1}, cost_rate=0.0, min_names=2)
    assert "2026-08-03" not in dict(rep2["daily_net"])
    assert rep2["n_days"] == 1""",
"""    # 每天都只剩 1 只却要求 2 只 → 整张表为空（min_names 是逐日门槛）
    rep2 = rule_panel_report(picks, paths, {"hold": 1}, cost_rate=0.0, min_names=2)
    assert rep2["n_days"] == 0 and rep2["mean_net"] is None""")

# 6) 止损原因：改成盘中触发（open 高于触发价、low 破线）
s = s.replace(
"""    paths = {("d1", "A"): _path([10.0, 9.0, 9.0], highs=[10.0, 9.1, 9.0],
                                lows=[9.9, 8.9, 9.0], closes=[10.0, 9.0, 9.0])}""",
"""    paths = {("d1", "A"): _path(opens=[10.0, 9.6, 9.0],
                                highs=[10.0, 9.7, 9.1],
                                lows=[9.9, 9.4, 8.9],
                                closes=[10.0, 9.5, 9.0])}""")

# 7) SAME 用 3 天以上（n<3 且非全零 → INCONCLUSIVE 是正确的）
s = s.replace(
"""def test_compare_variants_identical_is_same():
    picks, paths = _two_day_picks()
    a = rule_panel_report(picks, paths, {"hold": 1})
    b = rule_panel_report(picks, paths, {"hold": 1})
    v = compare_variants(a, b)
    assert v["verdict"] == "SAME" and v["delta"] == pytest.approx(0.0)""",
"""def test_compare_variants_identical_is_same():
    picks = {f"d{i}": ["A"] for i in range(5)}
    paths = {(f"d{i}", "A"): _path([10.0, 10.2]) for i in range(5)}
    a = rule_panel_report(picks, paths, {"hold": 1})
    b = rule_panel_report(picks, paths, {"hold": 1})
    v = compare_variants(a, b)
    assert v["verdict"] == "SAME" and v["delta"] == pytest.approx(0.0)


def test_compare_variants_two_identical_days_still_same():
    \"\"\"逐日完全相同 → 即便只有 2 天也应判 SAME（不该说样本不足）。\"\"\"
    picks, paths = _two_day_picks()
    a = rule_panel_report(picks, paths, {"hold": 1})
    v = compare_variants(a, a)
    assert v["verdict"] == "SAME\""       # 全零差 → t=0""")

# 8) 方向断言：变体更差 → VAR_WORSE；反转后 → VAR_BETTER
s = s.replace(
"""    v = compare_variants(base, worse)
    assert v["verdict"] == "VAR_BETTER"            # 相对而言 base 更好
    v2 = compare_variants(worse, base)
    assert v2["verdict"] == "VAR_BETTER"           # 反过来变体更好
    assert v2["paired"]["t"] > 2""",
"""    # 方向约定：diff = var - base（t>0 ⇒ 变体更好）
    v = compare_variants(base, worse)
    assert v["verdict"] == "VAR_WORSE"             # 变体（跌）更差
    assert v["delta"] < 0
    v2 = compare_variants(worse, base)
    assert v2["verdict"] == "VAR_BETTER"           # 把好的当变体 → 更好
    assert v2["paired"]["t"] > 2 and v2["delta"] > 0""")
p.write_text(s, encoding="utf-8")
print("tests patched")
