import pathlib
p = pathlib.Path(r"E:\ai-quant\aiq\ml\eval_holdout.py")
s = p.read_text(encoding="utf-8")

# 1) normalize_rule 默认参数（否则 normalize_rule() 取不到默认值）
s = s.replace("def normalize_rule(rule: dict | None) -> dict:",
              "def normalize_rule(rule: dict | None = None) -> dict:")

# 2) min_hold_day 文档：T+1 是硬约束，0 也不允许当日卖出
s = s.replace(
'    "min_hold_day": 1,   # T+1：最早可在入场次日卖出（0=允许当日，仅用于消融）',
'    "min_hold_day": 1,   # T+1 硬约束：最早入场次日卖出（设 0 也按下限 1 处理）')

# 3) compare_variants 方向修正：diff 必须是 var - base（否则 VERDICT 语义反了）
s = s.replace(
'''    pa = _paired(base["daily_net"], var["daily_net"])
    t = pa.get("t")
    dm = pa.get("diff_mean")''',
'''    # 方向：diff = var - base（t>0 ⇒ 变体更好）。方向写反会让整张表读反，务必保持。
    pa = _paired(var["daily_net"], base["daily_net"])
    t = pa.get("t")
    dm = pa.get("diff_mean")''')
s = s.replace(
'''    return {"paired": pa, "verdict": verdict, "meaning": meaning,
            "base_mean": base.get("mean_net"), "var_mean": var.get("mean_net"),
            "delta": dm, "name_base": name_base, "name_var": name_var}''',
'''    return {"paired": pa, "verdict": verdict, "meaning": meaning,
            "base_mean": base.get("mean_net"), "var_mean": var.get("mean_net"),
            "delta": dm, "n_days": pa.get("n"), "name_base": name_base,
            "name_var": name_var}''')

# 4) _paired：逐日差全为 0 就是"完全平手"，不该因 n<3 判成样本不足
s = s.replace(
'''    n = len(diffs)
    mean, std = _mean_std(diffs)
    if n < 3:
        return {"n": n, "diff_mean": mean, "se": None, "t": None}''',
'''    n = len(diffs)
    mean, std = _mean_std(diffs)
    if n >= 1 and max(abs(x) for x in diffs) < 1e-15:
        return {"n": n, "diff_mean": 0.0, "se": 0.0, "t": 0.0}   # 逐日完全相同
    if n < 3:
        return {"n": n, "diff_mean": mean, "se": None, "t": None}''')
p.write_text(s, encoding="utf-8")
print("module patched: normalize_rule 默认 / compare_variants 方向 / _paired 全零")
