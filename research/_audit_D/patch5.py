import pathlib
q = pathlib.Path(r"E:\ai-quant\scripts\eval_ab.py")
t = q.read_text(encoding="utf-8")

# 增加 ret_fwd_excess 口径的 IC —— 与既有注册指标（target_col=ret_fwd_excess）同口径可比
t = t.replace(
'''    prim = daily_cs_ic(pred, frame[panel["target"]], d, min_n=min_n)
    raw = daily_cs_ic(pred, frame[panel["raw_target"]], d, min_n=min_n)''',
'''    prim = daily_cs_ic(pred, frame[panel["target"]], d, min_n=min_n)
    raw = daily_cs_ic(pred, frame[panel["raw_target"]], d, min_n=min_n)
    # 与 evaluate_and_register_profiles --fast 的 target_col=ret_fwd_excess 同口径
    excess = (daily_cs_ic(pred, frame["ret_fwd_excess"], d, min_n=min_n)
              if "ret_fwd_excess" in frame.columns else {"ic_mean": None})''')
t = t.replace(
'''            "ic": prim, "ic_raw": raw,''',
'''            "ic": prim, "ic_raw": raw, "ic_excess": excess,''')

# 表格里加一行（放在"IC 均值（毛收益）"之后）
t = t.replace(
'''    row("IC 均值（毛收益）", lambda r: r["ic_raw"]["ic_mean"])''',
'''    row("IC 均值（毛收益）", lambda r: r["ic_raw"]["ic_mean"])
    row("IC 均值(超额, 与注册同口径)", lambda r: (r.get("ic_excess") or {}).get("ic_mean"))''')
q.write_text(t, encoding="utf-8")
print("patched: ic_excess")
