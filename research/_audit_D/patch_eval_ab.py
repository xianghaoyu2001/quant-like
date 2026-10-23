import pathlib
p = pathlib.Path(r"E:\ai-quant\scripts\eval_ab.py")
s = p.read_text(encoding="utf-8")

s = s.replace(
'''    return {"label": label, "path": str(path), "k": kk,
            "target": panel["target"], "raw_target": panel["raw_target"],''',
'''    return {"label": label, "path": str(path), "k": kk,
            "panel_fp": panel["panel_fp"],      # 同面板判定用（每报告自带指纹）
            "_pred": np.asarray(pred, dtype="float64"),
            "target": panel["target"], "raw_target": panel["raw_target"],''')

s = s.replace(
'''    panel_chk = check_same_panel([panel["panel_fp"]] * len(reports))''',
'''    panel_chk = check_same_panel([r["panel_fp"] for r in reports])''')

p.write_text(s, encoding="utf-8")
print("patched _pred + panel_fp")
