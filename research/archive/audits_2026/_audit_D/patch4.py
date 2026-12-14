import pathlib
q = pathlib.Path(r"E:\ai-quant\scripts\eval_ab.py")
t = q.read_text(encoding="utf-8")

# 保留 registry 原值，便于检测 --train-end 覆盖冲突
t = t.replace(
'''    ver, train_end, src = None, None, None
    rows = []''',
'''    ver, train_end, src, train_end_reg = None, None, None, None
    rows = []''')
t = t.replace(
'''            if row["path"] and str(Path(row["path"]).resolve()).lower() == key:
                ver, train_end = row["model_version"], row["train_end_date"]
                src = "registry"
                break''',
'''            if row["path"] and str(Path(row["path"]).resolve()).lower() == key:
                ver, train_end = row["model_version"], row["train_end_date"]
                train_end_reg = row["train_end_date"]
                src = "registry"
                break''')
t = t.replace(
'''            if mv and mv in stem and row["train_end_date"]:
                train_end = row["train_end_date"]
                src = f"inherited:{mv}"
                break''',
'''            if mv and mv in stem and row["train_end_date"]:
                train_end = row["train_end_date"]
                train_end_reg = row["train_end_date"]
                src = f"inherited:{mv}"
                break''')
t = t.replace(
'''    return {"path": path, "version": ver, "train_end": train_end,
            "train_end_source": src}''',
'''    return {"path": path, "version": ver, "train_end": train_end,
            "train_end_registry": train_end_reg, "train_end_source": src}''')

# 覆盖冲突告警（可被静默覆盖的护栏不是护栏）
t = t.replace(
'''    for r in resolved:
        src = r["train_end_source"]
        print(f"  模型 {r['version']:<34} train_end={r['train_end'] or '?'}"
              f"{'' if not src else ' (' + src + ')'}  {r['path'].name}")''',
'''    override_conflicts = []
    for r in resolved:
        src = r["train_end_source"]
        print(f"  模型 {r['version']:<34} train_end={r['train_end'] or '?'}"
              f"{'' if not src else ' (' + src + ')'}  {r['path'].name}")
        reg = r.get("train_end_registry")
        if args.train_end and reg and str(reg)[:10] > str(args.train_end)[:10]:
            override_conflicts.append((r["version"], reg, args.train_end))
    if override_conflicts:
        print("\\n  ⚠ **--train-end 覆盖与 registry 冲突**（声明比实际更早 → 放宽护栏）：")
        for ver, reg, ov in override_conflicts:
            print(f"      {ver}: registry={reg}  声明={ov}")
        print("      本次结论**不得**作为上线证据；仅可用于调试流程。")''')

q.write_text(t, encoding="utf-8")
print("patched: train_end_registry + 覆盖冲突告警")
