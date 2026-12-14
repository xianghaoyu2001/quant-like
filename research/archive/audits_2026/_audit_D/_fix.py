import pathlib
p = pathlib.Path(r"E:\ai-quant\research\_audit_D\t5_patch_holdout.py")
t = p.read_text(encoding="utf-8")
t = t.replace("import pathlib", "import pathlib", 1)
p.write_text("import pathlib\n" + t.replace("import pathlib\n", "", 1), encoding="utf-8")
