import pathlib
p = pathlib.Path(r"E:\ai-quant\tests\test_eval_holdout.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
"""    paths_ok = {(d, "A"): _path([10.0, 10.2]) for d in picks}
    paths_bad = {(d, "A"): _path([10.0, 9.9]) for d in picks}""",
"""    paths_ok = {(d, "A"): _path([10.0, 10.2, 10.3]) for d in picks}
    paths_bad = {(d, "A"): _path([10.0, 9.9, 9.8]) for d in picks}""")
p.write_text(s, encoding="utf-8")
print("fixed")
