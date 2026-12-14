import pathlib
p = pathlib.Path(r"E:\ai-quant\tests\test_eval_holdout.py")
s = p.read_text(encoding="utf-8")
old = s[s.find("def test_compare_variants_reports_hac_and_naive():"):]
new = '''def test_compare_variants_reports_hac_and_naive():
    """compare_variants 必须同时给 HAC t 与朴素 t，且方向为 var-base。"""
    picks = {f"d{i:02d}": ["A"] for i in range(12)}
    ok = {(d, "A"): _path([10.0, 10.0 + 0.01 * (i % 4), 10.0 + 0.02 * (i % 3)])
          for i, d in enumerate(picks)}
    bad = {(d, "A"): _path([10.0, 10.0 - 0.03 * (i % 2), 10.0 - 0.02 * (i % 3)])
           for i, d in enumerate(picks)}
    a = rule_panel_report(picks, ok, {"hold": 2})
    b = rule_panel_report(picks, bad, {"hold": 2})
    v = compare_variants(b, a)              # var=a（更好）
    assert v["nw"] is not None and v["nw"]["n"] == 12
    assert v["nw"]["lags_used"] == min(2, 12 // 2)
    assert v["paired"]["t"] == pytest.approx(v["nw"]["t_naive"], rel=1e-9)
    assert v["delta"] > 0                    # var - base > 0 ⇒ 变体更好
    assert v["verdict"] == "VAR_BETTER"
    # 反向对比必须给出相反的方向
    assert compare_variants(a, b)["verdict"] == "VAR_WORSE"
'''
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("rewrote HAC compare test")
