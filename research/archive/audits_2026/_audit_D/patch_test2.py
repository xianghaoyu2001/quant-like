import pathlib
p = pathlib.Path(r"E:\ai-quant\tests\test_eval_holdout.py")
s = p.read_text(encoding="utf-8")
if "test_topk_alpha_exposes_median_anchor" not in s:
    s = s.replace(
"""def test_apply_cost_arithmetic():""",
"""def test_topk_alpha_exposes_median_anchor():
    \"\"\"alpha 的可读锚点：median_ret_mean 必须 = topk_mean_ret - alpha_mean。\"\"\"
    r = topk_alpha(*_cols(_panel(sign=1.0)), k=5)
    assert r["median_ret_mean"] == pytest.approx(0.0495, abs=1e-12)
    assert r["topk_mean_ret"] - r["alpha_mean"] == pytest.approx(
        r["median_ret_mean"], abs=1e-12)


def test_apply_cost_arithmetic():""")
    p.write_text(s, encoding="utf-8")
    print("test added")
else:
    print("already present")
