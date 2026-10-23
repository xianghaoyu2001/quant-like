import pathlib
p = pathlib.Path(r"E:\ai-quant\tests\test_eval_holdout.py")
s = p.read_text(encoding="utf-8")

s = s.replace(
'''    k1 = topk_alpha(*_cols(_panel(sign=1.0)), k=1)
    assert k1["alpha_mean"] == pytest.approx(0.0995, abs=1e-12)  # 0.0999-0.0495''',
'''    k1 = topk_alpha(*_cols(_panel(sign=1.0)), k=1)
    assert k1["alpha_mean"] == pytest.approx(0.0495, abs=1e-12)  # 0.099 - 0.0495''')

s = s.replace(
'''    q = p + rng.normal(0, 3.0, len(p))
    r = pred_correlation(p, q, d, symbols=df["symbol"].to_numpy(), k=5)
    assert 0.5 < r["daily_spearman_mean"] < 1.0
    assert r["equivalent"] is False''',
'''    q = p + rng.normal(0, 15.0, len(p))     # σ≈15 才能把名次相关压到 0.95 以下
    r = pred_correlation(p, q, d, symbols=df["symbol"].to_numpy(), k=5)
    assert 0.5 < r["daily_spearman_mean"] < 0.95
    assert r["equivalent"] is False''')

s = s.replace(
'''    r2 = compare_reports(b, a, name_a="B", name_b="A")
    assert r2["verdict"] == "A_WINS" and r2["winner"] == "A"   # 名字随参数走''',
'''    # verdict 指**槽位**（A=第一个参数 / B=第二个参数），winner 指**模型名**
    r2 = compare_reports(b, a, name_a="B", name_b="A")
    assert r2["verdict"] == "B_WINS" and r2["winner"] == "A"
    assert r2["paired"]["t"] < -2''')

s = s.replace(
'''    ic = np.array([v for _d, v in r["ic_series"]], dtype=float)
    assert r["ic_mean"] == pytest.approx(ic.mean(), rel=1e-12)''',
'''    ic = np.array([v for _d, v in r["ic_series"]], dtype=float)
    assert r["ic_mean"] == pytest.approx(ic.mean(), rel=1e-12)   # 序列不四舍五入''')
p.write_text(s, encoding="utf-8")
print("patched")
