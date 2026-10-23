import re, pathlib
p = pathlib.Path(r"E:\ai-quant\aiq\ml\eval_holdout.py")
s = p.read_text(encoding="utf-8")
# 序列不再四舍五入（统计必须可复现；IC 四舍五入会改变 mean/std）
s = s.replace('"ic_series": [[d, round(v, 6)] for d, v in ics]}',
              '"ic_series": [[d, float(v)] for d, v in ics]}')
s = s.replace('"alpha_series": [[d, round(a, 6)] for d, _t, a in rows],\n            "topk_series": [[d, round(t, 6)] for d, t, _a in rows]}',
              '"alpha_series": [[d, float(a)] for d, _t, a in rows],\n            "topk_series": [[d, float(t)] for d, t, _a in rows]}')
p.write_text(s, encoding="utf-8")
print("round(...) remaining:", len(re.findall(r"round\(", s)))
