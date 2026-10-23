import pathlib
p = pathlib.Path(r"E:\ai-quant\aiq\ml\eval_holdout.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'''    var = var / n
    se_nw = float(math.sqrt(var)) if var > 0 else None
    sd = float(x.std(ddof=1))
    se_naive = sd / math.sqrt(n) if sd > 0 else None''',
'''    var = var / n
    # 零方差容差（常数序列的浮点残差 ~1e-18，不能当成"有方差"）
    se_nw = float(math.sqrt(var)) if var > EPS_STD ** 2 else None
    # 朴素标准误用同一方差族（γ0/n）而非 ddof=1——这样 L=0 时 t_nw ≡ t_naive，
    # 让"关闭修正"成为连续端点，避免读表时误以为差在修正上。
    se_naive = float(math.sqrt(gamma0 / n)) if gamma0 > EPS_STD ** 2 else None''')
p.write_text(s, encoding="utf-8")
import ast; ast.parse(s); print("patched")
