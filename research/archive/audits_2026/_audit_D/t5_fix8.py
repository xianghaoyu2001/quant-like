import pathlib
p = pathlib.Path(r"E:\ai-quant\aiq\ml\eval_holdout.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'''    gamma0 = float(np.dot(e, e) / n)
    var = gamma0
    for j in range(1, L + 1):
        gj = float(np.dot(e[j:], e[:-j]) / n)
        var += 2.0 * (1.0 - j / (L + 1.0)) * gj''',
'''    # 自协方差统一用 1/(n-1)（与 _paired 的 ddof=1 同族）——这样 L=0 时
    # t_nw 与 _paired 的朴素 t 完全相等，报表里两列可直接对照。
    den = max(n - 1, 1)
    gamma0 = float(np.dot(e, e) / den)
    var = gamma0
    for j in range(1, L + 1):
        gj = float(np.dot(e[j:], e[:-j]) / den)
        var += 2.0 * (1.0 - j / (L + 1.0)) * gj''')
s = s.replace(
'''    # 朴素标准误用同一方差族（γ0/n）而非 ddof=1——这样 L=0 时 t_nw ≡ t_naive，
    # 让"关闭修正"成为连续端点，避免读表时误以为差在修正上。
    se_naive = float(math.sqrt(gamma0 / n)) if gamma0 > EPS_STD ** 2 else None''',
'''    # 朴素标准误与 HAC 同族（γ0/n，γ0 用 ddof=1）→ L=0 时 t_nw ≡ t_naive，
    # 也 ≡ _paired 的 t，"关闭修正"是连续端点而非另一套口径。
    se_naive = float(math.sqrt(gamma0 / n)) if gamma0 > EPS_STD ** 2 else None''')
p.write_text(s, encoding="utf-8")
import ast; ast.parse(s); print("patched: ddof 统一")
