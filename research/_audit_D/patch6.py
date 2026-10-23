import pathlib
q = pathlib.Path(r"E:\ai-quant\scripts\eval_ab.py")
t = q.read_text(encoding="utf-8")

t = t.replace(
'''    row("IC 均值(超额, 与注册同口径)", lambda r: (r.get("ic_excess") or {}).get("ic_mean"))''',
'''    row("IC(超额)※与毛收益同秩", lambda r: (r.get("ic_excess") or {}).get("ic_mean"))''')

t = t.replace(
'''    print("-" * len(head))
    print("十分位各档均值（主目标，第 1 档=预测最低）：")''',
'''    print("-" * len(head))
    print("※ Spearman IC 对\\"每日减去同一常数\\"免疫 → ret_fwd_excess 与 ret_fwd 的 IC 恒等；")
    print("  唯一会改变排序的目标变换是按 (日,行业) 去均值（主目标），它与原始收益口径不可互换。")
    print("十分位各档均值（主目标，第 1 档=预测最低）：")''')

q.write_text(t, encoding="utf-8")
print("patched: 同秩说明")
