import pathlib, re
p = pathlib.Path(r"E:\ai-quant\scripts\eval_rules.py")
s = p.read_text(encoding="utf-8")

# 表格增加 HAC t 与朴素 t（重叠窗口诊断）
s = s.replace(
'''    print(f"{'规则变体':<26}{'逐期均值':>10}{'踩中率':>8}{'Δ vs baseline':>15}"
          f"{'配对t':>8}{'判定':>14}{'平均退出日':>10}  退出原因")
    print("-" * 108)''',
'''    print(f"{'规则变体':<26}{'逐期均值':>10}{'踩中率':>8}{'Δ vs baseline':>15}"
          f"{'HAC t':>8}{'朴素t':>8}{'判定':>14}{'平均退出日':>9}  退出原因")
    print("-" * 108)''')
s = s.replace(
'''        if "vs_base" in r:
            cmp = r["vs_base"]
            delta = _pct(cmp["delta"])
            t = _num((cmp["paired"] or {}).get("t"))
            verdict = cmp["verdict"]
        else:
            delta, t, verdict = "—", "—", "(基准)"
        mix = " ".join(f"{k}:{v}" for k, v in list(rep["reason_mix"].items())[:3])
        print(f"{r['name']:<26}{_pct(rep['mean_net']):>10}"
              f"{(rep['hit_rate'] or 0) * 100:>7.0f}%{delta:>15}{t:>8}"
              f"{verdict:>14}{_num(rep['avg_exit_idx'], 1):>10}  {mix}")''',
'''        if "vs_base" in r:
            cmp = r["vs_base"]
            delta = _pct(cmp["delta"])
            t = _num((cmp.get("nw") or {}).get("t_nw"))
            t0 = _num((cmp.get("nw") or {}).get("t_naive"))
            verdict = cmp["verdict"]
        else:
            delta, t, t0, verdict = "—", "—", "—", "(基准)"
        mix = " ".join(f"{k}:{v}" for k, v in list(rep["reason_mix"].items())[:3])
        print(f"{r['name']:<26}{_pct(rep['mean_net']):>10}"
              f"{(rep['hit_rate'] or 0) * 100:>7.0f}%{delta:>15}{t:>8}{t0:>8}"
              f"{verdict:>14}{_num(rep['avg_exit_idx'], 1):>9}  {mix}")''')
s = s.replace(
'''    print(f"（样本：{rows[0]['report']['n_days']} 个决策日 / "
          f"{rows[0]['report']['n_trades']} 笔，买不到剔除 "
          f"{rows[0]['report']['n_skipped']} 笔）")''',
'''    print(f"（样本：{rows[0]['report']['n_days']} 个决策日 / "
          f"{rows[0]['report']['n_trades']} 笔，买不到剔除 "
          f"{rows[0]['report']['n_skipped']} 笔）")
    print("  判定用 HAC(Newey-West, L=持有期) t——重叠窗口下朴素 t 会高估显著性；"
          "两列差距越大说明重叠越严重。")''')

# 交叉验证表也带 HAC t
s = s.replace(
'''        print(f"{name:<26}{vp:>26}{vq:>26}{tag:>10}")''',
'''        tp = _num(((p[name].get("vs_base") or {}).get("nw") or {}).get("t_nw"))
        tq = _num(((q.get(name, {}).get("vs_base") or {}).get("nw") or {}).get("t_nw"))
        print(f"{name:<26}{vp + ' (t=' + tp + ')':>26}"
              f"{vq + ' (t=' + tq + ')':>26}{tag:>10}")''')
p.write_text(s, encoding="utf-8")
import ast; ast.parse(s); print("script patched & OK")
