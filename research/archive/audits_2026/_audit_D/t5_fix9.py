import pathlib
p = pathlib.Path(r"E:\ai-quant\scripts\eval_rules.py")
s = p.read_text(encoding="utf-8")

# 新增 --k-grid：仓位集中度对比（每日持仓数 = 仓位方案的唯一实现杠杆）
s = s.replace(
'''    ap.add_argument("--min-names", type=int, default=1)''',
'''    ap.add_argument("--k-grid", default=None,
                    help="仓位集中度对比：逗号分隔的每日持仓数（如 3,5,10）；"
                         "缺省不跑。K 就是仓位方案（单只权重≈1/K）")
    ap.add_argument("--min-names", type=int, default=1)''')

s = s.replace(
'''    print_selection_bias(prod_reports, rec_reports)''',
'''    # ---- 仓位方案（集中度）：同一批日期上比较不同 K ----
    if args.k_grid:
        ks = [int(x) for x in str(args.k_grid).split(",") if str(x).strip()]
        print("\\n" + "=" * 108)
        print("仓位方案对比（每日持仓数 K ≈ 单只权重 1/K；baseline 无风控，"
              f"持有 {main_h} 日）")
        print("=" * 108)
        okd = [d for d in pred_meta["days"] if _fwd_days(d) >= main_h + 1]
        print(f"共同日期 {len(okd)} 个")
        print(f"{'K':<6}{'单只权重':>10}{'逐期均值':>12}{'踩中率':>8}"
              f"{'HAC t vs K=最小':>18}{'判定':>16}{'笔数':>8}")
        print("-" * 108)
        base_k_rep = None
        from aiq.ml.eval_holdout import compare_variants
        for kk in sorted(ks):
            pk = top_k_by_day({d: pred_scores[d] for d in okd}, kk)
            paths, _ = build_paths(pk, bars, trade_idx, all_dates, main_h)
            rep = rule_panel_report(pk, paths, {"hold": main_h},
                                    cost_rate=cost_rate, min_names=args.min_names)
            if base_k_rep is None:
                base_k_rep, t, vd = rep, "—", "(基准)"
            else:
                c = compare_variants(base_k_rep, rep)
                t = _num((c.get("nw") or {}).get("t_nw"))
                vd = c["verdict"]
            print(f"{kk:<6}{1.0 / kk:>9.0%}{_pct(rep['mean_net']):>12}"
                  f"{(rep['hit_rate'] or 0) * 100:>7.0f}%{t:>18}{vd:>16}"
                  f"{rep['n_trades']:>8}")
        print("注：K 越大单只权重越小、分散越高；mean_net 是**每期组合**收益，"
              "不同 K 之间可直接比（同为等权组合）。")

    print_selection_bias(prod_reports, rec_reports)''')
p.write_text(s, encoding="utf-8")
import ast; ast.parse(s); print("k-grid added")
