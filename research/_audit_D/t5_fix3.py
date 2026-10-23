import pathlib
p = pathlib.Path(r"E:\ai-quant\scripts\eval_rules.py")
s = p.read_text(encoding="utf-8")
old1 = s[s.find("print(\"  （绝对收益不可比"):]
old1 = old1[:old1.find("\n")]
new1 = 'print("  （绝对收益不可比：两条路径候选集不同；可比的是「相对 baseline 的方向」）")'
s = s.replace(old1, new1)
old2 = s[s.find("print(\"注：差值 >0 表示"):]
old2 = old2[:old2.find("\n")]
new2 = 'print("注：差值 >0 表示「推荐筛选后更强」，<0 表示推荐环节反而拿到更弱的标的。")'
s = s.replace(old2, new2)
p.write_text(s, encoding="utf-8")
import ast
ast.parse(s)
print("fixed & syntax OK")
