"""冻结版打包断言（P1-1）：发布前确认关键依赖真的进了 _internal。

背景（2026-10-25 审查，已复核·证实）：`aiq-dashboard.spec` 曾把 pyarrow 放进
excludes，而 streamlit 1.60 的 st.dataframe/st.line_chart 对 arrow 序列化是
裸 import、无回退 → 打包版面板所有表格在**运行时**才抛错；源码模式装了
pyarrow 所以完全看不出来。requests 同样缺失（HTTP 相关页签/按钮失效）。

用法：python scripts/verify_frozen_build.py [dist_dir]
退出码 0=通过，1=缺包（禁止发布）。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 必须能在冻结环境里 import 的包（缺一个就说明 panels 的某类功能会运行时崩）
REQUIRED = {
    "pyarrow": "st.dataframe / st.line_chart 的 arrow 序列化（无回退）",
    "requests": "面板与 CLI 的 HTTP 抓取",
    "yaml": "配置读取",
    "psutil": "进程/资源面板",
    "scipy": "统计与评估",
    "lightgbm": "模型推理",
    "pandas": "数据处理",
    "numpy": "数值计算",
}


def _has_module(root: Path, name: str) -> bool:
    """模块是否进了冻结产物。

    两条判据（**必须都查**，否则会误判）：
    ① 文件系统：扩展模块（.pyd）与带数据文件的包会解成目录/文件；
       纯 Python 包**不会**解出来——PyInstaller 把它们编进 PYZ 归档，
       在 onedir 模式下该归档**内嵌在 exe 里**（实测 requests 属于此类：
       _internal 无 requests/ 目录，但 exe 字节流里有 requests.* 模块名）。
    ② 归档：扫描 dist 下可执行文件的字节流（轻量启发式，够用且无需
       依赖 pyi-archive_viewer 的交互界面）。
    """
    if any((root / c).exists() for c in (name, f"{name}.py",
                                        f"{name}-{chr(42)}.dist-info")):
        return True
    exe_dir = root.parent if root.name == "_internal" else root
    for exe in exe_dir.glob("*.exe"):
        try:
            blob = exe.read_bytes()
        except OSError:
            continue
        # 模块名以 "pkg." 或 "pkg/" 形式出现在归档字节流里即认为已打包
        if f"{name}.".encode() in blob or f"{name}/".encode() in blob:
            return True
    return False


def main(argv: list[str]) -> int:
    dist = Path(argv[1]) if len(argv) > 1 else Path("dist/aiq-dashboard")
    internal = dist / "_internal"
    root = internal if internal.exists() else dist
    print(f"检查冻结产物: {root}")
    if not root.exists():
        print(f"FAIL: 目录不存在: {root}")
        return 1
    missing = []
    for name, why in REQUIRED.items():
        ok = _has_module(root, name)
        print(f"  {'OK  ' if ok else 'MISS'} {name:12s} {why}")
        if not ok:
            missing.append(name)
    exe = (dist / "aiq-dashboard.exe") if (dist / "aiq-dashboard.exe").exists() \
        else (dist / "aiq-dashboard")
    print(f"  {'OK  ' if exe.exists() else 'MISS'} 可执行文件 {exe.name}")
    if not exe.exists():
        missing.append("exe")
    if missing:
        print(f"\nFAIL: 缺 {', '.join(missing)} —— 禁止发布（表格/按钮会在运行时崩）")
        return 1
    print("\nPASS: 冻结产物完整")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
