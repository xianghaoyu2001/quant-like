"""便携版打包脚本：aiq.exe + aiq-dashboard.exe（PyInstaller）。

用法：python scripts/build_portable.py [--skip-dashboard]
产物：dist/aiq.exe、dist/aiq-dashboard.exe（单文件，含全部依赖）
部署：scripts/deploy_portable.py 覆盖 E:/aiq-portable（保留 data/config/.env）

P（2026-08-26 重构）：
  - 弃用 spec 文件（build/*.spec 曾误删且不入 git），改为纯 CLI 参数——
    配置即代码，不再有本地态丢失风险。
  - workpath 迁至 D 盘（C 盘 200GB 已被吃满，Errno 28 打包失败实证）。
  - dashboard 关键配置（源自原 spec，launcher.py 注释佐证）：app.py 与 aiq 包
    以 --add-data 形式打入 _MEIPASS，launcher 运行时注入 sys.path。
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV = pathlib.Path(r"D:/ai-quant-data/venv/Scripts")
PYINST = VENV / "pyinstaller.exe"
WORK = pathlib.Path(r"D:/pyi_work")
DIST = ROOT / "dist"


# 原 spec 随 build/ 误删后从产物体积反推的排除集：245MB(原) vs 2926MB(无排除)
# ——这些 GUI/科学栈大件不在量化运行链路上，静态 import 不存在，纯防误收集。
# 原 spec 随 build/ 误删后从产物体积反推的排除集：245MB(原) vs 2926MB(无排除)
# ——GUI/科学栈大件不在量化运行链路上。
# ⚠ setuptools 不可排除：pkg_resources 被 akshare/yfinance 等运行时动态引用，
#   排除后 status 读不到模型 registry（148MB 版实证），必须保留。
EXCLUDES = [
    "tkinter", "matplotlib", "IPython", "pytest", "PyQt5",
    "torch", "tensorflow", "jupyter", "notebook", "sphinx",
    # P(2026-08-26 瘦身审计)：以下大件经 grep 实证 aiq/dashboard 源码零引用
    # （catboost329M ray107M xgboost97M plotly57M pydeck23M sympy66M）；
    # pyarrow84M 为 pandas 可选引擎误收——akshare/aiq 均无 import，
    # 且其 table.pxi 正是 onefile 解压崩溃(decompression -1)当事模块，排除=移除崩溃源。
    "catboost", "ray", "xgboost", "plotly", "pydeck", "sympy", "pyarrow",
]


def _build(name: str, entry: str, extra: list[str], onedir: bool = False) -> float:
    t0 = time.time()
    print(f"[build] 开始 {name} ...")
    # P(2026-08-26)：onefile 运行时解压全量到 C 盘 Temp(_MEI*) —— C 盘爆盘推手，
    # 且归档解压损坏面大（pyarrow table.pxi decompression -1 实证）、双同名进程假象。
    # onedir 文件平铺无运行时解压：三害皆除，exe 所在目录即 PROJECT_ROOT，部署布局不变。
    mode = "--onedir" if onedir else "--onefile"
    cmd = [str(PYINST), "--noconfirm", "--clean", mode,
           "--name", name,
           "--workpath", str(WORK / name),
           "--distpath", str(DIST)]
    for ex in EXCLUDES:
        cmd += ["--exclude-module", ex]
    cmd += [*extra, entry]
    print("[build] " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        raise SystemExit(f"打包失败: {name}（{dt:.0f}s）")
    print(f"[build] 完成 {name}（{dt:.0f}s）")
    return dt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-dashboard", action="store_true")
    parser.add_argument("--onedir", action="store_true",
                        help="aiq.exe 用 onedir 模式（推荐：免 Temp 解压，防归档损坏）")
    args = parser.parse_args()
    if not PYINST.exists():
        print(f"pyinstaller 不存在: {PYINST}（先 pip install pyinstaller）")
        return 1
    WORK.mkdir(parents=True, exist_ok=True)
    DIST.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # aiq.exe：入口 cli.py，静态 import 由 PyInstaller 自动分析（含 aiq 包）
    # P（2026-08-26）：akshare 运行时要读包内数据文件（calendar.json 等，
    # futures/cons.py import 期即加载），PyInstaller 不会自动收集——缺失则
    # cycle 启动即崩（13:00 周期静默失败实证），必须显式打入。
    _ak = VENV.parent / "Lib" / "site-packages" / "akshare"
    sep = ";" if sys.platform.startswith("win") else ":"
    _aiq_extra = []
    if _ak.exists():
        for d in ("file_fold", "datasets"):
            if (_ak / d).exists():
                _aiq_extra += ["--add-data", f"{_ak / d}{sep}akshare/{d}"]
    # P（2026-08-26 晚）：三方库 import 期即读的数据文件——PyInstaller 不自动收集,
    # 缺失则启动即崩且逐个报错(18:5x 连锁实证: jaraco lorem.txt → tzdata
    # Asia/Shanghai → sklearn estimator.css, 调度器被 watchdog 拉起又崩循环)。
    # 显式全量打入, 新增依赖时在此追加。
    _sp = VENV.parent / "Lib" / "site-packages"
    for _pkg_src, _dst in (
        (_sp / "setuptools" / "_vendor" / "jaraco" / "text", "setuptools/_vendor/jaraco/text"),
        (_sp / "tzdata", "tzdata"),
        (_sp / "sklearn" / "utils" / "_repr_html", "sklearn/utils/_repr_html"),
    ):
        if _pkg_src.exists():
            _aiq_extra += ["--add-data", f"{_pkg_src}{sep}{_dst}"]
        else:
            print(f"[build] WARN data dir missing (skip): {_pkg_src}")
    # PATCH-V2 (2026-08-26 evening): rehearsal cycle exposed more gaps --
    # certifi pem missing broke news/weixin/deepseek TLS all at once;
    # curl_cffi(+_cffi_backend pyd) broke akshare hk valuation import.
    for _pkg_src2, _dst2 in (
        (_sp / "certifi", "certifi"),
        (_sp / "curl_cffi", "curl_cffi"),
        (_sp / "cffi", "cffi"),
    ):
        if _pkg_src2.exists():
            _aiq_extra += ["--add-data", f"{_pkg_src2}{sep}{_dst2}"]
    import glob as _glob
    for _pyd in _glob.glob(str(_sp / "_cffi_backend.*.pyd")):
        _aiq_extra += ["--add-binary", f"{_pyd}{sep}."]
    # importlib.metadata consumers (akshare/curl_cffi/...) need dist-info;
    # copy ALL of them into the built tree right after PyInstaller finishes.
    _post_copy = True
    _build("aiq", "aiq/cli.py", _aiq_extra, onedir=args.onedir)
    if _post_copy:
        import shutil as _shutil
        _dst_root = DIST / "aiq" / "_internal"
        _n = 0
        for _di in _sp.glob("*.dist-info"):
            _shutil.copytree(_di, _dst_root / _di.name, dirs_exist_ok=True)
            _n += 1
        print(f"[build] copied {_n} dist-info dirs")
    # PRODUCT SELF-CHECK (P 2026-08-26 evening): build artifacts used to ship
    # without import-time data files (jaraco lorem.txt / tzdata / sklearn css /
    # _cffi_backend pyd / akshare calendar.json) -- each crashed exe at startup
    # with a different error. Fail the build instead of the deploy.
    _must = [
        "akshare/file_fold/calendar.json",
        "tzdata/zoneinfo/Asia",
        "setuptools/_vendor/jaraco/text/Lorem ipsum.txt",
        "sklearn/utils/_repr_html/estimator.css",
        "_cffi_backend.cp312-win_amd64.pyd",
        "certifi/cacert.pem",
        "curl_cffi/__init__.py",
    ]
    _missing = [m for m in _must if not (DIST / "aiq" / "_internal" / m).exists()]
    if _missing:
        raise SystemExit("[build] self-check FAILED, missing: " + ", ".join(_missing))
    print("[build] artifact self-check OK")

    if not args.skip_dashboard:
        # aiq-dashboard.exe：入口 launcher.py；app.py + aiq 包以数据文件打入
        # （launcher 运行时把 _MEIPASS 插入 sys.path 解析 `import aiq`）
        sep = ";" if sys.platform.startswith("win") else ":"
        # P(2026-08-26)：streamlit/version.py 经 importlib.metadata 查自身版本，
        # 未收集 dist-info 元数据则启动即崩（125MB 新版面板 15:16 实证），
        # --copy-metadata 显式带上；同链路常见查询包一并兜住。
        _meta = ["--copy-metadata", "streamlit",
                 "--copy-metadata", "pandas",
                 "--copy-metadata", "numpy"]
        _build("aiq-dashboard", "dashboard/launcher.py", [
            "--add-data", f"{ROOT / 'dashboard' / 'app.py'}{sep}dashboard",
            "--add-data", f"{ROOT / 'aiq'}{sep}aiq",
            "--hidden-import", "pymysql",
            *_meta,
        ])

    print(f"[build] 全部完成（{time.time() - t0:.0f}s），产物：")
    for f in sorted(DIST.glob("*.exe")):
        print(f"  {f}  {f.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




