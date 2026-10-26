# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_dynamic_libs
from PyInstaller.utils.hooks import collect_submodules
from PyInstaller.utils.hooks import copy_metadata

# 2026-10-26 实测 BUG：面板报 `No module named
# 'streamlit.runtime.scriptrunner.magic_funcs'`。
# 原因：streamlit 在**运行时动态导入** magic_funcs（以及其它 scriptrunner 子模块），
# PyInstaller 的静态分析看不见 → 打包漏掉 → app.py 一执行就 ImportError。
# 修法：用 collect_submodules('streamlit') 把所有子模块收进来（体积略增，可靠性优先）。
_streamlit_submodules = collect_submodules('streamlit')

# P1-1：lightgbm 的 lib_lightgbm.dll 不会因 hiddenimports 自动收进来，
# 必须显式 collect_dynamic_libs，否则面板里任何模型推理都 ImportError。
_binaries = collect_dynamic_libs("lightgbm")

datas = [('E:\\ai-quant\\dashboard\\app.py', 'dashboard'), ('E:\\ai-quant\\aiq', 'aiq')]
datas += collect_data_files('streamlit')
datas += copy_metadata('streamlit')
datas += copy_metadata('pandas')
datas += copy_metadata('numpy')


a = Analysis(
    ['dashboard\\launcher.py'],
    pathex=[],
    binaries=_binaries,
    datas=datas,
    # 2026-10-26 实测 BUG：面板运行时报 `No module named 'pydantic'`（"schema 默认
    # 定义失败，回退 yaml 校验"）。根因：spec 里 `aiq` 是作为 **数据目录** 打包的
    # （datas=[('.../aiq','aiq')]），PyInstaller **从不分析 aiq/*.py 的 import**，
    # 因此 aiq 的第三方依赖全都没被收集。
    # 用 AST 扫描 dashboard/app.py 的依赖树（21 个 aiq 模块）得到的真实需求：
    #   pydantic(配置校验) / akshare, baostock(数据抓取) / qrcode(微信登录)
    # 不涉及 RL 重依赖（torch/ray/optuna/xgboost/stable_baselines3/gymnasium 均未触及）。
    hiddenimports=(['pymysql', 'pyarrow', 'requests', 'yaml', 'psutil', 'lightgbm',
                    'pydantic', 'pydantic_core', 'akshare', 'baostock', 'qrcode']
                   + _streamlit_submodules),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'matplotlib', 'IPython', 'pytest', 'PyQt5', 'torch', 'tensorflow', 'jupyter', 'notebook', 'sphinx', 'catboost', 'ray', 'xgboost', 'plotly', 'pydeck', 'sympy'],          # P1-1（2026-10-25 审查，已复核·证实）：不能排除 pyarrow ——
                    # streamlit 1.60 的 st.dataframe/st.line_chart 的 arrow 序列化
                    # 是裸 import，无回退；实测打包版 _internal 无 pyarrow 目录，
                    # 面板所有表格会在运行时抛错（源码模式有 pyarrow 所以看不出来）。
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

# 2026-10-25：**onefile -> onedir**。onefile 模式下 streamlit 1.60 的静态资源
# 在每次启动解压的临时目录里解析不稳（历史现象：health 端点 200 但根路径 404
# = "假健康"）。onedir 与 aiq.spec 保持一致，静态文件直接就在 _internal 下，
# _MEIPASS 指向该目录，路径解析稳定。
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='aiq-dashboard',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='aiq-dashboard',
)
