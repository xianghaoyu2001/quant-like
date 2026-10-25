# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_dynamic_libs
from PyInstaller.utils.hooks import copy_metadata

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
    hiddenimports=['pymysql', 'pyarrow', 'requests', 'yaml', 'psutil', 'lightgbm'],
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
