# -*- mode: python ; coding: utf-8 -*-

# 2026-10-28 事故修复：apscheduler/__init__.py 用
# importlib.metadata.version("APScheduler").split("-")[0] 取版本；PyInstaller
# 未打包 dist-info 时该调用返回 None（不是抛 PackageNotFoundError）→
# 'NoneType' object has no attribute 'split'，调度器起不来（生产 01:41 实测）。
# 修复：把 apscheduler 的 dist-info 元数据打进包；apScheduler 版本号仍需与
# venv 一致（copy_metadata 从当前环境读取）。
from PyInstaller.utils.hooks import copy_metadata

_METADATA_DATAS = copy_metadata('APScheduler')

a = Analysis(
    ['aiq\\cli.py'],
    pathex=[],
    binaries=[('D:\\ai-quant-data\\venv\\Lib\\site-packages\\_cffi_backend.cp312-win_amd64.pyd', '.')],
    datas=[('D:\\ai-quant-data\\venv\\Lib\\site-packages\\akshare\\file_fold', 'akshare/file_fold'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\akshare\\data', 'akshare/data'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\setuptools\\_vendor\\jaraco\\text', 'setuptools/_vendor/jaraco/text'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\tzdata', 'tzdata'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\sklearn\\utils\\_repr_html', 'sklearn/utils/_repr_html'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\certifi', 'certifi'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\curl_cffi', 'curl_cffi'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\cffi', 'cffi'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\py_mini_racer', 'py_mini_racer')] + _METADATA_DATAS,
    hiddenimports=['akshare.data'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'matplotlib', 'IPython', 'pytest', 'PyQt5', 'torch', 'tensorflow', 'jupyter', 'notebook', 'sphinx', 'catboost', 'ray', 'xgboost', 'plotly', 'pydeck', 'sympy', 'pyarrow'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='aiq',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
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
    name='aiq',
)
