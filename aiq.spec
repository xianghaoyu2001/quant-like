# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

datas = [('D:\\ai-quant-data\\venv\\Lib\\site-packages\\akshare\\file_fold', 'akshare/file_fold'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\akshare\\data', 'akshare/data'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\setuptools\\_vendor\\jaraco\\text', 'setuptools/_vendor/jaraco/text'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\tzdata', 'tzdata'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\sklearn\\utils\\_repr_html', 'sklearn/utils/_repr_html'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\certifi', 'certifi'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\curl_cffi', 'curl_cffi'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\cffi', 'cffi'), ('D:\\ai-quant-data\\venv\\Lib\\site-packages\\py_mini_racer', 'py_mini_racer')]
binaries = [('D:\\ai-quant-data\\venv\\Lib\\site-packages\\_cffi_backend.cp312-win_amd64.pyd', '.')]
hiddenimports = ['akshare.data']
tmp_ret = collect_all('pyarrow')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['aiq\\cli.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'matplotlib', 'IPython', 'pytest', 'PyQt5', 'torch', 'tensorflow', 'jupyter', 'notebook', 'sphinx', 'catboost', 'ray', 'xgboost', 'plotly', 'pydeck', 'sympy'],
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
