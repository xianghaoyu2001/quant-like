"""Streamlit 面板启动器（供 PyInstaller 便携打包）。

运行：python dashboard/launcher.py  或  打包后的 aiq-dashboard.exe
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    from streamlit.web import cli as stcli
    if getattr(sys, "frozen", False):
        meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        # 关键：_MEIPASS 加入 sys.path，否则 app.py（--add-data 数据文件）里的
        # `import aiq` 找不到包（PyInstaller 不分析 app.py 的导入，aiq 以数据文件
        # 形式打包在 _MEIPASS/aiq/，必须让解释器能从 _MEIPASS 根解析）
        if str(meipass) not in sys.path:
            sys.path.insert(0, str(meipass))
        app = meipass / "dashboard" / "app.py"
    else:
        app = Path(__file__).resolve().parent / "app.py"
    # 显式关闭 developmentMode（打包版默认开启且缺少开发静态资源，导致根路径 404）
    # P0（2026-10-25 审查 P0-5，已复核·证实）：**必须绑 127.0.0.1**。
    # 旧实现没写 --server.address → streamlit 默认监听所有网卡，打包版实测
    # `Uvicorn server started on :::8501` 且日志直接打印 External URL；而面板上
    # 有"重置账本/停调度器/改写生产 config"按钮且**无任何鉴权** → 内网/外网
    # 任意主机可写生产库。源码模式（start_panel.ps1）本来就带 127.0.0.1，
    # 打包版漏了——两种启动方式必须一致。
    sys.argv = ["streamlit", "run", str(app), "--server.headless", "true",
                "--global.developmentMode", "false",
                "--server.address", "127.0.0.1", "--server.port", "8501"]
    return stcli.main()


if __name__ == "__main__":
    raise SystemExit(main())
