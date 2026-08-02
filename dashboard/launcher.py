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
    sys.argv = ["streamlit", "run", str(app), "--server.headless", "true",
                "--global.developmentMode", "false", "--server.port", "8501"]
    return stcli.main()


if __name__ == "__main__":
    raise SystemExit(main())
