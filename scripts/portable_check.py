"""便携版自检 CLI（薄包装；逻辑在 aiq.common.selfcheck）。

运行：python scripts/portable_check.py [--json]
退出码：0=正常，1=有警告，2=有严重问题。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from aiq.common.selfcheck import check  # noqa: E402
from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()
    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    res = check(cfg, store)
    if args.json:
        import json
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        for w in res["warnings"]:
            print(f"[警告] {w}")
        for e in res["errors"]:
            print(f"[严重] {e}")
        if not res["warnings"] and not res["errors"]:
            print("自检通过")
        else:
            print(f"自检完成：{len(res['errors'])} 严重 / {len(res['warnings'])} 警告")
    return 0 if res["ok"] else (2 if res["errors"] else 1)


if __name__ == "__main__":
    raise SystemExit(main())
