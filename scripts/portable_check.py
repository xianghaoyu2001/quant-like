"""便携版自检脚本（P2-便携专项）：数据完整性 / 新鲜度 / 磁盘 / 模型 age。

运行：python scripts/portable_check.py
输出 JSON 状态（供面板"系统状态"页展示）并打印摘要；
退出码 0=正常，1=有警告，2=有严重问题。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from aiq.common.timezone import now  # noqa: E402
from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.ml import registry  # noqa: E402


def check(cfg: dict, store: SqliteStore) -> dict:
    out: dict = {"ok": True, "warnings": [], "errors": []}

    # 1. DB 完整性
    try:
        r = store.query_one("PRAGMA integrity_check")
        if not r or r.get("integrity_check") != "ok":
            out["ok"] = False
            out["errors"].append(f"数据库完整性检查失败: {r}")
        else:
            out["integrity"] = "ok"
    except Exception as e:  # noqa: BLE001
        out["ok"] = False
        out["errors"].append(f"完整性检查异常: {e}")

    # 2. 数据新鲜度（最近交易日日线）
    try:
        dv = registry.current_data_version()
        r = store.query_one(
            "SELECT MAX(trade_date) AS mx FROM daily_bar WHERE data_version=?", (dv,))
        mx = r["mx"] if r else None
        from aiq.common.calendar import is_trade_date
        today = now().strftime("%Y-%m-%d")
        if mx:
            out["last_bar_date"] = mx
            import pandas as pd
            days = (pd.Timestamp(today) - pd.Timestamp(mx)).days
            if days > 10:
                out["ok"] = False
                out["errors"].append(f"日线停留在 {mx}（{days} 天前），请运行数据更新")
            elif days > 4:
                out["warnings"].append(f"日线 {mx}（{days} 天前），若为节假日属正常")
        else:
            out["ok"] = False
            out["errors"].append("库内无日线数据")
    except Exception as e:  # noqa: BLE001
        out["warnings"].append(f"新鲜度检查异常: {e}")

    # 3. 模型 age
    try:
        m = store.latest_model("lgb")
        if m:
            out["model_version"] = m["model_version"]
            import pandas as pd
            age = (pd.Timestamp(now()) - pd.Timestamp(m["trained_at"])).days
            out["model_age_days"] = int(age)
            if age > 14:
                out["warnings"].append(f"模型 {m['model_version']} 已 {age} 天未重训")
        else:
            out["ok"] = False
            out["errors"].append("无已训练模型")
    except Exception as e:  # noqa: BLE001
        out["warnings"].append(f"模型检查异常: {e}")

    # 4. 磁盘空间（data_dir 所在盘）
    try:
        dd = pathlib.Path(cfg["paths"]["data_dir"])
        free = shutil.disk_usage(dd.anchor if str(dd.anchor) else dd).free
        out["disk_free_gb"] = round(free / 1e9, 1)
        if free < 5e9:
            out["ok"] = False
            out["errors"].append(f"磁盘剩余 {out['disk_free_gb']}GB，低于 5GB 警戒线")
        elif free < 20e9:
            out["warnings"].append(f"磁盘剩余 {out['disk_free_gb']}GB")
    except Exception as e:  # noqa: BLE001
        out["warnings"].append(f"磁盘检查异常: {e}")

    # 5. 网络连通性（数据源）
    try:
        from aiq.data.provider import EmQuoteProvider
        df = EmQuoteProvider().spot_snapshot()
        out["data_source"] = "eastmoney" if df is not None and not df.empty else "unavailable"
        if df is None or df.empty:
            out["warnings"].append("东财数据源不可用（将降级腾讯/新浪）")
    except Exception as e:  # noqa: BLE001
        out["warnings"].append(f"数据源连通性检查失败: {e}")

    out["checked_at"] = now().isoformat()
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()
    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    res = check(cfg, store)
    if args.json:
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
