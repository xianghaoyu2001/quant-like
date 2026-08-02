"""系统自检（可移植版）：完整性 / 新鲜度 / 磁盘 / 模型 age / 数据源。

逻辑放在 aiq 包内（面板 exe 打包后也能导入）；scripts/portable_check.py
为 CLI 薄包装。面板"成本与状态"页的"运行自检"按钮调用本模块。
"""

from __future__ import annotations

import json
import pathlib
import shutil

import pandas as pd

from aiq.common.timezone import now
from aiq.ml import registry


def check(cfg: dict, store) -> dict:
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
        today = now().strftime("%Y-%m-%d")
        if mx:
            out["last_bar_date"] = mx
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

    # 6. 情绪数据覆盖（P1-10）
    try:
        for t in ("fund_flow_daily", "limit_up_pool", "lhb_record"):
            r = store.query_one(f"SELECT COUNT(DISTINCT trade_date) AS d FROM {t}")
            out[f"{t}_days"] = int(r["d"]) if r else 0
        if int(out.get("fund_flow_daily_days", 0)) < 5:
            out["warnings"].append(
                f"情绪数据仅 {out.get('fund_flow_daily_days', 0)} 天（资金流历史接口受限，"
                "每日 15:30 自动累计；涨停/龙虎榜可 scripts/backfill_sentiment.py 回填）")
    except Exception as e:  # noqa: BLE001
        out["warnings"].append(f"情绪数据检查异常: {e}")

    out["checked_at"] = now().isoformat()
    return out


def check_json(cfg: dict, store) -> str:
    return json.dumps(check(cfg, store), ensure_ascii=False, indent=2)
