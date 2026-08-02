"""模型/数据/特征版本管理。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from aiq.common.timezone import now

DATA_VERSION = "v1"  # 历史数据修正时 bump


def gen_version(prefix: str) -> str:
    return f"{prefix}_{now().strftime('%Y%m%d_%H%M%S')}"


def gen_model_version() -> str:
    return gen_version("lgb")


def gen_run_id() -> str:
    return gen_version("bt")


def gen_cycle_id() -> str:
    # 时间戳 + uuid 后缀，避免同刻多次触发（手动连跑/misfire）撞 cycle_log UNIQUE 约束
    import uuid
    return f"cyc_{now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def gen_feature_version() -> str:
    return gen_version("feat")


def current_data_version() -> str:
    return DATA_VERSION


def resolve_model_path(stored_path: str | None, data_dir: str | None = None) -> str | None:
    """模型路径兜底：注册表存的是绝对路径，换机器/便携包后可能不存在。
    按 ①原路径 ②data_dir/models/同名 ③data_dir 相对解析 依次尝试。"""
    if not stored_path:
        return None
    p = Path(stored_path)
    if p.exists():
        return str(p)
    if data_dir:
        for cand in (Path(data_dir) / "models" / p.name,
                     Path(data_dir) / p.name,
                     (Path(data_dir) / p).resolve()):
            if cand.exists():
                return str(cand)
    return stored_path
