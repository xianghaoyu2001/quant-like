"""配置加载：.env（密钥）+ config.yaml（参数）。

全项目密钥只经此模块读取，禁止在业务代码里直接读 os.environ。
便携版（PyInstaller 冻结）从 exe 同目录读取 config/.env。
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML 加载器：重复键直接报错（SafeLoader 默认静默取后者）。"""

    def construct_mapping(self, node, deep=False):
        seen: set = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise ValueError(
                    f"config.yaml 重复键: {key}（yaml 同键静默覆盖——请合并两段）")
            seen.add(key)
        return super().construct_mapping(node, deep)

logger = logging.getLogger(__name__)

if getattr(sys, "frozen", False):
    PROJECT_ROOT = Path(sys.executable).resolve().parent   # 便携版：exe 所在目录
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.environ.get("AIQ_CONFIG", PROJECT_ROOT / "config" / "config.yaml"))
ENV_PATH = Path(os.environ.get("AIQ_ENV", PROJECT_ROOT / ".env"))

_config_cache: dict | None = None
_config_mtime: tuple[float, float] | None = None

def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_env(path: Path = ENV_PATH) -> None:
    """把 .env 读入 os.environ（不覆盖已存在的环境变量）。"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _paths_mtime() -> tuple[float, float]:
    """config.yaml 与 .env 的 mtime（用于缓存失效判断，P3-3）。"""
    def _m(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0
    return _m(CONFIG_PATH), _m(ENV_PATH)


def load_config() -> dict[str, Any]:
    """加载 config.yaml 并与默认值合并。相对 data_dir 解析到项目根（便携版=exe 目录）。

    带 mtime 缓存（P3-3）：文件未变化时复用上次结果；修改 config.yaml 或 .env
    （如微信登录写回）后自动失效。返回副本，调用方可安全修改。
    """
    import copy
    load_env()
    mtime = _paths_mtime()
    global _config_cache, _config_mtime
    if _config_cache is not None and mtime == _config_mtime:
        return copy.deepcopy(_config_cache)
    # P（2026-08-16 收敛）：默认值**单一来源 = pydantic schema**（原 _DEFAULTS
    # 字典层已删除——三层默认互相打架，死键靠它借尸还魂）。合并顺序：
    # schema 默认 → yaml 显式值。
    cfg: dict = {}
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open(encoding="utf-8") as f:
            # P（2026-08-12 重写）：重复键检测——yaml 同键静默覆盖曾两次
            # 造成配置段丢失（ml 段、llm/rl/signals 段）——现在直接报错
            user_cfg = yaml.load(f, Loader=_UniqueKeyLoader) or {}
            cfg = dict(user_cfg)
    try:
        from aiq.config_schema import AppConfig
        schema_defaults = AppConfig().model_dump()
        cfg = _deep_merge(schema_defaults, cfg)
    except Exception as _e:  # noqa: BLE001
        logger.warning("schema 默认兜底失败（仅用 yaml 值）: %s", _e)
    # P0-5：pydantic schema 校验（未知 key 警告、类型/值错误启动即报错）
    try:
        from aiq.config_schema import validate_config
        cfg, warns = validate_config(cfg)
        for w in warns:
            logger.warning("配置：%s", w)
    except ImportError:  # 校验模块不可用时降级（不应发生）
        pass
    data_dir = cfg["paths"].get("data_dir", "")
    if data_dir and not Path(data_dir).is_absolute():
        cfg["paths"]["data_dir"] = str((PROJECT_ROOT / data_dir).resolve())
    _config_cache = cfg
    _config_mtime = mtime
    return copy.deepcopy(cfg)


def load_app_config():
    """类型化配置（pydantic AppConfig），新代码优先使用。

    与 load_config 共享 mtime 缓存；返回值每次为独立副本。
    """
    from aiq.config_schema import AppConfig
    raw = load_config()
    return AppConfig(**raw)


def get_secret(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name, default)
