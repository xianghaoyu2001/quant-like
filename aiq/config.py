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

_DEFAULTS: dict[str, Any] = {
    "paths": {"data_dir": "./data", "db_file": "aiq.db"},
    "universe": {"boards": ["688", "689", "300", "301", "600", "601", "603", "605",
                            "000", "001", "002", "003"],
                 "include_main_board": False, "exclude_st": True,
                 "min_market_cap": 20e8, "min_price": 5.0, "max_price": 500.0,
                 "top_n_candidates": 20},
    "ml": {"label_h": 5, "label_threshold": 0.03, "train_years": 5, "retrain_weekly": True,
           "use_ranker": True, "ic_retrain_threshold": 0.02, "min_bars": 100,
           "lgb_params": {"n_estimators": 1000, "learning_rate": 0.05, "num_leaves": 31,
                          "min_child_samples": 20, "feature_fraction": 0.8,
                          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l1": 0.1,
                          "lambda_l2": 0.1, "early_stopping_rounds": 100, "seed": 42}},
    "llm": {"enabled": True, "base_url": "https://api.deepseek.com", "model": "deepseek-v4-flash",
            "thinking_mode": True, "timeout_s": 60, "max_retries": 3, "json_mode": True,
            "tokens_per_cjk_char": 0.6, "analysis_top_n": 20, "analyze_holdings": True,
            "deep_dive_top_n": 5},
    "rl": {"enabled": True, "train_window_years": 2, "max_weight": 0.3,
           "lambda_drawdown": 1.0, "lambda_turnover": 0.3,
           "fee_rate": 0.0013, "adjust_threshold": 0.05, "seed": 42},
    "signals": {"w_ml": 0.45, "w_news": 0.30, "w_agent": 0.25,
                "buy_threshold": 0.65, "sell_threshold": 0.35,
                "sell_ml_threshold": 0.25, "position_frac": 0.05, "max_frac": 0.15},
    "backtest": {"initial_capital": 1000000.0, "commission_rate": 0.00025, "min_commission": 5.0,
                 "stamp_tax_rate": 0.0005, "transfer_fee_rate": 0.00001, "slippage": 0.001,
                 "fill_on": "next_open", "benchmark": "000688"},
    "paper": {"initial_capital": 1000000.0, "account_name": "模拟盘"},
    "push": {"mode": "only_on_signal", "close_summary_time": "15:05", "max_daily_pushes": 5,
             "min_new_signals_to_push": 1, "include_reasons": True},
    "schedule": {"timezone": "Asia/Shanghai", "intraday_interval_minutes": 30,
                 "intraday_times": [],
                 "daily_update": "15:30", "retrain_check": "sun 20:00"},
    "logging": {"level": "INFO", "file": "logs/aiq.log"},
}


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
    cfg: dict = _deep_merge(_DEFAULTS, {})  # deep copy defaults
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open(encoding="utf-8") as f:
            # P（2026-08-12 重写）：重复键检测——yaml 同键静默覆盖曾两次
            # 造成配置段丢失（ml 段、llm/rl/signals 段）——现在直接报错
            user_cfg = yaml.load(f, Loader=_UniqueKeyLoader) or {}
        cfg = _deep_merge(cfg, user_cfg)
    # P（2026-08-04 审计 Deploy）：schema 默认兜底在 yaml 之上——旧实现 _DEFAULTS
    # 的过时值（rl.lambda_turnover=0.3 vs schema 0.05、backtest.benchmark=000688
    # 撞码个股 vs schema 000300）在 yaml 缺键时压过 schema 默认。合并顺序改为
    # _DEFAULTS → yaml → schema 默认（yaml 显式值仍优先）。
    try:
        from aiq.config_schema import AppConfig
        schema_defaults = AppConfig().model_dump()
        cfg = _deep_merge(schema_defaults, cfg)
    except Exception as _e:  # noqa: BLE001
        logger.warning("schema 默认兜底失败（用旧合并）: %s", _e)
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
