"""load_config 缓存测试（P3-3）。"""

from __future__ import annotations

import time

import aiq.config as c


def test_load_config_cached_and_invalidated(tmp_path, monkeypatch):
    """文件未变时复用缓存；修改 config.yaml 后自动重载。"""
    yaml_path = tmp_path / "config.yaml"
    env_path = tmp_path / ".env"
    yaml_path.write_text("universe:\n  min_price: 1.0\n", encoding="utf-8")
    env_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(c, "CONFIG_PATH", yaml_path)
    monkeypatch.setattr(c, "ENV_PATH", env_path)
    monkeypatch.setattr(c, "_config_cache", None)
    monkeypatch.setattr(c, "_config_mtime", None)
    cfg1 = c.load_config()
    assert cfg1["universe"]["min_price"] == 1.0
    # 返回副本：调用方修改不污染缓存
    cfg1["universe"]["min_price"] = 999.0
    assert c.load_config()["universe"]["min_price"] == 1.0
    # 修改文件 → mtime 变化 → 重新加载
    time.sleep(0.02)
    yaml_path.write_text("universe:\n  min_price: 2.0\n", encoding="utf-8")
    assert c.load_config()["universe"]["min_price"] == 2.0


def test_signals_config_defaults():
    """signals 配置段默认值（P3-2 魔法数字配置化）。

    P（2026-08-16）：buy_threshold/sell_threshold 等死键随 _DEFAULTS 层删除
    （否决制重构后决策链不读——只断言活键）。"""
    from aiq.config import load_config
    cfg = load_config()
    sig = cfg["signals"]
    # 2026-10-27 审计 C2/C9（K=5 是集中度最差角落 + 资金利用率 21%）：仓位口径
    # 改为 K=10 × 5% ≈ 50% 名义敞口，单只上限随之下调。断言跟随配置口径。
    assert sig["position_frac"] == 0.05
    assert sig["max_frac"] == 0.08
    assert sig["top_k_recommend"] == 10
