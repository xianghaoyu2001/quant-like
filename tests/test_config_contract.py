"""P1-12 配置契约测试：三份配置（repo / 便携 live / 服务器）不得漂移。

背景（2026-10-25 审查）：账本采纳的 dedup（主板配对 t=+9.38）、
profiles.star.ml.label_industry_neutral=False、industry_selection 配额、
push.weixin_enabled 等**只活在未版本化的便携版 config.yaml**；在源码树或
服务器重训会静默得到旧口径模型且无任何报警。本测试把"漂移"变成红灯。

允许的差异只有两类（机器属性，不是策略口径）：
  paths.data_dir   数据目录
  ml.cv_folds      walk-forward 折数（训练机内存差异）
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
LIVE_CONFIG = Path(os.environ.get(
    "AIQ_LIVE_CONFIG", r"E:\aiq-portable\config\config.yaml"))

# 三份配置（repo / 便携 live / 服务器）允许的差异：均为**机器属性**，非策略口径
ALLOWED = {
    "paths.data_dir",       # 数据目录
    "ml.cv_folds",          # walk-forward 折数（训练机内存差异：本地 4 / 服务器 2）
    "ml.feature_workers",   # 特征并行度（16GB 机器必须串行 0；64 核服务器 16）
}


def _flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{pre}{k}."))
    else:
        out[pre[:-1]] = d
    return out


def _load(p: Path) -> dict:
    return _flat(yaml.safe_load(p.read_text(encoding="utf-8")))


def test_repo_config_loads():
    """repo 配置永远可解析（不依赖部署机）。"""
    f = _load(REPO_CONFIG)
    assert f, "repo config 为空"
    # P1-12 回合的关键键必须在 git 里
    for k in ("ml.drop_features_extra", "ml.lgb_params.cat_smooth",
              "push.weixin_enabled",
              "profiles.star.ml.label_industry_neutral",
              "profiles.star.signals.industry_selection.enabled",
              "profiles.main.signals.industry_selection.enabled"):
        assert k in f, f"关键键 {k} 不在版本化配置里（P1-12 回退）"


@pytest.mark.skipif(not LIVE_CONFIG.exists(),
                    reason="便携版配置不存在（非部署机，跳过漂移检查）")
def test_live_and_repo_config_do_not_drift():
    live, repo = _load(LIVE_CONFIG), _load(REPO_CONFIG)
    diffs = {}
    for k in set(live) | set(repo):
        if k in ALLOWED:
            continue
        if live.get(k) != repo.get(k):
            diffs[k] = (live.get(k), repo.get(k))
    assert not diffs, (
        "便携版与 git 配置漂移（P1-12 复发）——以下键只在一侧存在或取值不同：\n"
        + "\n".join(f"  {k}: LIVE={a!r}  REPO={b!r}"
                    for k, (a, b) in sorted(diffs.items())))


# ---------------------------------------------------------------------------
# P1-12 缺口（2026-10-25 审查）：第三份配置 config_server.yaml 原样未覆盖
# ---------------------------------------------------------------------------
SERVER_CONFIG_CANDIDATES = [
    Path(os.environ.get("AIQ_SERVER_CONFIG", r"E:\aiq-portable\config_server.yaml")),
    REPO_CONFIG.parents[1] / "ops" / "config_server.yaml",   # 版本化副本
]


def _find_server_config() -> Path | None:
    for p in SERVER_CONFIG_CANDIDATES:
        if p.exists():
            return p
    return None


def test_server_config_documented():
    """`ops/config_server.yaml` 必须在版本控制里（否则服务器口径又是一份黑影）。"""
    assert (REPO_CONFIG.parents[1] / "ops" / "config_server.yaml").exists(), (
        "ops/config_server.yaml 缺失——服务器训练口径必须有版本化副本（P1-12）")


@pytest.mark.skipif(_find_server_config() is None, reason="无服务器配置副本")
def test_server_config_does_not_drift():
    """服务器配置与 repo 除机器属性外不得漂移。

    历史上它缺 `ml.drop_features_extra`（dedup 5 列）与 `risk_rules` 三个键，
    而 `scripts/server_train_v2.sh` 正是用它训练 → 服务器重训会静默得到旧口径模型。
    """
    srv = _load(_find_server_config())
    repo = _load(REPO_CONFIG)
    diffs = {}
    for k in set(srv) | set(repo):
        if k in ALLOWED:
            continue
        if srv.get(k) != repo.get(k):
            diffs[k] = (srv.get(k), repo.get(k))
    assert not diffs, (
        "服务器配置与 git 配置漂移（P1-12 复发）：\n"
        + "\n".join(f"  {k}: SERVER={a!r}  REPO={b!r}"
                    for k, (a, b) in sorted(diffs.items())))
