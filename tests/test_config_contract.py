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

ALLOWED = {"paths.data_dir", "ml.cv_folds"}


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
