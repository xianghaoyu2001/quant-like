"""2026-10-29（t4 C3）：面板缓存键必须包含特征缓存身份，且缺键时不得静默回退旧缓存。"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest


def _load_eval_ab():
    p = Path(__file__).resolve().parent.parent / "scripts" / "eval_ab.py"
    spec = importlib.util.spec_from_file_location("eval_ab_cache_test", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_ab_cache_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_feature_cache_identity_tracks_mtime(tmp_path):
    mod = _load_eval_ab()
    from aiq.features.pipeline import feature_cache_path
    p = Path(feature_cache_path(str(tmp_path), "v1"))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    Path(str(p) + ".datafp").write_text("abcdef1234567890", encoding="utf-8")
    name, mtime, datafp, short = mod._feature_cache_identity(tmp_path, "v1")
    assert name == p.name
    assert mtime != "missing"
    assert datafp == "abcdef1234567890"
    assert len(short) == 10
    # 改 mtime → 身份必须变（缓存重建后旧面板必须失配）
    os.utime(p, ns=(p.stat().st_atime_ns, p.stat().st_mtime_ns + 10**9))
    _, _, _, short2 = mod._feature_cache_identity(tmp_path, "v1")
    assert short2 != short


def test_eval_ab_panel_key_and_no_silent_fallback():
    p = Path(__file__).resolve().parent.parent / "scripts" / "eval_ab.py"
    txt = p.read_text(encoding="utf-8")
    assert "_fc_id" in txt, "面板缓存键必须包含特征缓存身份"
    assert '"feature_cache": _fc_name' in txt, "面板指纹必须含特征缓存名"
    assert "AIQ_EVAL_ALLOW_STALE_FEATURE_CACHE" in txt
    assert "特征缓存未跟上当前代码" in txt, "缺键必须显式报错，不得静默复用旧缓存"
