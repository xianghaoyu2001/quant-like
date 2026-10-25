"""P1-6 回归锁：注册表的"保留最近 K 代"不变量。

背景（2026-10-25 审查，已复核·证实）：
① 旧退役 SQL 只留 1 代 → 实盘 auto_ensemble_k=3 凑不齐成员 → **静默**退回单模型；
   而当时库里每轨躺着 3 代 active，说明那段退役 SQL 从未真被执行（集成能工作
   纯属侥幸）。
② 反之若只留 1 代而集成要 3 个，会形成"修好退役=弄坏集成"的组合故障。
本测试锁住：register_model(keep_active=K) 后同桶 active 恰为 K 且是最新的 K 个。
"""

from __future__ import annotations


def _reg(store, ver: str, ts: str, profile: str = "star", keep: int = 3):
    store.register_model({
        "model_version": ver, "kind": "lgb", "path": f"art/{ver}.pkl",
        "trained_at": ts, "params_json": "{}", "metrics_json": "{}",
        "train_end_date": ts[:10], "regime": None, "profile": profile,
    }, keep_active=keep)


def _active(store, profile: str = "star") -> list[str]:
    rows = store.query(
        "SELECT model_version FROM model_registry WHERE kind='lgb' "
        "AND profile=? AND (status IS NULL OR status!='retired') "
        "ORDER BY trained_at DESC", (profile,))
    return [r["model_version"] for r in rows]


def test_register_keeps_k_active(store):
    for i in range(5):
        _reg(store, f"m{i}", f"2026-01-0{i + 1}T00:00:00", keep=3)
    assert _active(store) == ["m4", "m3", "m2"], "应保留最新 3 代"


def test_register_keep_one(store):
    """keep_active=1 时行为与旧实现一致（向后兼容）。"""
    for i in range(3):
        _reg(store, f"n{i}", f"2026-02-0{i + 1}T00:00:00", keep=1)
    assert _active(store) == ["n2"]


def test_register_buckets_isolated(store):
    """不同 profile 的桶互不影响。"""
    _reg(store, "s0", "2026-03-01T00:00:00", profile="star", keep=2)
    _reg(store, "m0", "2026-03-01T00:00:00", profile="main", keep=2)
    _reg(store, "s1", "2026-03-02T00:00:00", profile="star", keep=2)
    assert _active(store, "star") == ["s1", "s0"]
    assert _active(store, "main") == ["m0"]
