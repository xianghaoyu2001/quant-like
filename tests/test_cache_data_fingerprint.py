"""P0-2 补充回归锁：特征缓存必须感知**数据内容**变化。

2026-10-25 实测：缓存键只有 `data_version | 源码 mtime`，把指数 000300 复制进 v2
（使 f_rel_ret_5/20/60 得以生成）后缓存不失效 → 训练继续用旧缓存，三个在模特征
永远不出现。修复是在缓存旁边存一份"数据指纹"，不一致就全量重算。
"""

from __future__ import annotations

import pandas as pd

from aiq.features.pipeline import _data_fingerprint, _fp_sidecar


def _bars(n_sym=3, n_rows=10, last="2026-10-23"):
    out = {}
    for i in range(n_sym):
        sym = f"{600000 + i}"
        out[sym] = pd.DataFrame({
            "trade_date": [last] * n_rows,
            "close": [1.0] * n_rows,
        })
    return out


def test_fingerprint_changes_with_symbol_count():
    a = _data_fingerprint(_bars(n_sym=3))
    b = _data_fingerprint(_bars(n_sym=4))
    assert a != b


def test_fingerprint_changes_with_row_count():
    assert _data_fingerprint(_bars(n_rows=10)) != _data_fingerprint(_bars(n_rows=11))


def test_fingerprint_changes_with_last_date():
    assert _data_fingerprint(_bars(last="2026-10-23")) != \
        _data_fingerprint(_bars(last="2026-10-24"))


def test_fingerprint_stable_for_same_data():
    assert _data_fingerprint(_bars()) == _data_fingerprint(_bars())


def test_sidecar_path_is_adjacent(tmp_path):
    p = tmp_path / "features_abc.pkl"
    assert str(_fp_sidecar(p)).endswith("features_abc.pkl.datafp")
