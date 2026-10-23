

def test_rate_guard_blocks_after_max_logins(monkeypatch):
    """护栏：超过登录上限后不再登录（防"每实体 login"的设计缺陷）。"""
    import aiq.data.rate_guard as rg

    calls = {"n": 0}

    class _BS:
        @staticmethod
        def login():
            calls["n"] += 1

            class _L:
                error_code = "0"
                error_msg = "success"
            return _L()

        @staticmethod
        def logout():
            return None

    monkeypatch.setitem(__import__("sys").modules, "baostock", _BS)
    rg.reset_guard()
    assert rg.guarded_login(min_interval_s=0, max_logins=2) is True
    assert rg.guarded_login(min_interval_s=0, max_logins=2) is True
    assert rg.guarded_login(min_interval_s=0, max_logins=2) is False   # 第3次被拒
    assert calls["n"] == 2, "超过上限后不得再调用真实 login"


def test_rate_guard_raises_on_blacklist(monkeypatch):
    """被拉黑必须抛 DataProviderBanned（而不是返回 False 让调用方继续重试）。"""
    import pytest

    import aiq.data.rate_guard as rg

    class _BS:
        @staticmethod
        def login():
            class _L:
                error_code = "10001011"
                error_msg = "黑名单用户，请与管理员联系"
            return _L()

        @staticmethod
        def logout():
            return None

    monkeypatch.setitem(__import__("sys").modules, "baostock", _BS)
    rg.reset_guard()
    with pytest.raises(rg.DataProviderBanned):
        rg.guarded_login(min_interval_s=0, max_logins=2)
    # 后续调用直接抛，不再打服务端
    with pytest.raises(rg.DataProviderBanned):
        rg.guarded_login(min_interval_s=0, max_logins=2)
    rg.reset_guard()
