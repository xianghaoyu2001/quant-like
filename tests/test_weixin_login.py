"""微信登录死锁修复测试（P2-5）：无 token 时可尝试获取二维码。"""

from __future__ import annotations

from aiq.notify import weixin_login


def test_headers_without_token(monkeypatch):
    """无 token 时请求头不含 Authorization（不再强制要求旧 token）。"""
    monkeypatch.setattr(weixin_login, "get_secret", lambda name, default=None: None)
    h = weixin_login._headers(token=None)
    assert "Authorization" not in h
    assert "Content-Type" in h


def test_headers_with_token():
    h = weixin_login._headers(token="tk")
    assert h["Authorization"] == "Bearer tk"
    assert h["AuthorizationType"] == "ilink_bot_token"


def test_get_qrcode_without_token(monkeypatch):
    """无 token 获取二维码：请求不带 Authorization，返回 qrcode。"""
    monkeypatch.setattr(weixin_login, "get_secret", lambda name, default=None: None)
    captured = {}

    class _Resp:
        def json(self):
            return {"ret": 0, "qrcode": "q1", "qrcode_img_content": "img"}

    def _get(url, headers, timeout):
        captured["headers"] = headers
        return _Resp()

    monkeypatch.setattr(weixin_login.requests, "get", _get)
    qrcode, img, base = weixin_login.get_qrcode("https://x.example", token=None)
    assert qrcode == "q1"
    assert img == "img"
    assert "Authorization" not in captured["headers"]


def test_login_without_token_guides_user(monkeypatch, capsys):
    """无 token 且接口失败时给出"先发消息激活"引导，而非简单报缺 token。"""
    monkeypatch.setattr(weixin_login, "get_secret", lambda name, default=None: None)
    monkeypatch.setattr(weixin_login.requests, "get",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("401")))
    import pytest
    with pytest.raises(RuntimeError) as ei:
        weixin_login.login("https://x.example")
    assert "激活会话" in str(ei.value)
