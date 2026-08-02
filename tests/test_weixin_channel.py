"""微信推送可靠性测试（P2-4）：重试、errcode 处理、context 原子写。"""

from __future__ import annotations

from types import SimpleNamespace

from aiq.notify.weixin_channel import WeixinChannel


def _channel(tmp_path) -> WeixinChannel:
    return WeixinChannel(base_url="https://test.example.com", token="t",
                         chat_id="c", context_file=tmp_path / "ctx.json")


def _resp(status: int, payload: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(status_code=status,
                           text="", json=lambda: payload or {})


def _seed_context(ch: WeixinChannel) -> None:
    ch.save_context("ctx-token", "c")


def test_send_retries_on_5xx(monkeypatch, tmp_path):
    """首次 500 后重试成功（指数退避，调用 2 次）。"""
    ch = _channel(tmp_path)
    _seed_context(ch)
    calls = []

    def _post(url, headers, json, timeout):
        calls.append(json)
        return _resp(500) if len(calls) == 1 else _resp(200)

    monkeypatch.setattr("aiq.notify.weixin_channel.requests.post", _post)
    monkeypatch.setattr("aiq.notify.weixin_channel.time.sleep", lambda s: None)
    res = ch.send_message("hi")
    assert res.ok is True
    assert len(calls) == 2


def test_send_clears_context_on_errcode_minus14(monkeypatch, tmp_path):
    """context_token 失效（-14）→ 清缓存并返回失败提示。"""
    ch = _channel(tmp_path)
    _seed_context(ch)

    def _post(url, headers, json, timeout):
        return _resp(200, {"errcode": -14, "errmsg": "token invalid"})

    monkeypatch.setattr("aiq.notify.weixin_channel.requests.post", _post)
    res = ch.send_message("hi")
    assert res.ok is False
    assert "context_token" in res.detail
    assert ch.load_context() is None          # 缓存已清除


def test_save_context_atomic_write(tmp_path):
    """context 文件经 tmp+replace 原子写，内容完整可读。"""
    ch = _channel(tmp_path)
    _seed_context(ch)
    ctx = ch.load_context()
    assert ctx["context_token"] == "ctx-token"
    assert ctx["chat_id"] == "c"
    # 无残留 tmp 文件
    assert not (tmp_path / "ctx.json.tmp").exists()
