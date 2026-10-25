"""拉取策略回归锁（docs/FETCH_POLICY.md）。

教训来源（都是本项目真实事故）：
  · 2026-10-24 本地：baostock 按股票逐个 login → IP 被拉黑，约 24 小时不可用
  · 2026-10-25 13:58 服务器：8 个 worker 并发 → 2 分钟内 Broken pipe/10002007，
    随后 10001011 封禁
  · 2026-10-25 14:10 本地：3 并发跑了约 25 分钟后，登录开始无响应（连带被封）
本文件把这些默认值锁住，防止有人"顺手调快"再踩一次。
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _src(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_rebuild_defaults_are_conservative():
    s = _src("scripts/rebuild_bars_v2.py")
    m = re.search(r'"--workers",\s*type=int,\s*default=(\d+)', s)
    assert m, "未找到 --workers 默认值声明"
    assert int(m.group(1)) == 1, (
        f"--workers 默认值必须为 1（FETCH_POLICY），现在是 {m.group(1)}")
    m2 = re.search(r'"--delay-s",\s*type=float,\s*default=([\d.]+)', s)
    assert m2, "未找到 --delay-s 默认值声明"
    assert float(m2.group(1)) >= 1.5, (
        f"--delay-s 默认值必须 ≥1.5 秒，现在是 {m2.group(1)}")


def test_worker_chunk_sleeps_between_symbols():
    s = _src("scripts/rebuild_bars_v2.py")
    assert "delay_s" in s, "worker 未接入 delay_s"
    assert "_time.sleep(delay_s)" in s, "worker 未在标的之间 sleep"


def test_rate_guard_default_allows_reconnect_but_not_loop():
    s = _src("aiq/data/rate_guard.py")
    m = re.search(r"def guarded_login\([^)]*max_logins:\s*int\s*=\s*(\d+)", s)
    assert m, "未找到 max_logins 默认值"
    v = int(m.group(1))
    # 太小 → 会话断连后无法重连（10-25 服务器整批失败就是这个）
    # 太大 → 真"按实体循环登录"的 bug 拦不住
    assert 3 <= v <= 50, f"max_logins 默认值 {v} 不在合理区间 [3, 50]"


def test_baostock_login_is_guarded_and_resettable():
    s = _src("aiq/data/baostock_client.py")
    assert "guarded_login(" in s, "_ensure_login 未走护栏"
    assert "def reset_login(" in s, "缺 reset_login（断连后无法重连）"
    assert "DataProviderBanned" in s, "未处理封禁码异常"


def test_fetch_policy_doc_exists():
    doc = ROOT / "docs" / "FETCH_POLICY.md"
    assert doc.exists(), "docs/FETCH_POLICY.md 丢失（拉取纪律必须留档）"
    t = doc.read_text(encoding="utf-8")
    for kw in ("1.5", "10001011", "workers", "封禁"):
        assert kw in t, f"FETCH_POLICY.md 缺少关键内容: {kw}"

def test_fetch_valuation_defaults_to_single_connection():
    """fetch_valuation 也走 baostock，必须遵守"不能并发连接"。

    2026-10-25 发现它对 baostock 用了 ThreadPoolExecutor 且默认 3 并发 ——
    属于潜伏违规（当天 8 并发已被实测封禁 2 分钟）。
    """
    s = _src("scripts/fetch_valuation.py")
    m = re.search(r'"--workers",\s*type=int,\s*default=(\d+)', s)
    assert m, "fetch_valuation 未找到 --workers 默认值"
    assert int(m.group(1)) == 1, (
        f"fetch_valuation --workers 默认值必须为 1（禁并发），现在是 {m.group(1)}")


def test_no_script_defaults_to_multiple_baostock_workers():
    """任何调用 baostock 的脚本都不得把默认并发设成 >1。"""
    bad = []
    for f in (ROOT / "scripts").glob("*.py"):
        t = f.read_text(encoding="utf-8", errors="ignore")
        if "baostock" not in t:
            continue
        for m in re.finditer(r'"--workers",\s*type=int,\s*default=(\d+)', t):
            if int(m.group(1)) > 1:
                bad.append(f"{f.name}: workers={m.group(1)}")
    assert not bad, "以下脚本默认并发了 baostock（违反禁并发规则）：" + "; ".join(bad)
