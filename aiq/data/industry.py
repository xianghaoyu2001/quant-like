"""行业分类（申万）：抓取 / 缓存 / 读取。数据源不可用时优雅降级为空映射。

行业特征用于行业内截面中性化（P1-7）：无行业数据时特征管线不生成
f_cs_ind_* 列，模型行为与旧版一致。
"""

from __future__ import annotations

import logging

from aiq.data.sqlite_store import SqliteStore

logger = logging.getLogger(__name__)


def load_industry_map(store: SqliteStore) -> dict[str, str]:
    """返回 {symbol: 行业名}。优先读 instrument.industry；为空时尝试抓取落库。"""
    rows = store.query(
        "SELECT symbol, industry FROM instrument "
        "WHERE industry IS NOT NULL AND industry != ''")
    if rows:
        return {r["symbol"]: r["industry"] for r in rows}
    try:
        return _fetch_and_store(store)
    except Exception as e:  # noqa: BLE001
        logger.warning("行业分类抓取失败（降级为无行业特征）: %s", e)
        return {}


def _fetch_and_store(store: SqliteStore) -> dict[str, str]:
    """从东财直连（push2delay，个人网络实测可达）抓取行业板块成分，落库返回映射。

    原实现走 akshare（17.push2 节点）——该节点在本机被 DNS fake-IP 劫持
    （198.18.x 保留段）导致 ProxyError；push2delay 同 API 直连稳定可用。
    """
    # 2026-10-27 提效（P3）：测试/离线模式直接短路。
    # 背景：本机与 CI 无外网时，每个触发抓取的测试都要等 15s 连接超时
    # （实测全量测试 315s 里约 100s 耗在这）。conftest 会设 AIQ_OFFLINE=1；
    # 生产不设该变量，行为不变。
    import os as _os
    if str(_os.environ.get("AIQ_OFFLINE", "")).strip().lower() in ("1", "true", "yes", "on"):
        raise RuntimeError("AIQ_OFFLINE=1（离线/测试模式，跳过行业网络抓取）")

    import requests

    def _clist(fs: str, pz: int = 200) -> list[dict]:
        rows: list[dict] = []
        pn = 1
        while True:
            r = requests.get(
                "https://push2delay.eastmoney.com/api/qt/clist/get",
                params={"pn": pn, "pz": pz, "po": 1, "np": 1, "fltt": 2,
                        "invt": 2, "fid": "f3", "fs": fs,
                        "fields": "f12,f14"},
                timeout=15)
            data = (r.json().get("data") or {})
            diff = data.get("diff") or []
            rows.extend(diff)
            total = data.get("total", 0)
            if not diff or len(rows) >= total or pn > 20:
                break
            pn += 1
        return rows

    boards = _clist("m:90+t:2+f:!50")
    if not boards:
        raise RuntimeError("行业板块列表为空（东财不可达）")
    out: dict[str, str] = {}
    for b in boards:
        bk, name = str(b.get("f12") or ""), str(b.get("f14") or "")
        if not bk or not name:
            continue
        try:
            cons = _clist(f"b:{bk}", pz=200)
        except Exception as e:  # noqa: BLE001
            logger.warning("行业 %s 成分抓取失败（跳过）: %s", name, e)
            continue
        for c in cons:
            code = str(c.get("f12") or "").zfill(6)
            if code:
                out[code] = name
    if out:
        store.executemany(
            "UPDATE instrument SET industry=? WHERE symbol=?",
            [(ind, sym) for sym, ind in out.items()])
    logger.info("行业映射抓取完成: %d 只 / %d 个板块", len(out), len(boards))
    return out
