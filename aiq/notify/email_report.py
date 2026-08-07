"""邮件报告：持仓 HTML 表格（汇总 + 明细）。

P（2026-08-06）：微信 iLink 会话寿命约 3.5h 且无续期——邮件成为主/兜底
推送通道。build_holdings_html 供巡检告警邮件与收盘简报复用（与面板/微信
同口径：动态止盈线（不低于成本）+ 成本止损线）。
"""

from __future__ import annotations

import html as _h
from datetime import date, datetime

from aiq.data.provider import TencentProvider


def build_holdings_html(store, *, title: str | None = None) -> str:
    """持仓 HTML 表格（组合汇总 + 逐只明细）。"""
    rows = store.query(
        "SELECT p.symbol, p.qty, p.avg_cost, p.peak_price, p.buy_date "
        "FROM paper_position p WHERE p.qty>0 ORDER BY p.symbol")
    if not rows:
        return "<p>暂无持仓</p>"
    names = {}
    try:
        names = {r["symbol"]: r["name"] for r in store.query(
            "SELECT symbol, name FROM instrument")}
    except Exception:  # noqa: BLE001
        pass
    cash = 0.0
    try:
        acct = store.query_one("SELECT cash FROM paper_account WHERE id=1")
        cash = float(acct["cash"]) if acct else 0.0
    except Exception:  # noqa: BLE001
        pass
    syms = [str(r["symbol"]).zfill(6) for r in rows]
    px_map: dict[str, float] = {}
    try:
        spot = TencentProvider().spot(syms)
        px_map = {str(r["symbol"]): float(r["price"]) for r in spot.itertuples()}
    except Exception:  # noqa: BLE001
        pass
    mv = 0.0
    trs = []
    today = date.today()
    for r in rows:
        sym = str(r["symbol"]).zfill(6)
        qty = int(r["qty"])
        cost = float(r["avg_cost"])
        peak = float(r["peak_price"] or cost)
        px = px_map.get(sym) or float(r.get("last_price") or cost)
        mv += qty * px
        pnl = (px / cost - 1) * 100 if cost else 0.0
        trail = max(0.05, 0.10 * (1 - min(max(pnl / 100, 0.0), 0.4)))
        tp = max(peak * (1 - trail), cost)
        sl = cost * 0.92
        col = "#0a0" if pnl >= 0 else "#c00"
        days = 0
        bd = r.get("buy_date")
        if bd:
            try:
                days = (today - date.fromisoformat(str(bd)[:10])).days
            except Exception:  # noqa: BLE001
                pass
        trs.append(
            f"<tr><td>{sym}</td><td>{_h.escape(str(names.get(sym) or ''))}</td>"
            f"<td>{qty}</td><td>{cost:.2f}</td><td>{px:.2f}</td>"
            f"<td style='color:{col}'>{pnl:+.1f}%</td>"
            f"<td>{tp:.2f}</td><td>{sl:.2f}</td><td>{days}天</td></tr>")
    total = cash + mv
    head = f"<h3>{_h.escape(title or 'AIQ 持仓报告')} {datetime.now():%m-%d %H:%M}</h3>"
    summary = (
        "<table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse'>"
        "<tr bgcolor='#f0f0f0'><th colspan='4'>组合汇总</th></tr>"
        f"<tr><td>现金</td><td>{cash:,.0f}</td><td>持仓市值</td><td>{mv:,.0f}</td></tr>"
        f"<tr><td><b>总资产</b></td><td><b>{total:,.0f}</b></td>"
        f"<td>持仓数</td><td>{len(rows)}</td></tr></table>")
    detail = (
        "<br><table border='1' cellpadding='5' cellspacing='0' style='border-collapse:collapse'>"
        "<tr bgcolor='#f0f0f0'><th>代码</th><th>名称</th><th>数量</th><th>成本</th>"
        "<th>现价</th><th>盈亏</th><th>止盈线</th><th>止损线</th><th>持有</th></tr>"
        + "".join(trs) + "</table>")
    note = ("<p style='color:#888'>止盈线=动态止盈（不低于成本）；止损线=成本-8%。"
            "跌破止盈线锁利卖出，跌破止损线必卖。</p>")
    return head + summary + detail + note
