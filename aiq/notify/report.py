"""推送报告生成（P：微信/面板共用的详细报告格式——持仓报告 + 信号推送）。

原实现：持仓一行、信号 80 字截断——信息量不足。本模块提供：
- build_holdings_report：组合汇总 + 逐只明细（名称/数量/成本/实时价/盈亏/止盈止损线/
  峰值回撤/持仓天数/模型分位/LLM 裁定）+ 风险提示
- build_signal_text：买卖信号详细文本（完整 reasons + 名称 + 现价）
"""

from __future__ import annotations

import logging
from datetime import date as _date

import pandas as pd

logger = logging.getLogger(__name__)


def _live_prices(store, symbols: list[str]) -> dict[str, float]:
    """实时价：腾讯批量（快）；失败回退最新快照价。"""
    out: dict[str, float] = {}
    syms = [s for s in symbols if s]
    if not syms:
        return out
    try:
        from aiq.data.provider import TencentProvider
        df = TencentProvider().spot(syms)
        out = {str(r["symbol"]).zfill(6): float(r["price"])
               for _, r in df.iterrows() if r.get("price")}
    except Exception as _e:  # noqa: BLE001
        pass
    if len(out) < len(syms):
        try:
            rows = store.query(
                "SELECT symbol, price FROM realtime_snapshot "
                "WHERE ts=(SELECT MAX(ts) FROM realtime_snapshot)")
            snap = {str(r["symbol"]).zfill(6): float(r["price"]) for r in rows
                    if r.get("price")}
            for s in syms:
                out.setdefault(s, snap.get(s))
        except Exception:  # noqa: BLE001
            pass
    return out


def _names(store) -> dict[str, str]:
    try:
        return {r["symbol"]: r["name"] for r in store.query(
            "SELECT symbol, name FROM instrument")}
    except Exception:  # noqa: BLE001
        return {}


def _model_scores(store) -> dict[str, float]:
    """最新预测批各股模型分（raw）。"""
    try:
        rows = store.query(
            "SELECT symbol, score FROM prediction "
            "WHERE ts=(SELECT MAX(ts) FROM prediction)")
        return {str(r["symbol"]).zfill(6): float(r["score"]) for r in rows}
    except Exception:  # noqa: BLE001
        return {}


def _dynamic_trail(pnl_pct: float) -> float:
    """动态止盈线（浮盈越厚越紧，与 risk_rules 同口径）。"""
    return max(0.05, 0.10 * (1.0 - min(max(pnl_pct, 0.0), 0.4)))


def build_holdings_report(store, cfg: dict, *, title: str | None = None,
                          user_symbols: set[str] | None = None,
                          profile: str | None = None) -> str:
    """详细持仓报告：组合汇总 + 逐只明细 + 风险提示。

    user_symbols: 用户真实持仓（如 688307）加 ★ 标注。
    profile: 板块双轨轨名（2026-10-22）。非空时只读该轨持仓——否则收盘
    总结会把两轨的持仓混在一张报告里（持仓数/市值/盈亏全错）。
    """
    from aiq.common.timezone import now as _now
    from aiq.profiles import LEGACY, has_column
    if profile and profile != LEGACY and has_column(store, "paper_position"):
        pos = store.query(
            "SELECT * FROM paper_position WHERE qty>0 AND profile=? ORDER BY symbol",
            (profile,))
    else:
        pos = store.query("SELECT * FROM paper_position WHERE qty>0 ORDER BY symbol")
    if not pos:
        return "暂无持仓"
    names = _names(store)
    scores = _model_scores(store)
    lp = _live_prices(store, [p["symbol"] for p in pos])
    acct = store.query_one("SELECT cash FROM paper_account WHERE id=1")
    cash = float(acct["cash"]) if acct else 0.0
    today = _now().strftime("%Y-%m-%d")
    # 今日已实现盈亏
    realized_today = 0.0
    try:
        rt = store.query(
            "SELECT SUM(realized_pnl) s FROM paper_trade "
            "WHERE realized_pnl IS NOT NULL AND substr(ts,1,10)=?", (today,))
        realized_today = float(rt[0]["s"] or 0) if rt else 0.0
    except Exception:  # noqa: BLE001
        pass
    user_syms = user_symbols or {"688307"}

    lines = [f"📊 {title or 'AI量化持仓报告'} {today[:5]} {_now().strftime('%H:%M')}",
             "━━━━━━━━━━━━━━"]
    mv = 0.0
    detail: list[str] = []
    risks: list[str] = []
    # 全市场模型分位（打分 0-100 = 当日截面排名）
    all_scores = sorted(scores.values()) if scores else []
    for p in pos:
        sym = str(p["symbol"]).zfill(6)
        qty = int(p["qty"])
        cost = float(p["avg_cost"])
        px = lp.get(sym) or float(p["last_price"] or cost)
        peak = float(p["peak_price"] or px)
        pnl = (px - cost) * qty
        pnl_pct = (px / cost - 1) * 100 if cost else 0.0
        dd = (px / peak - 1) * 100 if peak else 0.0
        mv += qty * px
        trail = _dynamic_trail(pnl_pct / 100)
        tp = peak * (1 - trail)
        sl = cost * 0.92
        days = 0
        if p.get("buy_date"):
            try:
                days = (_date.today() - _date.fromisoformat(str(p["buy_date"])[:10])).days
            except Exception:  # noqa: BLE001
                pass
        star = " ★" if sym in user_syms else ""
        nm = names.get(sym, "")
        # P（2026-08-05 用户要求）：打分 0-100（当日截面分位）+ 操作建议
        score = scores.get(sym)
        if score is not None and all_scores:
            rank_pct = sum(1 for s in all_scores if s <= score) / len(all_scores)
            score100 = int(round(rank_pct * 100))
            score_txt = f"打分 {score100}/100（top {100 - score100}%）"
        else:
            score100 = None
            score_txt = "打分 —"
        advice = _advice(px, tp, sl, dd, pnl_pct, score100)
        detail.append(f"📌 {sym} {nm}{star}")
        detail.append(f"   持仓 {qty}股 | 成本 {cost:.3f} | 现价 {px:.2f} "
                      f"| 盈亏 {pnl:+,.0f}（{pnl_pct:+.1f}%）")
        detail.append(f"   峰值回撤 {dd:.1f}% | 止盈线 {tp:.2f} | 止损线 {sl:.2f} "
                      f"| 持有 {days}天 | {score_txt}")
        detail.append(f"   💡 建议：{advice}")
        # 风险提示
        if px <= tp * 1.02:
            risks.append(f"⚠️ {sym} 接近动态止盈线（{px:.2f} vs {tp:.2f}）")
        if px <= sl * 1.02:
            risks.append(f"🔴 {sym} 接近成本止损线（{px:.2f} vs {sl:.2f}）")
        if dd <= -8:
            risks.append(f"⚠️ {sym} 峰值回撤 {dd:.1f}%")
    total = cash + mv
    pct = mv / total * 100 if total else 0.0
    lines.append(f"💰 总资产 {total:,.0f} | 现金 {cash:,.0f} | 市值 {mv:,.0f} "
                 f"| 仓位 {pct:.0f}%")
    lines.append(f"📈 今日已实现 {realized_today:+,.0f} 元 | 持仓 {len(pos)} 只")
    # P（2026-08-05 用户要求）：操作提示醒目区（建议卖出/减仓的持仓置顶）
    act_lines = [d for d in detail if "建议：" in d and ("卖出" in d or "减仓" in d)]
    if act_lines:
        lines.append("━━━━━━━━━━━━━━")
        lines.append("⛔ 操作提示（建议卖出/减仓）")
        for d in act_lines:
            sym = d.split(" ")[0].replace("📌", "").strip()
            adv = d.split("建议：")[-1]
            lines.append(f"  {sym} → {adv}")
    lines.append("━━━━━━━━━━━━━━")
    lines.extend(detail)
    if risks:
        lines.append("━━━━━━━━━━━━━━")
        lines.append("⚠️ 风险提示")
        lines.extend(risks)
    return "\n".join(lines)


def _advice(px: float, tp: float, sl: float, dd: float, pnl_pct: float,
            score100: int | None) -> str:
    """单只操作建议（规则驱动：止盈/止损线优先，其次模型打分/趋势）。"""
    if sl > 0 and px <= sl * 1.02:
        return f"🔴 卖出（已近成本止损线 {sl:.2f}）"
    if tp > 0 and px <= tp * 1.02:
        return f"🟡 减仓/卖出（接近动态止盈线 {tp:.2f}，锁利）"
    if dd <= -8:
        return f"🟡 减仓（峰值回撤 {dd:.1f}% 扩大）"
    if score100 is not None:
        if score100 >= 70:
            return f"✅ 持有（模型强：top {100 - score100}%）"
        if score100 >= 40:
            return f"◽ 持有（模型中性）"
        return f"◻️ 关注（模型偏弱：top {100 - score100}% 外）——未破位可持有，破位执行止损"
    return "◽ 持有（无模型分，按价格线执行）"


def build_signal_text(new_signals: list[dict], store, cfg: dict) -> str:
    """买卖信号详细文本（完整 reasons + 名称 + 现价 + 强标识）。

    卖出/买入分开醒目区（⛔/🚨），一眼可辨。"""
    names = _names(store)
    lp = _live_prices(store, [r["symbol"] for r in new_signals])
    sells = [r for r in new_signals if r["action"] == "sell"]
    buys = [r for r in new_signals if r["action"] == "buy"]
    lines: list[str] = []
    # 板块双轨（2026-10-22）：分轨推送时在正文首行标出轨道，避免两轨
    # 标题相同、用户分不清哪条是科创板哪条是主板。
    _label = (cfg or {}).get("_profile_label")
    if _label and (cfg or {}).get("_profile") not in (None, "legacy"):
        lines.append(f"🏷 轨道：{_label}")
        lines.append("")
    for grp, title, mark in ((sells, "⛔⛔ 卖出信号 ⛔⛔", "🔴"),
                             (buys, "🚨🚨 买入信号 🚨🚨", "🟢")):
        if not grp:
            continue
        lines.append(title)
        for r in grp[:6]:
            sym = str(r["symbol"]).zfill(6)
            nm = names.get(sym, "")
            px = lp.get(sym)
            lines.append(f"{mark} {sym} {nm}"
                         + (f"  现价 {px:.2f}" if px else ""))
            lines.append(f"   分{r.get('final_score', 0):.2f} "
                         f"置信{r.get('confidence', 0):.1f}")
            for t in r.get("reasons", [])[:5]:
                lines.append(f"   · {t}")
        lines.append("")
    return "\n".join(lines).rstrip()
