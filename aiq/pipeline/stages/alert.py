"""持仓盘中异动告警（跌幅超阈值即时推送）。

管线总览/阶段顺序/降级语义的唯一权威：aiq.pipeline.stages.__init__。
"""
from __future__ import annotations
import logging
from aiq.pipeline.stages._shared import CycleContext, Stage

logger = logging.getLogger(__name__)


class AlertStage(Stage):
    name = "告警"

    def run(self, ctx: CycleContext) -> None:
        if ctx.dry_run:
            return
        try:
            thr = float(ctx.cfg["push"].get("alert_drop_pct", 3.0))
            if thr <= 0 or ctx.snapshot is None or ctx.snapshot.empty:
                return
            today = ctx.now.strftime("%Y-%m-%d")
            alerts = {r["symbol"] for r in ctx.store.query(
                "SELECT symbol FROM alert_log WHERE ts>=? AND kind='drop'",
                (today,))}
            lines = []
            for _, r in ctx.snapshot.iterrows():
                sym = str(r["symbol"]).zfill(6)
                if sym not in ctx.holdings or sym in alerts:
                    continue
                try:
                    chg = float(r["change_pct"])
                except (TypeError, ValueError):
                    continue
                if chg <= -thr:
                    name = r.get("name", "")
                    lines.append(f"{name}({sym}) 跌 {chg:.1f}%")
                    alerts.add(sym)
                    ctx.store.insert_alert(ctx.now.isoformat(), "drop", sym,
                                           "持仓异动", f"{name} 跌 {chg:.1f}%", "ok")
            if lines:
                title = f"持仓异动 {ctx.now.strftime('%H:%M')}"
                # P（2026-08-11 统一）：微信失败自动邮件兜底（原实现失败静默丢失）
                from aiq.notify.notifier import push_with_fallback
                # P2-24（2026-10-25 审查）：**必须传 cfg** —— 不传时 notifier 里
                # weixin_on 恒为 True，会先试早已失效 8 周的微信（每次最多 3×20s
                # 超时 + 退避）再走邮件兜底。持仓急跌告警是时效性最强的一类，
                # 8 周的无效等待不能留。
                push_with_fallback(ctx.store, title, "\n".join(lines[:8]), cfg=ctx.cfg)
                logger.info("持仓异动告警推送: %s", "、".join(lines[:8]))
        except Exception as e:  # noqa: BLE001
            logger.warning("盘中告警失败: %s", e)


# ---------------------------------------------------------------------------
# 11. 推送（新信号）
# ---------------------------------------------------------------------------
