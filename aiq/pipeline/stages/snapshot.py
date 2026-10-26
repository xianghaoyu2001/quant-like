"""周期阶段化管线（P0-5）——run_cycle 的拆解实现。

原 cycle.py 是 400+ 行单函数、10 个阶段靠注释分隔、巨型 try/except。
本模块把每个阶段抽为独立 Stage 类：
  - 每阶段独立 try/except 降级（致命阶段抛 CycleFatal 终止周期）；
  - 每阶段独立可测（直接实例化传 fake ctx）；
  - 每阶段可配置跳过（config stages.<name>: false）。
对外 API 不变：run_cycle(now, dry_run, force) 在 cycle.py 保留薄壳。

阶段顺序：校验 → 快照 → 股票池 → 特征 → ML → LLM 池/新闻 → 智能体 → 聚合
→ 模拟盘 → 盘中告警 → 推送。
"""
from __future__ import annotations
import logging
import threading
from aiq.common.net import run_with_deadline
from aiq.pipeline.stages._shared import CycleContext, CycleFatal, Stage

logger = logging.getLogger(__name__)


class SnapshotStage(Stage):
    name = "行情"
    fatal = True

    # P（2026-09-16 瞬时故障加固）：9-15 09:35 东财直连 ConnectionReset +
    # 降级链所需的代码表同时失败 → 快照为空 → 整个周期致命终止。一次网络抖动
    # 不该报废整个周期（与资金流/roe 同类"瞬时即致命"病）。现做 2 次重试
    # （每次重新走完整降级链），仍失败才抛致命——真实源故障仍会显式暴露。
    _RETRIES = 3
    _RETRY_WAIT_S = 5

    def run(self, ctx: CycleContext) -> None:
        import time as _time
        snapshot = None
        for _attempt in range(1, self._RETRIES + 1):
            snapshot = run_with_deadline(ctx.provider.spot_snapshot, 90,
                                         default=None, desc="行情快照")
            if snapshot is not None and not snapshot.empty:
                if _attempt > 1:
                    logger.info("[%s] 行情快照第 %d 次重试成功（%d 条）",
                                ctx.cycle_id, _attempt, len(snapshot))
                break
            if _attempt < self._RETRIES:
                logger.warning("[%s] 行情快照为空（第 %d/%d 次），%d 秒后重试",
                               ctx.cycle_id, _attempt, self._RETRIES,
                               self._RETRY_WAIT_S)
                _time.sleep(self._RETRY_WAIT_S)
        if snapshot is None or snapshot.empty:
            raise CycleFatal(f"快照为空（已重试 {self._RETRIES} 次，数据源疑似故障）")
        # 2026-10-26 审计 P1-7：记录快照**采集时刻**供后续报价新鲜度检查。
        # 旧实现只把 ts 写进库表，内存帧无 ts 列 → paper 阶段无法判断报价年龄。
        ctx.snapshot_ts = ctx.now.isoformat()
        ctx.store.upsert_snapshot(snapshot.to_dict("records"), ctx.now.isoformat())
        ctx.snapshot = snapshot
        ctx.prog("行情", 5, f"快照完成（{len(snapshot)} 条）")


# ---------------------------------------------------------------------------
# 3. 股票池
# ---------------------------------------------------------------------------
