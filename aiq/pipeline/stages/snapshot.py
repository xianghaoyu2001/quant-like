"""行情快照抓取（多源降级 + 重试；空快照 = 致命）。

管线总览/阶段顺序/降级语义的唯一权威：aiq.pipeline.stages.__init__。
"""
from __future__ import annotations
import logging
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
