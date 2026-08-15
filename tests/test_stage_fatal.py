"""阶段编排错误处理回归测试（P0 修复）。

此前 run_stages 的通用 Exception 分支只把 fatal stage 标为 error，不记录
错误、不 break；且多个 stage 未导入 CycleFatal，致命异常会以 NameError 穿透。
"""

from __future__ import annotations

from datetime import datetime

from aiq.data.sqlite_store import SqliteStore
from aiq.pipeline.stages import CycleContext, CycleFatal, Stage, run_stages


def _ctx(tmp_path) -> CycleContext:
    store = SqliteStore(tmp_path / "stage_test.db")
    return CycleContext(
        cfg={"paths": {"data_dir": str(tmp_path)}},
        store=store,
        provider=None,
        now=datetime(2026, 8, 15, 10, 0),
        cycle_id="cyc_stage_test",
        dry_run=False,
        force=True,
        prog=lambda *a, **k: None,
    )


def test_fatal_stage_stops_and_records_error(tmp_path):
    executed = []

    class FatalStage(Stage):
        name = "fatal"
        fatal = True

        def run(self, ctx):
            raise CycleFatal("boom")

    class AfterStage(Stage):
        name = "after"

        def run(self, ctx):
            executed.append(True)

    ctx = _ctx(tmp_path)
    run_stages(ctx, [FatalStage(), AfterStage()])
    assert ctx.status == "error"
    assert ctx.error == "boom"
    assert executed == []


def test_fatal_unexpected_exception_stops(tmp_path):
    executed = []

    class OopsStage(Stage):
        name = "oops"
        fatal = True

        def run(self, ctx):
            raise RuntimeError("unexpected")

    class AfterStage(Stage):
        name = "after"

        def run(self, ctx):
            executed.append(True)

    ctx = _ctx(tmp_path)
    run_stages(ctx, [OopsStage(), AfterStage()])
    assert ctx.status == "error"
    assert ctx.error == "unexpected"
    assert executed == []
