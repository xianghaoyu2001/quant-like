"""周期编排薄壳（P0-5）——实际逻辑在 aiq.pipeline.stages。

run_cycle 保留对外 API（scheduler / 面板 / CLI 均调用）：
  1. 校验阶段（交易日/暂停/时段）→ 2. 获取周期锁 → 3. run_stages 顺序执行
  4. 收尾：cycle_log 落库 + 释放锁。
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path

from aiq.common import calendar as _calendar
from aiq.common.net import set_network_guard
from aiq.common.timezone import now as now_cn
from aiq.config import load_config
from aiq.data.provider import DataProvider
from aiq.data.sqlite_store import SqliteStore
from aiq.ml import registry

logger = logging.getLogger(__name__)


def _store(cfg: dict) -> SqliteStore:
    return SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])


# ---- 周期重叠锁（线程级 + 进程级文件锁）----
_cycle_thread_lock = threading.Lock()


def _pid_alive(pid: int) -> bool:
    """进程存活检查（Windows 用 OpenProcess，os.kill(pid,0) 会误发 CTRL_C_EVENT）。"""
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return False
        ctypes.windll.kernel32.CloseHandle(h)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _acquire_cycle_lock(cfg: dict) -> bool:
    if not _cycle_thread_lock.acquire(blocking=False):
        logger.warning("已有周期在本进程运行中（线程锁），跳过本次")
        return False
    lock_path = Path(cfg["paths"]["data_dir"]) / "cycle.lock"
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        if lock_path.exists():
            pid = int(lock_path.read_text().strip() or "0")
            if pid != os.getpid() and _pid_alive(pid):
                logger.warning("已有周期在进程 %d 运行中（文件锁），跳过本次", pid)
                _cycle_thread_lock.release()
                return False
        lock_path.write_text(str(os.getpid()))
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("周期锁检查失败（继续执行）: %s", e)
        _cycle_thread_lock.release()
        return True  # 锁失败不阻塞（保守：宁可并发也不中断周期）


def _release_cycle_lock(cfg: dict) -> None:
    try:
        lock_path = Path(cfg["paths"]["data_dir"]) / "cycle.lock"
        if lock_path.exists() and lock_path.read_text().strip() == str(os.getpid()):
            lock_path.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass
    finally:
        _cycle_thread_lock.release()


def _write_progress(cfg: dict, cycle_id: str, phase: str, pct: int, msg: str,
                    status: str = "running", error: str | None = None) -> None:
    from aiq.pipeline.progress import write_progress as _wp
    _wp(cfg, "cycle", phase, pct, msg, status=status, error=error, run_id=cycle_id)


def run_cycle(now: datetime | None = None, dry_run: bool = False, force: bool = False) -> dict:
    """执行一个完整周期，返回摘要 dict。dry_run 不推送、不模拟成交；force 跳过时段校验。"""
    t0 = time.time()
    now = now or now_cn()
    cfg = load_config()
    cycle_id = registry.gen_cycle_id()
    store = _store(cfg)
    provider = DataProvider()
    # 网络兜底：DNS 挂死用线程隔离，其余 socket 超时 20s
    set_network_guard(20.0)

    from aiq.pipeline.stages import (CycleContext, CycleFatal, PaperStage,
                                     ValidateStage, run_stages)

    def prog(phase: str, pct: int, msg: str, status: str = "running",
             error: str | None = None):
        _write_progress(cfg, cycle_id, phase, pct, msg, status, error)

    ctx = CycleContext(cfg=cfg, store=store, provider=provider, now=now,
                       cycle_id=cycle_id, dry_run=dry_run, force=force, prog=prog)

    # 1. 校验（交易日/暂停/时段）
    ValidateStage().run(ctx)
    if ctx.skip:
        return {"status": ctx.skip, "cycle_id": cycle_id}

    # 2. 周期重叠锁：获取失败说明有周期在跑，直接跳过
    if not _acquire_cycle_lock(cfg):
        prog("校验", 100, "已有周期在运行，本次跳过", status="skipped")
        return {"status": "skip_overlap", "cycle_id": cycle_id}

    # 3. 顺序执行其余阶段（每阶段独立降级；致命失败终止）
    from aiq.pipeline.stages import STAGES
    try:
        run_stages(ctx, STAGES[1:])
    except CycleFatal as e:
        ctx.status = "error"
        ctx.error = str(e)
    except Exception as e:  # noqa: BLE001
        ctx.status = "error"
        ctx.error = str(e)
        logger.exception("周期 %s 未捕获异常: %s", cycle_id, e)

    # 4. 收尾
    duration = (time.time() - t0) * 1000
    if ctx.skip:
        _release_cycle_lock(cfg)
        return {"status": ctx.skip, "cycle_id": cycle_id}
    if ctx.status == "error":
        prog("失败", 100, f"周期失败：{ctx.error}", status="error", error=(ctx.error or "")[:300])
        logger.error("周期 %s 失败: %s", cycle_id, ctx.error)
        store.log_cycle(cycle_id, now.isoformat(), duration,
                        ctx.n_universe, ctx.n_recs, "error", ctx.error)
        _release_cycle_lock(cfg)
        return {"status": "error", "cycle_id": cycle_id, "error": ctx.error}

    prog("完成", 100, f"周期完成：{ctx.n_recs} 条买卖信号", status="done")
    logger.info("[%s] 完成: universe=%d recs=%d%s", cycle_id, ctx.n_universe, ctx.n_recs,
                f"（降级：{ctx.llm_degraded_reason}）" if ctx.llm_degraded_reason else "")
    store.log_cycle(cycle_id, now.isoformat(), duration,
                    ctx.n_universe, ctx.n_recs, "ok", None)
    _release_cycle_lock(cfg)
    return {"status": "ok", "cycle_id": cycle_id,
            "n_universe": ctx.n_universe, "n_recs": ctx.n_recs}


def _maybe_push(store: SqliteStore, cfg: dict, cycle_id: str, now: datetime,
                active_recs: list[dict]) -> None:
    """only_on_signal 模式：相对上一周期出现新买卖信号才推送。"""
    if cfg["push"]["mode"] != "only_on_signal":
        return
    if not active_recs:
        return
    since = now.strftime("%Y-%m-%d 00:00:00")
    if store.push_count_since(since) >= cfg["push"]["max_daily_pushes"]:
        logger.info("今日推送已达上限，跳过")
        return
    last = store.query(
        "SELECT symbol, action FROM recommendation WHERE cycle_id<>? AND ts>=? "
        "AND pushed_flag=1 ORDER BY ts DESC LIMIT 50",
        (cycle_id, now.strftime("%Y-%m-%d 00:00:00")))
    last_set = {(r["symbol"], r["action"]) for r in last}
    new_signals = [r for r in active_recs if (r["symbol"], r["action"]) not in last_set]
    if len(new_signals) < cfg["push"]["min_new_signals_to_push"]:
        return

    title = f"AI量化信号 {now.strftime('%m-%d %H:%M')}"
    # P（2026-08-05 用户要求）：信号文本详细化——完整 reasons + 名称 + 现价
    try:
        from aiq.notify.report import build_signal_text
        text = build_signal_text(new_signals, store, cfg)
    except Exception as _e:  # noqa: BLE001
        logger.warning("详细信号文本生成失败（回退简版）: %s", _e)
        lines = [f"{'买' if r['action']=='buy' else '卖'} {r['symbol']} "
                 f"分{r['final_score']:.2f} 置信{r.get('confidence', 0):.1f} "
                 f"{'；'.join(r.get('reasons', []))[:80]}" for r in new_signals[:8]]
        text = "\n".join(lines)
    try:
        from aiq.notify.weixin_channel import WeixinChannel
        channel = WeixinChannel()
        import hashlib as _hashlib
        text_hash = _hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        result = channel.push(title, text)
        store.insert_push_log(now.isoformat(), "weixin", title, text_hash,
                              "ok" if result.ok else "failed")
        # P（2026-08-07 HuntSignals）：微信失败时邮件兜底——微信 context_token
        # 寿命短（失效即静默丢失，用户无感知），email 通道此前全库无调用者
        if not result.ok:
            try:
                from aiq.notify.email_channel import send_email
                ok, detail = send_email(title, text)
                store.insert_push_log(now.isoformat(), "email", title, text_hash,
                                      "ok" if ok else "failed")
                if ok:
                    logger.warning("微信推送失败，已邮件兜底: %s", detail)
                else:
                    logger.warning("微信推送失败且邮件兜底也失败: %s / %s",
                                   result.detail, detail)
            except Exception as _em:  # noqa: BLE001
                logger.warning("邮件兜底失败: %s", _em)
        if result.ok:
            syms = [r["symbol"] for r in new_signals]
            ph = ",".join("?" * len(syms))
            store.execute(
                f"UPDATE recommendation SET pushed_flag=1, push_channel='weixin' "
                f"WHERE cycle_id=? AND symbol IN ({ph})",
                (cycle_id, *syms))
        # P2 多通道：配置 push.webhook_url 时同步推送（钉钉/企业微信/Server酱）
        try:
            from aiq.notify.webhook import push_webhook
            wr = push_webhook(cfg, title, text)
            if wr is not None:
                store.insert_push_log(now.isoformat(), "webhook", title, text_hash,
                                      "ok" if wr.ok else "failed")
        except Exception as _e:  # noqa: BLE001
            logger.warning("webhook 推送失败: %s", _e)
        logger.info("推送结果: %s", result)
    except Exception as e:  # noqa: BLE001
        import hashlib as _hashlib
        store.insert_push_log(now.isoformat(), "weixin", title,
                              _hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], "error")
        logger.warning("推送失败: %s", e)
