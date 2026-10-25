"""周期编排薄壳（P0-5）——实际逻辑在 aiq.pipeline.stages。

run_cycle 保留对外 API（scheduler / 面板 / CLI 均调用）：
  1. 校验阶段（交易日/暂停/时段）→ 2. 获取周期锁 → 3. run_stages 顺序执行
  4. 收尾：cycle_log 落库 + 释放锁。
"""

from __future__ import annotations

import json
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


# ---- 周期重叠锁（线程级 + 进程级文件锁，带 TTL / 心跳）----
# P0-2（2026-10-22 审计 E §4）：原实现只有"PID 还活着吗"一个判据 →
# 一个活着但卡死的 cycle 会让之后所有周期秒退且无任何告警（生产实锤：
# data/cycle.lock=40972、cycle_progress 停在 pct=8，人工 12 分钟后才止血）。
# 现在锁文件为 JSON {"pid","cycle_id","phase","started_at","heartbeat"}，
# 兼容旧的纯 pid 文本；锁龄（心跳）超过 schedule.cycle_lock_ttl_minutes
# （缺省 45）即判僵尸锁并抢占（记 WARNING）。
_cycle_thread_lock = threading.Lock()
_DEFAULT_LOCK_TTL_MINUTES = 45.0


def _lock_ttl_minutes(cfg: dict) -> float:
    """锁 TTL（分钟）：cfg.schedule.cycle_lock_ttl_minutes，缺省 45；非法值回退。"""
    try:
        _v = float((cfg or {}).get("schedule", {}).get(
            "cycle_lock_ttl_minutes", _DEFAULT_LOCK_TTL_MINUTES))
    except (TypeError, ValueError, AttributeError):
        return _DEFAULT_LOCK_TTL_MINUTES
    return _v if _v > 0 else _DEFAULT_LOCK_TTL_MINUTES


def _pid_alive(pid: int) -> bool:
    """进程存活检查（Windows）。

    P1-7①（2026-10-25 审查）：**必须与 aiq.common.task_lock._pid_alive 同修**。
    本轮只修了 task_lock 那一处，cycle.py 与 scheduler/manager.py 两处复制仍是
    "OpenProcess 成功即存活"——同一僵尸进程（已退出但句柄未释放）在这里仍判活。
    后果：周期锁靠 45 分钟 TTL 兜底（不会永久占死），但会白等一个周期。
    """
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        h = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return False
        try:
            code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
            if not ok:
                return False
            return int(code.value) == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _parse_dt(v) -> datetime | None:
    if v is None:
        return None
    try:
        return datetime.fromisoformat(str(v))
    except (TypeError, ValueError):
        return None


def _dt_age_minutes(ts: datetime | None, ref: datetime) -> float:
    """ts 距 ref 的分钟数（容忍 naive/aware 混用；缺失视为无穷老）。"""
    if ts is None:
        return float("inf")
    try:
        _a, _b = ts, ref
        if _a.tzinfo is None and _b.tzinfo is not None:
            _a = _a.replace(tzinfo=_b.tzinfo)
        elif _a.tzinfo is not None and _b.tzinfo is None:
            _b = _b.replace(tzinfo=_a.tzinfo)
        return (_b - _a).total_seconds() / 60.0
    except Exception:  # noqa: BLE001
        return float("inf")


def _lock_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["data_dir"]) / "cycle.lock"


def _read_cycle_lock(lock_path: Path) -> dict:
    """读周期锁：新格式 JSON 或旧格式纯 pid 文本（向后兼容）。

    返回 {pid, cycle_id, phase, started_at, heartbeat, legacy, raw}。
    heartbeat 缺失（旧格式/坏文件）→ 退回文件 mtime 作为锁龄依据。
    """
    out: dict = {"pid": 0, "cycle_id": "", "phase": "", "started_at": None,
                 "heartbeat": None, "legacy": True, "raw": ""}
    try:
        raw = lock_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return out
    out["raw"] = raw
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        if isinstance(data, dict):
            out["legacy"] = False
            try:
                out["pid"] = int(data.get("pid") or 0)
            except (TypeError, ValueError):
                out["pid"] = 0
            out["started_at"] = _parse_dt(data.get("started_at"))
            out["heartbeat"] = _parse_dt(data.get("heartbeat"))
            out["cycle_id"] = str(data.get("cycle_id") or "")
            out["phase"] = str(data.get("phase") or "")
    elif raw:
        # 旧格式：纯 pid 文本（可能带空白/换行）
        try:
            out["pid"] = int(raw.split()[0])
        except (ValueError, IndexError):
            out["pid"] = 0
    if out["heartbeat"] is None:
        try:
            out["heartbeat"] = datetime.fromtimestamp(lock_path.stat().st_mtime)
        except OSError:
            out["heartbeat"] = None
    return out


def _write_cycle_lock(lock_path: Path, cycle_id: str, phase: str,
                      started_at: datetime | None = None) -> None:
    """原子写锁（tmp + replace）：JSON 内容含 pid/started_at/heartbeat。"""
    _now = now_cn()
    payload = {"pid": os.getpid(), "cycle_id": cycle_id or "", "phase": phase or "",
               "started_at": (started_at or _now).isoformat(),
               "heartbeat": _now.isoformat()}
    tmp = lock_path.parent / (lock_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(lock_path)


def _heartbeat_cycle_lock(cfg: dict, phase: str = "") -> None:
    """刷新本进程持有的锁心跳（每阶段/每次进度写入调用；非本进程锁不动）。"""
    try:
        lock_path = _lock_path(cfg)
        st = _read_cycle_lock(lock_path)
        if st["legacy"] or st["pid"] != os.getpid():
            return  # 锁已被抢占/不是本进程写的 → 不覆盖
        _write_cycle_lock(lock_path, st["cycle_id"], phase or st["phase"],
                          started_at=st["started_at"])
    except Exception as e:  # noqa: BLE001
        logger.debug("周期锁心跳刷新失败（忽略）: %s", e)


def _acquire_cycle_lock(cfg: dict, cycle_id: str = "") -> bool:
    if not _cycle_thread_lock.acquire(blocking=False):
        logger.warning("已有周期在本进程运行中（线程锁），跳过本次")
        return False
    lock_path = _lock_path(cfg)
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        if lock_path.exists():
            st = _read_cycle_lock(lock_path)
            pid = int(st["pid"] or 0)
            ttl = _lock_ttl_minutes(cfg)
            age = _dt_age_minutes(st["heartbeat"], now_cn())
            _self = bool(pid) and pid == os.getpid()
            _alive = False if (not pid or _self) else _pid_alive(pid)
            if not _self and _alive and age <= ttl:
                logger.warning(
                    "已有周期在进程 %d 运行中（文件锁，心跳 %.1f 分钟前 < TTL %.0f 分钟），"
                    "跳过本次", pid, age, ttl)
                _cycle_thread_lock.release()
                return False
            if not _self and _alive:
                # 进程还活着但心跳停了 → 卡死周期（僵尸锁）：抢占，否则系统永久停摆
                logger.warning(
                    "僵尸周期锁抢占：pid=%d 仍存活但心跳已停 %.1f 分钟 > TTL %.0f 分钟"
                    "（锁内 phase=%s）——判为卡死周期并强制接管",
                    pid, age, ttl, st["phase"] or "?")
            elif not _self and pid:
                logger.warning("残留周期锁抢占：pid=%d 已不存在（最后心跳 %.1f 分钟前）",
                               pid, age)
            elif _self:
                logger.warning("发现本进程残留周期锁（pid=%d），强制接管", pid)
            else:
                logger.warning("周期锁文件内容无法识别（legacy=%s raw=%r），强制接管",
                               st["legacy"], str(st["raw"])[:80])
        _write_cycle_lock(lock_path, cycle_id, "启动")
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("周期锁检查失败（继续执行）: %s", e)
        _cycle_thread_lock.release()
        return True  # 锁失败不阻塞（保守：宁可并发也不中断周期）


def _release_cycle_lock(cfg: dict) -> None:
    try:
        lock_path = _lock_path(cfg)
        if lock_path.exists():
            st = _read_cycle_lock(lock_path)
            if int(st["pid"] or 0) == os.getpid():
                lock_path.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass
    finally:
        try:
            _cycle_thread_lock.release()
        except RuntimeError:
            pass


class _HeartbeatStage:
    """阶段心跳包装（P0-2）：每个 stage 开始/结束时刷新 cycle.lock 心跳。

    run_stages 只依赖 name / fatal / run，包装后行为与直接传 stage 完全一致。
    """

    def __init__(self, inner, beat) -> None:
        self._inner = inner
        self._beat = beat

    @property
    def name(self) -> str:
        return getattr(self._inner, "name", "stage")

    @property
    def fatal(self) -> bool:
        return bool(getattr(self._inner, "fatal", False))

    def run(self, ctx) -> None:
        try:
            self._beat(self.name)
        except Exception:  # noqa: BLE001
            pass
        try:
            return self._inner.run(ctx)
        finally:
            try:
                self._beat(self.name)
            except Exception:  # noqa: BLE001
                pass


def _enforce_stage_invariants(ctx, prog) -> None:
    """P0-4 兜底：ML 静默降级必须可区分（绝不允许"ok + 0 推荐 + 风控失明"）。

    stages/ml.py 的非致命异常只 warning 后继续 → ctx.predictions 空 → 聚合照跑
    → apply_risk_rules 只遍历 recs（signals/risk_rules.py:92）→ 持仓止损/止盈
    整体失明，而 cycle_log 仍记 ok。此处把"特征为空 / 预测为空"升级为 error 并
    写明确 phase 到 error 进度，不依赖 ML 阶段自身的 fatal 声明。
    """
    if ctx.status == "error":
        return
    _feat_n = 0
    try:
        if ctx.features is not None and not ctx.features.empty:
            _feat_n = len(ctx.features)
    except Exception:  # noqa: BLE001
        _feat_n = 0
    if _feat_n <= 0:
        ctx.status = "error"
        ctx.error = "阶段不变量失败：特征为空（ctx.features 无行），拒绝静默 ok"
        logger.error("[%s] %s", ctx.cycle_id, ctx.error)
        try:
            prog("特征", 100, ctx.error, status="error", error=ctx.error[:300])
        except Exception:  # noqa: BLE001
            pass
        return
    if not ctx.predictions:
        ctx.status = "error"
        ctx.error = (f"阶段不变量失败：ML 未产出任何预测（features {_feat_n} 行，"
                     "predictions 为空）——聚合将无候选且持仓风控失明，拒绝静默 ok")
        logger.error("[%s] %s", ctx.cycle_id, ctx.error)
        try:
            prog("ML 推理", 100, ctx.error, status="error", error=ctx.error[:300])
        except Exception:  # noqa: BLE001
            pass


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
        # P0-2：每次进度写入顺带刷新锁心跳（stage 内部长耗时时也能续期，
        # 避免单阶段超过 TTL 被下一次周期误判为僵尸锁）
        if status == "running":
            _heartbeat_cycle_lock(cfg, phase)

    def _beat(phase: str = "") -> None:
        _heartbeat_cycle_lock(cfg, phase)

    ctx = CycleContext(cfg=cfg, store=store, provider=provider, now=now,
                       cycle_id=cycle_id, dry_run=dry_run, force=force, prog=prog)

    # 1. 校验（交易日/暂停/时段）
    ValidateStage().run(ctx)
    if ctx.skip:
        return {"status": ctx.skip, "cycle_id": cycle_id}

    # 2. 周期重叠锁：获取失败说明有周期在跑，直接跳过
    if not _acquire_cycle_lock(cfg, cycle_id):
        prog("校验", 100, "已有周期在运行，本次跳过", status="skipped")
        # P0-2：skip_overlap 必须落 cycle_log——否则生产上无法统计/告警
        # "有多少周期因重叠被丢"（原实现只有 progress 文件被覆盖，库里看不到）
        try:
            store.log_cycle(cycle_id, now.isoformat(), (time.time() - t0) * 1000,
                            0, 0, "skip_overlap", None)
        except Exception as _e:  # noqa: BLE001
            logger.warning("skip_overlap 写 cycle_log 失败: %s", _e)
        logger.warning("周期 %s 因重叠被跳过（skip_overlap 已落库）", cycle_id)
        return {"status": "skip_overlap", "cycle_id": cycle_id}

    # 3. 顺序执行其余阶段（每阶段独立降级；致命失败终止）
    #
    # P（2026-10-22 板块双轨）：前段（快照→股票池→特征）必须在**并集**上算一次，
    # 后段（ML→新闻→智能体→聚合→模拟盘→告警→推送）逐轨执行。理由：
    #   - 特征与轨无关（逐股 f_* + 全市场聚合特征），并集算一次不会让两轨
    #     看到不同的特征值；而整周期跑两遍会让快照/全市场聚合查询/LLM 成本
    #     翻倍，并把 OOM 概率翻倍（9-30 停摆就是估值全表读所致）。
    #   - 后段必须分开：模型按轨选，决策池按轨排，模拟盘按轨记账，推送按轨分组。
    # legacy（未配置 profiles）时走原路径，逐行等价，便于回滚。
    from aiq.pipeline.stages import STAGES
    from aiq.pipeline.profile_runner import merge_results, run_profiles
    from aiq.profiles import is_legacy

    _head = STAGES[1:4]      # 快照 / 股票池 / 特征（共享成本）
    _tail = STAGES[4:]       # ML … 推送（逐轨）
    try:
        run_stages(ctx, [_HeartbeatStage(st, _beat) for st in _head])
        if not ctx.skip and ctx.status != "error":
            if is_legacy(ctx.cfg):
                run_stages(ctx, [_HeartbeatStage(st, _beat) for st in _tail])
            else:
                _children = run_profiles(
                    ctx, [_HeartbeatStage(st, _beat) for st in _tail])
                merge_results(ctx, _children)
    except CycleFatal as e:
        ctx.status = "error"
        ctx.error = str(e)
    except Exception as e:  # noqa: BLE001
        ctx.status = "error"
        ctx.error = str(e)
        logger.exception("周期 %s 未捕获异常: %s", cycle_id, e)

    # 3.5 阶段不变量校验（P0-4：ML 静默降级不得记 ok）
    _enforce_stage_invariants(ctx, prog)

    # 4. 收尾
    #
    # P2-23（2026-10-25 审查）：**收尾必须用 try/finally 释放周期锁**。
    # 旧实现是 `prog → log_cycle → _release_cycle_lock` 直线排列——只要
    # `store.log_cycle` 抛异常（SQLite busy_timeout=5000 在并发写时可耗尽），
    # 线程锁永不释放，本进程后续**所有**周期都会被"已有周期在本进程运行中"
    # 永久跳过，只能重启进程。收尾段的任何异常都不得阻断解锁。
    duration = (time.time() - t0) * 1000
    try:
        if ctx.skip:
            return {"status": ctx.skip, "cycle_id": cycle_id}
        if ctx.status == "error":
            prog("失败", 100, f"周期失败：{ctx.error}",
                 status="error", error=(ctx.error or "")[:300])
            logger.error("周期 %s 失败: %s", cycle_id, ctx.error)
            store.log_cycle(cycle_id, now.isoformat(), duration,
                            ctx.n_universe, ctx.n_recs, "error", ctx.error)
            _maybe_heartbeat(store, cfg, cycle_id, now, ctx)   # 失败也要通知
            return {"status": "error", "cycle_id": cycle_id, "error": ctx.error}

        prog("完成", 100, f"周期完成：{ctx.n_recs} 条买卖信号", status="done")
        logger.info("[%s] 完成: universe=%d recs=%d%s", cycle_id, ctx.n_universe,
                    ctx.n_recs,
                    f"（降级：{ctx.llm_degraded_reason}）" if ctx.llm_degraded_reason else "")
        store.log_cycle(cycle_id, now.isoformat(), duration,
                        ctx.n_universe, ctx.n_recs, "ok", None)
        _maybe_heartbeat(store, cfg, cycle_id, now, ctx)
        return {"status": "ok", "cycle_id": cycle_id,
                "n_universe": ctx.n_universe, "n_recs": ctx.n_recs}
    except Exception as _te:  # noqa: BLE001
        # 收尾失败仍要把状态返回给调用方（不能吞成"正常完成"）
        logger.exception("周期 %s 收尾失败: %s", cycle_id, _te)
        return {"status": "error", "cycle_id": cycle_id,
                "error": f"收尾失败: {_te}"}
    finally:
        _release_cycle_lock(cfg)


def _maybe_heartbeat(store, cfg, cycle_id: str, now, ctx) -> None:
    """每日首个周期发一封心跳邮件（无信号也发）。

    2026-10-25 用户要求："明早必须收到邮件"。`push.mode=only_on_signal` 下
    无信号 → 零推送 → 用户无法区分"今天没机会"和"程序挂了"。心跳只发每日首次，
    不刷屏；失败不影响周期结果。
    """
    try:
        if not bool((cfg.get("push") or {}).get("heartbeat_enabled", True)):
            return
        # 用**标题里的日期（MM-DD，本地时间）**判断今天是否已发，而不是拿 ts 做
        # 字符串比较。2026-10-26 实测踩坑：push_log.ts 存的是带时区偏移的 ISO
        # 串（曾出现 +01:00 / +00:00 两种），与本地 "YYYY-MM-DD 00:00:00" 做字符串
        # 比较永远命中 0 条 → 守卫失效 → 每个周期都发一封（一天 4~5 封）。
        _md = now.strftime("%m-%d")
        n = store.query_one(
            "SELECT COUNT(*) AS n FROM push_log WHERE channel='email' "
            "AND title LIKE ? AND status='ok'",
            (f"%心跳 {_md}%",))["n"]
        if n:
            return
        from aiq.ml import registry as _reg
        try:
            dv = _reg.current_data_version()
        except Exception:  # noqa: BLE001
            dv = "?"
        rows = store.query(
            "SELECT profile, model_version FROM model_registry "
            "WHERE kind='lgb' AND regime IS NULL AND (status IS NULL OR status!='retired') "
            "ORDER BY trained_at DESC")
        seen, models = set(), []
        for r in rows:
            pf = r["profile"] or "?"
            if pf in seen:
                continue
            seen.add(pf)
            models.append(f"{pf}={r['model_version']}")
        status_cn = {"ok": "正常完成", "error": "失败"}.get(ctx.status, ctx.status)
        title = f"AIQ 周期心跳 {now.strftime('%m-%d %H:%M')} {status_cn}"
        text = (f"周期 ID: {cycle_id}\n"
                f"状态: {status_cn}\n"
                f"股票池: {ctx.n_universe} 只\n"
                f"信号数: {ctx.n_recs}\n"
                f"数据版本: {dv}\n"
                f"现役模型: {', '.join(models) or '无'}\n"
                f"降级原因: {ctx.llm_degraded_reason or '无'}\n"
                f"错误: {ctx.error or '无'}\n\n"
                "本邮件由每日首周期自动发送（push.heartbeat_enabled），"
                "收到即说明程序在正常运行。")
        from aiq.notify.notifier import push_with_fallback
        ok = push_with_fallback(store, title, text, cfg=cfg)
        logger.info("[%s] 心跳邮件 %s", cycle_id, "已发送" if ok else "发送失败")
    except Exception as e:  # noqa: BLE001
        logger.warning("心跳邮件失败（不影响周期）: %s", e)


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
        # P（2026-08-11 统一）：微信失败自动邮件兜底（push_with_fallback
        # 内部完成微信→邮件→push_log 双通道留痕）
        import hashlib as _hashlib
        text_hash = _hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        from aiq.notify.notifier import push_with_fallback
        _ok = push_with_fallback(store, title, text, cfg=cfg)
        result = type("PushResult", (), {"ok": _ok, "detail": ""})()
        if _ok:
            syms = [r["symbol"] for r in new_signals]
            ph = ",".join("?" * len(syms))
            # P0（2026-10-23）：push_channel 必须记录**真正送达**的通道。
            # 旧实现硬编码 'weixin'——微信失败、邮件兜底成功时仍写 weixin，
            # 导致事后排查（面板/审计/我自己）误判"邮件没在发"。真实通道从
            # push_log 里取（push_with_fallback 会为每条通道各写一行 status）。
            _ch_rows = store.query(
                "SELECT channel FROM push_log WHERE title=? AND status='ok' "
                "ORDER BY id DESC LIMIT 1", (title,))
            _channel = _ch_rows[0]["channel"] if _ch_rows else "unknown"
            store.execute(
                f"UPDATE recommendation SET pushed_flag=1, push_channel=? "
                f"WHERE cycle_id=? AND symbol IN ({ph})",
                (_channel, cycle_id, *syms))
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
