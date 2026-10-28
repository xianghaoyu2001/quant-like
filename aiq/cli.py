"""命令行入口：python -m aiq.cli <cmd>

命令：init | cycle | run | train | backtest | paper | fetch | probe | push
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from pathlib import Path

from aiq.config import load_config


class _CnFormatter(logging.Formatter):
    """日志时间戳固定 Asia/Shanghai（冻结 exe 里 time.localtime 可能按 UTC）。"""

    def formatTime(self, record, datefmt=None):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        ct = datetime.fromtimestamp(record.created, ZoneInfo("Asia/Shanghai"))
        if datefmt:
            return ct.strftime(datefmt)
        return ct.strftime("%Y-%m-%d %H:%M:%S") + f",{int(record.msecs):03d}"


def _setup_logging(cfg: dict) -> None:
    level = getattr(logging, cfg["logging"].get("level", "INFO"))
    handlers = [logging.StreamHandler(sys.stdout)]
    try:
        from pathlib import Path
        p = Path(cfg["paths"]["data_dir"]) / cfg["logging"].get("file", "logs/aiq.log")
        p.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(p, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    for h in handlers:
        h.setFormatter(_CnFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=level, handlers=handlers)


def cmd_init(_args) -> int:
    from aiq.data.provider import DataProvider
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml import registry
    from aiq.data.incremental import update_instruments

    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    provider = DataProvider()
    snapshot = provider.spot_snapshot()
    if snapshot is not None and not snapshot.empty:
        store.upsert_snapshot(snapshot.to_dict("records"), "")
        n = update_instruments(store, snapshot)
        print(f"instrument 表更新 {n} 条")
    print("初始化完成（表结构已建，数据版本", registry.current_data_version(), "）")
    return 0


def cmd_cycle(args) -> int:
    from datetime import datetime
    from aiq.pipeline.cycle import run_cycle
    now = None
    if getattr(args, "date", None):
        now = datetime.strptime(args.date, "%Y-%m-%d %H:%M")
    result = run_cycle(now=now, dry_run=args.dry_run, force=args.force)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("status") == "ok" else 1


def cmd_run(_args) -> int:
    import os
    from pathlib import Path as _Path
    from aiq.scheduler import manager as _mgr
    from aiq.scheduler.jobs import build_scheduler
    cfg = load_config()
    data_dir = _Path(cfg["paths"]["data_dir"])
    pf = _mgr.pid_file(data_dir)
    # 单实例保护：与面板 manager.start_scheduler / menu.ps1 共用 scheduler.pid。
    # 已存在且存活则退出（防止重复调度器并发跑周期/推送）。
    if pf.exists():
        try:
            pid = int(pf.read_text().strip())
        except ValueError:
            pid = -1
        # P（2026-08-24 死循环修复）：必须排除"pid 文件里就是自己"——Guard2 拉起时
        # 会抢先写 pid（PyInstaller 解压需数秒，写发生在本进程读之前），无此保护
        # 则新进程读到自己的 pid → 误判"已在运行"→ 启动即自杀 → 守护每分钟重拉
        # → 无限循环（当日 13:02-13:07 实证：连杀 6 个新实例无一存活）。
        # 2026-10-24：再加一道保险——pid 可能被 Windows **重用**给无关进程。
        # 若该 pid 存活但不是调度器（命令行不含 aiq.cli run / aiq\cli.py run），
        # 视为陈旧 pid 文件并继续启动，否则会被永久锁死（当日实证：
        # pid 文件写着已死的 46864，几次重启都被"已在运行"挡回）。
        # 保守优先：**pid 存活就当作已在运行**（宁可少启一个，不可多启一个。
        # 重复调度器的代价 = 重复周期/重复成交/重复推送，远大于漏启）。
        # 2026-10-24 反面教训：曾试图"校验该 pid 是不是调度器"，但 PowerShell 查询
        # 失败返回空时会误删**活的** pid 文件并继续启动 → 15 秒内派生出 3 个实例。
        if pid != os.getpid() and _mgr.pid_alive(pid):
            print(f"调度器已在运行（PID {pid}），本实例退出。")
            return 0
        pf.unlink(missing_ok=True)
    pf.parent.mkdir(parents=True, exist_ok=True)
    pf.write_text(str(os.getpid()))
    # 微信会话激活轮询：后台 getupdates 长轮询捕获 context_token，
    # 让主动推送能真正投递（仅扫码拿不到 context_token）。
    _wx_stop = threading.Event()
    _wx_thread = None
    try:
        from aiq.notify.weixin_channel import WeixinChannel
        ch = WeixinChannel()
        _wx_thread = threading.Thread(target=ch.poll_forever, args=(_wx_stop,),
                                      name="weixin-poll", daemon=True)
        _wx_thread.start()
        print("微信会话轮询已启动（收到消息后自动缓存 context_token）")
    except Exception as e:  # noqa: BLE001
        print(f"[警告] 微信会话轮询未启动: {e}")
    try:
        # P：主线程驱动调度（冻结 exe 中 APScheduler 后台线程不可靠，实测不触发）
        from aiq.scheduler.simple import SimpleScheduler, build_simple_jobs
        sched = SimpleScheduler(build_simple_jobs(cfg))
        sched.run_forever()
    finally:
        _wx_stop.set()
        if pf.exists() and pf.read_text().strip() == str(os.getpid()):
            pf.unlink(missing_ok=True)
    return 0


def cmd_train(args) -> int:
    from aiq.pipeline.train import run_training
    cfg = load_config()
    # P1-8（2026-10-25 审查，已复核·证实）：支持按轨训练，供调度器把重训
    # 子进程化后逐轨拉起（原先只能整进程内训两轨，撞 Guard2 的 2560MB 击杀线）。
    _pf = getattr(args, "profile", None)
    _boards = None
    if getattr(args, "boards", None):
        _boards = [b.strip() for b in str(args.boards).split(",") if b.strip()]
    else:
        # 2026-10-26 复核（第 2 轮）：**训练范围必须单一来源**。
        # server_grid.py 已按 ml.train_boards 决定训练板块，而 CLI 入口此前
        # 只看 --boards（不给就全 A 股），批量脚本 server_train_v2.sh 走 CLI →
        # 两个入口口径不一致。现在 CLI 也读 ml.train_boards：
        #   为空 = 全 A 股（boards=None）；非空 = 按它限制。
        _tb = (cfg.get("ml", {}) or {}).get("train_boards") or []
        _boards = [str(b) for b in _tb] or None
    v = run_training(cfg, start=args.start, end=args.end,
                     profile=_pf, boards=_boards)
    print(f"训练完成 model_version={v}")
    return 0


def cmd_backtest(args) -> int:
    from aiq.pipeline.backtest import run_offline_backtest
    cfg = load_config()
    if getattr(args, "scan", False):
        # P（2026-08-12 4C）：扫描进 cli（原 D:/ai-quant-data/scan_strategy.py）
        import json
        from aiq.data.sqlite_store import SqliteStore
        from pathlib import Path
        from aiq.backtest.scan import scan_strategy
        store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
        results = scan_strategy(store, cfg)
        print(json.dumps(results, ensure_ascii=False, indent=1))
        return 0
    _pinned_path = None
    if getattr(args, "only_model", None):
        # 注意：cmd_backtest 内其它分支有局部 "from pathlib import Path"，
        # 这会让 Path 在整个函数里成为局部名——这里不能直接用模块级 Path，
        # 否则未执行 scan 分支时触发 UnboundLocalError（2026-10-28 实测）。
        from pathlib import Path as _PinPath
        from aiq.pipeline.backtest import resolve_pinned_model
        _pinned_path = resolve_pinned_model(cfg, str(args.only_model))
        print(f"单模型回测模式：{_PinPath(_pinned_path).name}")
    result = run_offline_backtest(cfg, model_path=_pinned_path,
                                  start=args.start, end=args.end,
                                  top_k=args.top_k, min_score=args.min_score,
                                   allow_future_trained=args.allow_future_trained)
    # 2026-10-28：@exclusive("backtest") 撞锁时 run_offline_backtest 返回的是字符串
    # （"已有回测在运行，跳过"），旧实现直接 result.metrics → AttributeError，
    # 让"被跳过"看起来像崩溃（服务器批量跑时全是 rc=1）。这里显式识别并告知。
    if not hasattr(result, "metrics"):
        print(f"回测未执行：{result}")
        return 0
    print("回测完成：")
    for k, v in result.metrics.items():
        print(f"  {k}: {v}")
    return 0


def cmd_paper(_args) -> int:
    from aiq.data.sqlite_store import SqliteStore
    from aiq.paper.account import PaperAccount
    from aiq.profiles import profile_names
    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])

    def _show(profile: str | None) -> None:
        paper = (PaperAccount(store, cfg, profile=profile) if profile
                 else PaperAccount(store, cfg))
        # 仅查看，不写权益历史（mark_to_market 会插入 paper_equity 空行）
        cash = paper.broker.cash
        mv = paper.broker.market_value({})   # 无实时价时按成本估值
        tag = f"[{profile}] " if profile else ""
        print(f"{tag}现金 {cash:,.0f} 市值(按成本) {mv:,.0f} "
              f"总资产 {cash + mv:,.0f}")
        for sym, p in paper.broker.positions.items():
            print(f"  {sym} {p.qty}股 成本{p.avg_cost:.2f}")

    # P0（2026-10-24）：自 2026-10-22 板块双轨后，旧实现恒用 profile="legacy"
    # 构造账户 → 读不到任何一轨的真实账本，`aiq paper` 一直显示一个**虚构的**
    # legacy 账户（base config 的 100 万初始资金、零持仓）。
    # 现在按轨逐个显示；无 profiles 配置时回退单账户行为。
    names = list(profile_names(cfg) or [])
    if not names:
        _show(None)
        return 0
    for pf in names:
        _show(pf)
    return 0


def cmd_fetch(_args) -> int:
    from aiq.scheduler.jobs import daily_update
    daily_update()
    print("数据更新完成")
    return 0


def cmd_probe(_args) -> int:
    from scripts.check_connectivity import main as probe_main
    return probe_main()


def cmd_push(args) -> int:
    if not args.yes:
        print("[提示] 将向微信发送一条真实消息。确认请加 --yes")
        return 1
    from aiq.common.timezone import now
    from aiq.notify.weixin_channel import WeixinChannel
    r = WeixinChannel().push("AI量化测试", f"测试消息 @ {now().isoformat()}")
    print(r)
    return 0 if r.ok else 1


def cmd_pause(_args) -> int:
    from aiq.pipeline.auto import set_paused
    from aiq.data.sqlite_store import SqliteStore
    from pathlib import Path
    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    set_paused(store, _args.paused)
    print("已暂停" if _args.paused else "已恢复")
    return 0


def cmd_reset_paper(args) -> int:
    """重置模拟盘（清空账户/持仓/成交/权益历史），重新从初始资金开始。"""
    if not args.yes:
        print("[提示] 将清空模拟盘全部记录并重新从初始资金开始。确认请加 --yes")
        return 1
    from aiq.data.sqlite_store import SqliteStore
    from pathlib import Path
    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    with store.transaction():
        for t in ("paper_trade", "paper_position", "paper_equity", "paper_account"):
            store.execute(f"DELETE FROM {t}")
        # P0（2026-10-24）：分轨后键名是 `paper_last_settle:<profile>`，
        # 只删裸键会留下各轨的旧结算日 → 重置后 settle() 因"同一日"直接跳过，
        # T+1 可卖数量语义变成脏状态。用 LIKE 覆盖全部变体。
        store.execute("DELETE FROM app_state WHERE k LIKE 'paper_last_settle%'")
        store.execute("DELETE FROM app_state WHERE k LIKE 'circuit_breaker_date%'")
    print("模拟盘已重置（初始资金 "
          f"{float(cfg['paper']['initial_capital']):,.0f} 元），下个交易日正式启动")
    return 0


def cmd_status(_args) -> int:
    from aiq.pipeline.auto import is_paused, should_retrain
    from aiq.data.sqlite_store import SqliteStore
    from pathlib import Path
    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    print("暂停状态:", "暂停中" if is_paused(store) else "运行中")
    m = store.latest_model("lgb")
    print("最新模型:", m["model_version"] if m else "无", m["trained_at"] if m else "")
    try:
        need, reason = should_retrain(store, cfg)
        print("自训练检查:", "需要重训 - " + reason if need else "正常 - " + reason)
    except Exception as e:  # noqa: BLE001
        print("自训练检查: 失败", e)
    return 0


def cmd_login(args) -> int:
    from pathlib import Path
    from aiq.config import load_config
    from aiq.notify.weixin_login import login
    cfg = load_config()
    qr_path = Path(cfg["paths"]["data_dir"]) / "weixin_qrcode.png"
    cred = login(qr_save_path=qr_path)
    print("登录成功:", {k: (v[:12] + "..." if isinstance(v, str) and len(v) > 12 else v)
                        for k, v in cred.items()})
    return 0


def cmd_events(_args) -> int:
    """手动更新事件数据（业绩预告/解禁/减持，P2-4.6）。"""
    from aiq.data.events import update_events
    from aiq.data.sqlite_store import SqliteStore
    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM instrument WHERE status='active' LIMIT 200")]
    out = update_events(store, symbols)
    print(f"事件数据更新完成: {out}")
    return 0


def cmd_orders(args) -> int:
    """导出当日推荐为券商标准委托单 CSV（P1-4.4 半自动执行）。"""
    import csv
    from pathlib import Path
    from aiq.data.sqlite_store import SqliteStore
    cfg = load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    from aiq.common.timezone import now as _now
    d = args.date or _now().strftime("%Y-%m-%d")
    # P（审计 PaperOrders F12/F13）：不再按 pushed_flag=1 过滤——推送失败/未推送
    # 的推荐同样是实盘执行过的（实测 08-04 成交 5 笔中 4 笔推送失败被过滤掉）；
    # 数量列改为可执行口径（买入=目标-已有持仓的差额，卖出=当前持仓清仓）。
    rows = store.query(
        "SELECT cycle_id, ts, symbol, action, ref_price, target_qty, confidence "
        "FROM recommendation WHERE substr(ts,1,10)=? "
        "ORDER BY ts", (d,))
    if not rows:
        print(f"{d or '今日'}无推荐记录，无可导出订单")
        return 0
    holds = {r["symbol"]: int(r["qty"])
             for r in store.query("SELECT symbol, qty FROM paper_position")}
    out_path = Path(cfg["paths"]["data_dir"]) / "orders" / f"orders_{d}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["代码", "名称", "方向", "参考价", "可执行数量", "置信度", "建议说明"])
        names = {r["symbol"]: r["name"] for r in
                 store.query("SELECT symbol, name FROM instrument")}
        for r in rows:
            if r["action"] == "sell":
                qty = holds.get(r["symbol"], 0)          # 清仓=当前持仓
            else:
                qty = max(0, int(r["target_qty"] or 0) - holds.get(r["symbol"], 0))  # 差额
            w.writerow([r["symbol"], names.get(r["symbol"], ""),
                        "买入" if r["action"] == "buy" else "卖出",
                        r["ref_price"] or "", qty,
                        f"{r['confidence'] or 0:.2f}", ""])
    print(f"已导出 {len(rows)} 条委托单：{out_path}")
    print("数量=可执行口径（买入为差额、卖出为清仓），下单前请人工核对。")
    return 0


def cmd_replay(args) -> int:
    """全链路回放回测（P0-2）：决策路径=实盘（ML+新闻+智能体+风险规则）。

    C7（2026-10-27 审计）：新增 --profile。旧实现不透传 profile → 双轨下模型时间线
    混合两轨模型、仓位/风控用基础段（而非该轨覆盖），回放结果不代表任何一轨。
    """
    from aiq.pipeline.replay import run_replay_backtest
    result = run_replay_backtest(start=args.start, end=args.end, top_k=args.top_k,
                                 profile=args.profile)
    # P（2026-08-16）：任务锁占用时返回 skipped_busy_* 字符串——原直接取
    # .metrics 抛 AttributeError（CLI 崩溃而非友好提示）
    if isinstance(result, str):
        print(result)
        return 1
    m = result.metrics
    print(f"回放完成 {result.run_id}：总收益 {m.get('total_return', 0):.2%} "
          f"年化 {m.get('annual_return', 0):.2%} 夏普 {m.get('sharpe', 0):.2f} "
          f"回撤 {m.get('max_drawdown', 0):.2%} 交易 {m.get('n_trades', 0)} 笔")
    return 0


def main(argv: list[str] | None = None) -> int:
    # 冻结 exe 里 stdout 默认 GBK：统一 UTF-8，保证日志文件/面板读取不乱码
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    parser = argparse.ArgumentParser(prog="aiq", description="AI 量化交易工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="初始化数据库与成分股")
    p_cycle = sub.add_parser("cycle", help="跑一个 30 分钟周期")
    p_cycle.add_argument("--dry-run", action="store_true", help="不推送/不模拟成交")
    p_cycle.add_argument("--force", action="store_true", help="忽略主周期时段校验（手动测试用）")
    p_cycle.add_argument("--date", default=None, help="指定运行时间（如 '2026-07-31 10:05'，测试用）")
    p_run = sub.add_parser("run", help="启动调度器（前台）")
    p_train = sub.add_parser("train", help="训练 LightGBM")
    p_train.add_argument("--start", default=None)
    p_train.add_argument("--end", default=None)
    p_train.add_argument("--profile", default=None,
                         help="只训该轨（star/main）；空=全部分轨（P1-8）")
    p_train.add_argument("--boards", default=None,
                         help="逗号分隔的板块前缀，如 688,689（P1-8）")
    p_bt = sub.add_parser("backtest", help="离线回测")
    p_bt.add_argument("--start", default=None)
    p_bt.add_argument("--end", default=None)
    p_bt.add_argument("--top-k", type=int, default=5)
    p_bt.add_argument("--allow-future-trained", action="store_true",
                      help="研究评估模式：忽略 trained_at，仅要求 train_end_date 在决策日之前")
    p_bt.add_argument("--min-score", type=float, default=None)
    p_bt.add_argument("--only-model", default=None,
                      metavar="VERSION_OR_PATH",
                      help="单模型回测：整个窗口只用这一只模型（model_version 或 .joblib 路径），"
                           "不受注册表 status/其它模型影响——模型性能对比专用")
    p_bt.add_argument("--scan", action="store_true", help="策略参数扫描（牛熊仓位×加权幂次，整年 OOS）")
    p_replay = sub.add_parser("replay", help="全链路回放回测（决策路径=实盘）")
    p_replay.add_argument("--start", default=None)
    p_replay.add_argument("--end", default=None)
    p_replay.add_argument("--top-k", type=int, default=5)
    # C7（2026-10-27 审计）：按轨回放。不传 --profile 时沿用基础段（旧行为）。
    p_replay.add_argument("--profile", default=None,
                          help="按轨回放（star/main）；空=基础段单轨（旧行为）")
    p_orders = sub.add_parser("orders", help="导出当日推荐为委托单 CSV")
    p_orders.add_argument("--date", default=None, help="YYYY-MM-DD（默认今日）")
    p_events = sub.add_parser("events", help="手动更新事件数据（预告/解禁/减持）")
    p_paper = sub.add_parser("paper", help="查看模拟盘")
    p_reset = sub.add_parser("reset-paper", help="重置模拟盘（清空记录，重新从初始资金开始）")
    p_reset.add_argument("--yes", action="store_true", help="确认重置")
    p_fetch = sub.add_parser("fetch", help="盘后数据更新")
    p_probe = sub.add_parser("probe", help="网络/数据源连通性探测")
    p_push = sub.add_parser("push", help="微信测试推送")
    p_push.add_argument("--yes", action="store_true")
    p_login = sub.add_parser("login", help="微信 iLink 扫码登录")
    p_pause = sub.add_parser("pause", help="暂停程序（调度器跳过周期）")
    p_pause.add_argument("--paused", action="store_true", default=True, help="暂停")
    p_resume = sub.add_parser("resume", help="恢复程序")
    p_resume.add_argument("--paused", action="store_true", default=False, help=argparse.SUPPRESS)
    p_status = sub.add_parser("status", help="查看状态（暂停/模型/自训练）")

    args = parser.parse_args(argv)
    cfg = load_config()
    _setup_logging(cfg)
    handler = {
        "init": cmd_init, "cycle": cmd_cycle, "run": cmd_run, "train": cmd_train,
        "backtest": cmd_backtest, "replay": cmd_replay, "orders": cmd_orders,
        "events": cmd_events,
        "paper": cmd_paper, "reset-paper": cmd_reset_paper,
        "fetch": cmd_fetch,
        "probe": cmd_probe, "push": cmd_push, "login": cmd_login,
        "pause": cmd_pause, "resume": cmd_pause, "status": cmd_status,
    }[args.cmd]
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
