"""离线回测：历史特征 → 模型打分 → 事件驱动回测 → 落库。"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from aiq.common.timezone import now
from aiq.common.task_lock import exclusive
from aiq.config import load_config
from aiq.data.sqlite_store import SqliteStore

from aiq.ml import lgb_model, registry


logger = logging.getLogger(__name__)


def _load_bars(store: SqliteStore, symbols: list[str], dv: str,
               start: str, end: str, min_bars: int = 100) -> dict[str, pd.DataFrame]:
    """批量加载日线。min_bars：窗口内最少 bar 数（特征 MIN_BARS=65；
    短窗口回测用 65，训练用 100）。"""
    out = {}
    for sym in symbols:
        rows = store.load_bars(sym, dv, start=start, end=end)
        if len(rows) < min_bars:
            continue
        df = pd.DataFrame(rows)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        out[sym] = df
    return out


def _live_signals_cfg(cfg: dict) -> dict:
    """实盘 main 轨的 signals 配置（顶层 signals + profiles.main.signals 覆盖）。

    2026-10-28（口径缺口 ②）：离线回测 list 信号不读 position_frac，需要拿实盘
    真实仓位口径来换算敞口系数（见 apply_live_sizing）。
    """
    sig = dict((cfg.get("signals") or {}))
    prof = ((cfg.get("profiles") or {}).get("main") or {}).get("signals") or {}
    for k, v in prof.items():
        if k != "regime":
            sig[k] = v
    return sig


def _apply_live_sizing(cfg: dict, top_k: int | None) -> dict:
    """backtest.apply_live_sizing=true 时，把实盘敞口折算成 list 信号缩放系数。

    生产 main 轨：每只 position_frac=0.05、K=10 → 名义敞口 ~50%；
    离线 list 信号默认按 top-k 评分加权满仓 → 回测收益/回撤被放大。
    这里算出 min(1, position_frac × top_k) 放进 cfg["backtest"]["list_signal_exposure"]，
    由引擎缩放目标权重（现金保留）。
    """
    _bt = cfg.get("backtest") or {}
    if not bool(_bt.get("apply_live_sizing", False)):
        return cfg
    sig = _live_signals_cfg(cfg)
    k = int(top_k or sig.get("top_k_recommend") or 5)
    pf = float(sig.get("position_frac") or 0.05)
    expo = max(0.0, min(1.0, pf * max(1, k)))
    mf = float(sig.get("max_frac") or 0.08)
    logger.info("回测仓位口径对齐：position_frac=%.3f × top_k=%d → 敞口系数 %.2f"
                "（剩余 %.0f%% 现金，单只上限 %.2f）",
                pf, k, expo, (1 - expo) * 100, mf)
    return {**cfg, "backtest": {**_bt, "list_signal_exposure": expo,
                                "list_max_position": mf}}


def _regime_split_stats(dates, equity, seg, effective_start: str | None = None) -> dict:
    """牛熊分段统计（真实分段收益）。

    2026-10-28 修复（codex 指出的 Bull -7.27% / Bear 等于总收益 异常）：
    旧实现 = {regime: 该 regime 首个净值 / 最后一个净值 - 1}，两个错：
    ① 用的是**该 regime 出现日的首末净值**，中间夹着别的 regime 的涨跌 → 既不是
       分段收益也不是日收益加总（实测 bull 171 + bear 115 + neutral 19 = 305 天，
       远超 effective_days=170：把预热期也算进去了）；
    ② 未限制有效窗口（首个成交日之后）。
    现改为：按日收益链式复合（Π(1+r)），只统计 effective_start 之后的日期。
    """
    _es = str(effective_start or dates[0])[:10] if dates else ''
    _idx0 = None
    for i, d in enumerate(dates):
        if str(d)[:10] >= _es:
            _idx0 = i
            break
    if _idx0 is None:
        return {}
    out: dict[str, dict] = {}
    for i in range(max(_idx0, 1), len(dates)):
        d = str(dates[i])
        r = seg.get(d)
        if r is None:
            continue
        e0 = float(equity[i - 1])
        e1 = float(equity[i])
        if e0 <= 0 or not np.isfinite(e0) or not np.isfinite(e1):
            continue
        slot = out.setdefault(r, {'days': 0, 'growth': 1.0})
        slot['days'] += 1
        slot['growth'] *= e1 / e0
    return {r: {'days': int(v['days']), 'ret': float(v['growth'] - 1.0)}
            for r, v in out.items() if v['days'] >= 1}


def _bt_boards(cfg: dict) -> list[str] | None:
    """回测股票池的板块前缀（与实盘 universe.boards 同源）。

    2026-10-28 口径事故：_run_offline_backtest_impl 调 prepare_bt_data 时**没传
    boards** → 加载全部 active 股票（创业板 300/301、科创板 688/689、北交所…），
    这些票在实盘 universe.boards（主板 8 前缀）之外、根本买不了，却在回测里
    被正常打分/交易。实测 133140 的 170 天回测：非主板交易亏损约 −63k，占总亏损
    （−127k）近一半；300413/300979 两只就贡献 −67k。回测数字因此不能当实盘代理。
    修复：与 replay 路径一致，把 universe.boards 传给 prepare_bt_data。
    """
    boards = [str(b) for b in ((cfg.get("universe") or {}).get("boards") or [])]
    return boards or None


def resolve_pinned_model(cfg: dict, value: str) -> str:
    """把 --only-model 的取值（model_version 或 .joblib 路径）解析成文件路径。

    2026-10-28：用户要求"用回测看单模型性能"。旧 CLI 没有这个入口，导致
    只能靠"改 status / 改名 / 删注册表行"折腾（回测其实用
    models_timeline(include_retired=True)，status 和名字都不影响它）。
    本函数给出一条显式、可复现的单模型回测路径。
    """
    from pathlib import Path as _Path

    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml import registry as _reg

    raw = str(value or "").strip()
    if not raw:
        raise ValueError("--only-model 不能为空")
    if raw.lower().endswith(".joblib"):
        if not _Path(raw).exists():
            raise FileNotFoundError(f"模型文件不存在: {raw}")
        return raw
    store = SqliteStore(_Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    row = store.query_one(
        "SELECT model_version, path FROM model_registry WHERE model_version=?",
        (raw,))
    if not row:
        raise LookupError(
            f"注册表里没有模型 {raw}（可用 model_version，或直接给 .joblib 路径）")
    p = _reg.resolve_model_path(row["path"], cfg["paths"]["data_dir"])
    if not p or not _Path(str(p)).exists():
        raise FileNotFoundError(f"模型 {raw} 的文件不存在：{p}")
    return str(p)


def run_offline_backtest(cfg: dict | None = None, model_path: str | None = None,
                         start: str | None = None, end: str | None = None,
                         top_k: int = 5, min_score: float | None = None,
                          allow_future_trained: bool = False):
    return _run_offline_backtest_impl(cfg, model_path, start, end, top_k, min_score,
                                      allow_future_trained)


@exclusive("backtest")
def _run_offline_backtest_impl(cfg, model_path, start, end, top_k, min_score,
                               allow_future_trained=False):
    from aiq.backtest.engine import run_backtest as bt_engine

    from aiq.pipeline.progress import write_progress as _wp
    cfg = cfg or load_config()
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    # 审计 t1 A7（2026-10-27）：基准**代码撞车防护**——config 里 benchmark 只是一个
    # 字符串，历史上配过 000688（实为国城矿业个股），当前生产库中 000905（厦门港务）
    # /000852（石化机械）也是个股，而 000300 是唯一真指数且不在 instrument 表。
    # 不校验的话回测会静默拿个股 K 线当"指数基准"→ 基准收益/超额/牛熊分段全失真。
    # resolve_benchmark 命中个股/无行情时 logger.error 并回退 000300（不静默）。
    from aiq.data.index_guard import resolve_benchmark
    _bench_cfg = str(cfg.get("backtest", {}).get("benchmark", "000300"))
    bench_sym, _bench_reason = resolve_benchmark(store, _bench_cfg)
    if _bench_reason:
        logger.error("回测基准 %s 校验未通过：%s（本次回测改用 %s）",
                     _bench_cfg, _bench_reason, bench_sym)
    end = end or now().strftime("%Y-%m-%d")
    start = start or (pd.Timestamp(end) - pd.Timedelta(days=365 * 2 + 30)).strftime("%Y-%m-%d")

    def prog(phase: str, pct: int, msg: str, status: str = "running", error: str | None = None):
        _wp(cfg, "backtest", phase, pct, msg, status=status, error=error)

    prog("准备", 5, f"回测窗口 {start} ~ {end}")
    # P（重写）：数据准备单点（backtest/replay 共享 bt_data.prepare_bt_data）——
    # 含 benchmark 注入（000300）、指数相对收益列、市场状态列的完整一致性。
    from aiq.pipeline.bt_data import prepare_bt_data
    # 2026-10-28：回测必须与实盘同一个股票池（boards 过滤），否则会交易
    # 生产买不了的创业板/科创板/北交所标的（口径事故，见 _bt_boards 文档）。
    _bt_boards_used = _bt_boards(cfg)
    if _bt_boards_used:
        logger.info("回测股票池板块过滤：%s（universe.boards）",
                    ",".join(_bt_boards_used))
    prep = prepare_bt_data(store, cfg, start, end, dv, tag="bt", prog=prog,
                           boards=_bt_boards_used)
    bars_by_symbol = prep["bars_by_symbol"]
    features = prep["features"]



    walk_forward = bool(cfg.get("backtest", {}).get("walk_forward", True))
    timeline: list[dict] = []
    if walk_forward and model_path is None:
        # P0-1 走前回放：每个决策日用当时已训练完成的模型（防样本内偏差）
        # P0-5（2026-10-22）：含退役模型——回放需要历史各代模型，否则退化为
        # "用最新一代模型回放全历史"（前视偏差）。
        models = store.models_timeline("lgb", include_retired=True)
        if not models:
            raise RuntimeError("无可用模型，请先训练")
        from aiq.ml.walk_forward import predict_walk_forward
        features, timeline = predict_walk_forward(
            models, store, features, int(cfg["ml"]["label_h"]),
            cfg["paths"]["data_dir"], allow_future_trained=allow_future_trained)
        prog("预测", 50, f"Walk-forward 预测完成（{len(timeline)} 段模型时间线）")
    else:
        if model_path is None:
            m = store.latest_model("lgb")
            if not m:
                raise RuntimeError("无可用模型，请先训练")
            model_path = registry.resolve_model_path(m["path"], cfg["paths"]["data_dir"])
        scores = lgb_model.predict(model_path, features)
        features = features.copy()
        features["score"] = scores
        # 2026-10-28：单模型（pin）回测——整个窗口只用这一只模型，
        # 供"模型性能对比"使用（窗口起点见 effective_start/metrics）。
        logger.info("回测单模型模式（--only-model）：%s", Path(str(model_path)).name)
        result_pinned = Path(str(model_path)).name
        prog("预测", 50, f"模型预测完成（单模型模式：{result_pinned}）")

    # signals: date -> [(symbol, score)]（向量化分组，P3-8）
    signals: dict[str, list[tuple[str, float]]] = {}
    for d, g in features.groupby("date", sort=True):
        signals[str(d)] = list(zip(g["symbol"], g["score"].astype(float)))


    prog("回测", 70, "回测引擎撮合中（逐日回放）")
    # 2026-10-28（口径缺口 ②）：list 信号默认满仓；开启 apply_live_sizing 后按实盘
    # position_frac×top_k 缩放敞口（剩余现金），使离线回测与实盘仓位口径一致。
    cfg = _apply_live_sizing(cfg, top_k)
    result = bt_engine(cfg=cfg, signals=signals, bars_lookup=bars_by_symbol,
                       # 审计 t1 A7：用校验后的 bench_sym（撞码个股已回退 000300）
                       benchmark=bars_by_symbol.get(bench_sym),
                       top_k=top_k, min_score=min_score, run_id=registry.gen_run_id())
    # P：0 信号路径——引擎提前返回空指标；基准收益/牛熊分段仍要报告
    # （"空仓躲过熊市 X%、踏空牛市 Y%"对照，供用户判断模型覆盖率之外的行情背景）
    if not result.metrics:
        # 审计 t1 A7：空信号路径同样用校验后的基准（原硬编码 000300 不感知配置）
        b0 = bars_by_symbol.get(bench_sym)
        if b0 is not None and len(b0) >= 2:
            w = b0.copy()
            w["trade_date"] = w["trade_date"].astype(str)
            w = w[(w["trade_date"] >= start) & (w["trade_date"] <= end)]
            if len(w) >= 2:
                wc = w["close"].astype(float)
                result.metrics["benchmark_return"] = float(wc.iloc[-1] / wc.iloc[0] - 1)
                result.metrics["n_days_window"] = int(len(w))
                result.benchmark_curve = wc.tolist()
                result.dates = w["trade_date"].tolist()
    prog("落库", 90, "回测结果落库")

    run_id = result.run_id
    curve = {"dates": [str(d) for d in result.dates],
             "equity": [float(v) for v in result.equity_curve],
             "bench": [float(v) for v in (result.benchmark_curve or [])]}
    # P：牛熊分段评估——按沪深300 vs MA20 把净值曲线分段（牛市段/熊市段各自收益），
    # 避免"熊市段难看、牛市段虚高"混在一起误导（6-7 月高波动熊市背景）
    try:
        # 审计 t1 A7：牛熊分段也以校验后的基准为参照（原硬编码 000300）
        idx = bars_by_symbol.get(bench_sym)
        if idx is not None and len(idx) >= 21:
            ic = idx.copy()
            ic["trade_date"] = ic["trade_date"].astype(str)
            ic = ic.set_index("trade_date")["close"].astype(float)
            ma20 = ic.rolling(20).mean()
            seg: dict[str, str] = {}
            cur = None
            for d in result.dates:
                if d in ic.index and not np.isnan(ma20[d]):
                    cur = "bull" if ic[d] > ma20[d] else "bear"
                seg[d] = cur or "neutral"
            # 2026-10-28：改为链式日收益 + 只统计有效窗口（旧实现把预热期计入、
            # 且用 regime 首末净值近似分段收益 → 天数超 effective_days、分段收益失真）。
            _eff_start = (result.metrics or {}).get("effective_start") or start
            regime_split = _regime_split_stats(result.dates, result.equity_curve, seg,
                                              _eff_start)
            # P：0 信号路径（空仓）——用基准指数分段报告牛/熊市指数表现
            # （"空仓躲过熊市 X%、踏空牛市 Y%"对照，keys 用 bench_ 前缀区分）
            if not regime_split:
                # 审计 t1 A7：空仓分支的基准分段同样用校验后的 bench_sym
                b0 = bars_by_symbol.get(bench_sym)
                if b0 is not None and len(b0) >= 12:
                    bb = b0.copy()
                    bb["trade_date"] = bb["trade_date"].astype(str)
                    bb = bb[(bb["trade_date"] >= start) & (bb["trade_date"] <= end)]
                    if len(bb) >= 4:
                        bc = bb["close"].astype(float)
                        # 短窗口用 MA10 分段（MA20 在 <20 日窗口全 NaN）
                        bma = bc.rolling(min(10, max(2, len(bc) // 2))).mean()
                        # 2026-10-28：同 _regime_split_stats——链式日收益而非首末净值
                        _bseg: dict[str, str] = {}
                        for d, c, ma in zip(bb["trade_date"], bc, bma):
                            if np.isnan(ma):
                                continue
                            _bseg[str(d)] = "bull" if c > ma else "bear"
                        _bd = [str(x) for x in bb["trade_date"]]
                        _bp = [float(x) for x in bc]
                        for r, v in _regime_split_stats(_bd, _bp, _bseg).items():
                            regime_split[f"bench_{r}"] = v
            if regime_split:
                result.metrics["regime_split"] = regime_split
                logger.info("回测 regime 分段: %s", regime_split)
    except Exception as e:  # noqa: BLE001
        logger.warning("regime 分段统计失败（不影响回测）: %s", e)
    # 2026-10-28：把"是否单模型/用的哪只模型"写进结果，避免事后分不清
    # "轮换组合成绩"与"单模型成绩"（今天两套回测结果的混乱就是这么来的）。
    result.metrics["pinned_model"] = (
        Path(str(model_path)).name if model_path else None)
    result.metrics["prediction_mode"] = "single_model" if model_path else "walk_forward"
    meta = {"walk_forward": walk_forward, "timeline": timeline,
            "pinned_model": result.metrics.get("pinned_model"),
            "prediction_mode": result.metrics.get("prediction_mode"),
            # P（审计 D P1-5）：曲线含 200 日 warmup 平盘段——指标已按首个成交日
            # 剔除，这里落库口径信息，便于事后区分"标称窗口"与"有效窗口"。
            "warmup_days": getattr(result, "warmup_days", 0),
            "effective_start": result.metrics.get("effective_start"),
            "effective_days": result.metrics.get("effective_days")}
    store.insert_backtest_run({
        "run_id": run_id, "config_json": json.dumps(cfg, ensure_ascii=False),
        "data_version": dv, "feature_version": "bt",
        "model_version": json.dumps(meta, ensure_ascii=False),
        "start": start, "end": end, "metrics_json": json.dumps(result.metrics, ensure_ascii=False),
        "curve_json": json.dumps(curve, ensure_ascii=False),
        "status": "done"})
    store.insert_backtest_trades(run_id, result.trades)
    prog("完成", 100, f"回测完成：{len(result.trades)} 笔成交", status="done")
    return result
