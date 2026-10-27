"""共享决策链：AggregateStage 与回放回测的单一来源（2026-08-09 同构重构）。

从 aiq/pipeline/stages.py AggregateStage.run 原样搬移（行为逐行一致）：
regime 检测 → 动量加成 → combine → 24h 冷却 → 弱市超跌过滤 → 趋势过滤 →
利空硬过滤 → LLM 高确信否决 → bear 空仓门 → 科创板上限。
不包含：apply_risk_rules/enforce_portfolio_caps（实盘在 stages 调用，
回测由 backtest.engine 的风控卖出钩子替代）、信号落库、成交执行。
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from aiq.signals.aggregator import combine
from aiq.signals.regime import detect_regime, regime_params, save_regime

logger = logging.getLogger(__name__)

# C11（2026-10-27 审计）：信号层**死配置**清单——否决制重构后这些键不再被任何
# 决策代码消费（见 aggregator.combine 的"死参数清理"）。load_config() 会用
# pydantic 默认值把键填满，无法从 cfg 区分"用户显式写了"还是默认值，因此这里
# 直接读原始 config.yaml（含 profiles.<track>.signals）逐个告警，避免"改了
# buy_threshold/sell_threshold 却毫无效果"的误判。**不删键**（向后兼容）。
_DEPRECATED_SIGNAL_KEYS = (
    "buy_threshold", "sell_threshold", "sell_ml_threshold", "sell_ml_raw_threshold",
    "raw_threshold_quantile", "dynamic_threshold", "buy_top_quantile",
    "sell_bottom_quantile", "rl_mode", "news_clamp",
)
_deprecation_checked = False


def warn_deprecated_signal_keys(config_path=None) -> list[str]:
    """扫描原始 YAML 的 signals 段，对**显式出现**的死键逐个 WARNING（每进程一次）。

    config_path: 测试/诊断可指定其它 yaml；None 用 aiq.config.CONFIG_PATH。
    返回命中列表（形如 "signals.buy_threshold"），便于单测断言。
    """
    global _deprecation_checked
    if _deprecation_checked and config_path is None:
        return []
    hits: list[str] = []
    try:
        import yaml

        from aiq.config import CONFIG_PATH
        path = Path(config_path) if config_path is not None else Path(CONFIG_PATH)
        if not path.is_file():
            return hits
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        sections: list[tuple[str, dict]] = [
            ("signals", raw.get("signals") or {})]
        for name, spec in (raw.get("profiles") or {}).items():
            if isinstance(spec, dict):
                sections.append((f"profiles.{name}.signals",
                                 spec.get("signals") or {}))
        for where, sec in sections:
            if not isinstance(sec, dict):
                continue
            for key in _DEPRECATED_SIGNAL_KEYS:
                if key in sec:
                    hits.append(f"{where}.{key}")
                    logger.warning(
                        "配置：%s.%s 是**已废弃的死配置**（否决制后没有任何消费点，"
                        "改它不会影响买卖）——见 audit C11；如确认无用请从 yaml 删除",
                        where, key)
        _deprecation_checked = True
    except Exception as e:  # noqa: BLE001
        logger.warning("死配置检查失败（跳过）: %s", e)
    return hits


def _board(sym: str) -> str:
    if sym.startswith(("688", "689")):
        return "688"
    if sym.startswith(("300", "301", "302")):
        return "300"
    return "main"


def _asof_upper(now) -> str:
    """决策时刻上界（T 分隔 ISO，与库内 ts/publish_time 存储格式一致）。

    P（2026-08-16 回放未来函数修复）：实盘 now 带具体时刻 → 用该时刻；
    回放 now 只有日期粒度 → 用当日 23:59:59（与回放新闻缓存"end 闭区间"
    的当日可见语义一致）。调用方的历史查询必须带此上界——回放历史日期时
    无上界会把"决策日之后直到今天"的记录拉进来（未来函数）。
    """
    t = pd.Timestamp(now)
    s = t.isoformat()
    if t == t.normalize():
        s = f"{t.date().isoformat()}T23:59:59"
    return s


def _selection_industry_map(store) -> dict[str, str] | None:
    """决策期行业映射（申万）：只读 instrument.industry，**绝不触发网络抓取**。

    直接用 SQL 而不是 `aiq.data.industry.load_industry_map`：后者在
    instrument.industry 为空时会去东财抓取落库（决策路径里做网络 IO =
    周期被拖慢/被墙时静默失效）。拿不到就返回 None（行业约束自动退化为
    旧行为），不阻断周期。
    """
    if store is None:
        return None
    try:
        rows = store.query(
            "SELECT symbol, industry FROM instrument "
            "WHERE industry IS NOT NULL AND industry != ''")
        if not rows:
            return None
        return {str(r["symbol"]).zfill(6): str(r["industry"]) for r in rows}
    except Exception as _e:  # noqa: BLE001
        logger.warning("行业映射加载失败（行业约束本次不生效）: %s", _e)
        return None


def _ret20_frame(features: pd.DataFrame | None) -> pd.DataFrame | None:
    """{industry: 20 日动量中位}——用当日 as-of 特征的 f_ret_20 汇总。

    f_ret_20 是特征层逐股 20 日收益（as-of 安全）；行业动量取行业内中位数，
    比均值抗个别暴涨股。样本 <3 只的行业不给值（不参与比较）。
    """
    if features is None or "f_ret_20" not in features.columns:
        return None
    try:
        f = features[["symbol", "f_ret_20"]].copy()
        f["symbol"] = f["symbol"].astype(str).str.zfill(6)
        f = f.dropna(subset=["f_ret_20"])
        if f.empty:
            return None
        return f
    except Exception as _e:  # noqa: BLE001
        logger.warning("行业动量特征整理失败: %s", _e)
        return None


def _industry_beta_gate(recs: list[dict], features: pd.DataFrame | None,
                        industry_map: dict[str, str] | None,
                        beta_cfg: dict, cycle_id: str = "") -> None:
    """行业贝塔闸门（**默认关闭**，2026-10-23 T4）：组合行业动量过弱 → 降仓。

    语义：把当前 buy 候选所在行业的 20 日动量中位（用当日 as-of f_ret_20 的
    行业内中位数）与"全行业动量中位"比较；若相对值 < `min_rel_momentum`
    （默认 -5%），按 `action` 处理：
      - "skip"     ：本批 buy 全部降级 hold（当日不建仓）
      - "downsize"：只保留 final_score 最高的 ceil(k/2) 只

    ⚠️ 实测结论（2026-07-30~09-15，prediction 31 个决策日）：该规则**方向是反的**。
    星轨"组合行业动量弱于市场"的日子，后续 top-4 毛 alpha 反而更高
    （+3.55% vs 强动量组 -0.10%），Spearman(相对行业动量, 当日 alpha) = -0.408
    (p=0.02)；主板 -0.265 (p=0.14)。机理：20 日行业动量在 20 日持有期上均值
    回复，追强/避弱都会砍掉反弹段。因此默认关闭；只有在"降仓"被证明能改善
    回撤（而非收益）时才建议在 bear/低宽度场景单独启用。
    见 research/_audit_E/t4_beta_timing.py。
    """
    if not recs or not industry_map or not beta_cfg.get("enabled", False):
        return
    f = _ret20_frame(features)
    if f is None:
        logger.info("行业贝塔闸门跳过：无 f_ret_20 特征")
        return
    f["industry"] = f["symbol"].map(industry_map)
    f = f.dropna(subset=["industry"])
    if f.empty:
        return
    per_ind = f.groupby("industry")["f_ret_20"].median()
    if len(per_ind) < 5:
        logger.info("行业贝塔闸门跳过：行业样本 %d < 5", len(per_ind))
        return
    mkt_med = float(per_ind.median())
    buys = [r for r in recs if r["action"] == "buy"]
    if not buys:
        return
    basket = per_ind.reindex([industry_map.get(str(r["symbol"]).zfill(6), "")
                              for r in buys]).dropna()
    if basket.empty:
        return
    rel = float(basket.median()) - mkt_med
    thr = float(beta_cfg.get("min_rel_momentum", -0.05))
    logger.info("[%s] 行业贝塔：组合行业中位动量 %+.2f%% vs 全行业 %+.2f%% "
                "→ 相对 %+.2f%%（阈值 %+.2f%%）", cycle_id,
                float(basket.median()) * 100, mkt_med * 100, rel * 100, thr * 100)
    if rel >= thr:
        return
    action = str(beta_cfg.get("action", "downsize") or "downsize")
    if action == "skip":
        for r in buys:
            r["action"] = "hold"
            r["is_candidate"] = False
            r["reasons"].append(
                f"行业贝塔闸门：组合行业中位动量 {rel:+.1%} 弱于市场 "
                f"{thr:+.1%}，本批空仓")
        return
    keep_n = max(1, (len(buys) + 1) // 2)
    buys.sort(key=lambda r: -float(r.get("final_score") or 0))
    for r in buys[keep_n:]:
        r["action"] = "hold"
        r["is_candidate"] = False
        r["reasons"].append(
            f"行业贝塔闸门：组合行业中位动量 {rel:+.1%} 弱于市场，降仓至 {keep_n} 只")



def _adaptive_trend_filter(recs: list[dict],
                           bars_map: dict[str, pd.DataFrame | None],
                           regime: str | None = None,
                           breadth: float | None = None,
                           breadth_threshold: float = 0.15,
                           trend_loose: bool = False,
                           mode: str | None = None) -> list[dict]:
    """买入趋势过滤：strict=close>MA20 且 MA20>MA60；loose=仅 close>MA20。

    "极端行情跳过"判据 = **市场宽度**（`breadth`，当日上涨家数占比，由
    build_decision_chain 算好传入）或 regime=bear：宽度 < breadth_threshold
    或熊市 → 模型信号优先，跳过过滤（防极端行情下只卖不买死锁）；
    否则**逐个候选**执行过滤。

    P0-4（2026-10-22 审计 D 口径修复）：原实现用 `bars_map` 算通过率，而
    `bars_map` 只含本批 buy 候选（≤ top_k = 5 只）——`pass_rate` 只能是
    0 / 0.2 / 0.4 / … 的离散小样本，阈值 0.15 实际等价于"通过率 == 0 时关闭
    过滤"。后果：**单只候选跌破 MA20 → pass_rate=0 → 整个过滤被跳过 → 该股
    照买**；5 只全跌破 → 5 只全买（越弱越不拦，生产 76% 的周期走到了这条
    跳过分枝）。现在不再用候选池算通过率：宽度是独立的全市场量，候选过滤
    本身对所有 buy 逐个执行（数据不足 <61 根的个股跳过，不误杀）。
    原地修改 recs 并返回。
    P（2026-08-26 用户拍板 loose 模式）：行业中性标签下高分股="行业内相对最强"，
    天然富含超卖反弹候选（跌破 MA20 的行业龙头）——双条件与中性模型结构性
    冲突导致系统性空仓（093522 实证 TOP5 全拦）。loose 只保留"不接深度下跌"
    底线（close>MA20），放开 MA20>MA60 强制。
    """
    # 2026-10-26 实证（scripts/trend_filter_ab.py + trend_filter_robust.py）：
    # 同一模型/同一面板/同一成本，只改过滤规则，Top-K 净 alpha（K=5，扣成本）：
    #   base(不过滤) +1.21% | loose -1.19% | strict -1.62% | cliff +1.74%
    # loose vs base 逐日配对 Δ=-2.40%/期、t_HAC=-4.22；且跨 K(3/5/10)、
    # 跨前后半段、跨牛/中性/熊 **全部一致更差**，69% 的交易日跑输。
    # 结论：loose（要求 close>MA20）把模型高分股（反转信号=超跌）系统性拦掉，
    # 与训练目标方向冲突。cliff（只挡跌破 MA250×75% 的腰斩股）在所有分段
    # 都不差于 base（熊市 +2.51% vs base +1.49%）。
    _mode = str(mode or ("loose" if trend_loose else "strict")).lower()
    if _mode in ("off", "none", "false"):
        return recs
    if _mode not in ("strict", "loose", "cliff"):
        _mode = "strict"
    buys = [r for r in recs if r["action"] == "buy"]
    if not buys:
        return recs
    if (regime or "") == "bear" or (breadth is not None
                                    and breadth < breadth_threshold):
        logger.info("趋势过滤跳过：regime=%s 市场宽度 %s < %.0f%%（极端行情防死锁）",
                    regime or "", f"{breadth:.0%}" if breadth is not None else "?",
                    breadth_threshold * 100)
        return recs
    for r in buys:
        b = bars_map.get(r["symbol"])
        if b is None or len(b) < 61:
            continue
        c = b["close"].astype(float)
        last = float(c.iloc[-1])
        ma20 = float(c.rolling(20).mean().iloc[-1])
        ma60 = float(c.rolling(60).mean().iloc[-1])
        if _mode == "cliff":
            # 只挡腰斩股：跌破 250 日均线的 75%。不足 250 根 → 数据不足按"不拦"
            ma250 = (float(c.rolling(250).mean().iloc[-1])
                     if len(c) >= 250 else None)
            passed = (ma250 is None) or (last > ma250 * 0.75)
        elif _mode == "loose":
            passed = last > ma20
        else:  # strict
            passed = last > ma20 and ma20 > ma60
        if passed:
            continue
        r["action"] = "hold"
        r["is_candidate"] = False
        if _mode == "cliff":
            _ma250 = (float(c.rolling(250).mean().iloc[-1])
                      if len(c) >= 250 else float("nan"))
            cond = f"{last:.2f} vs MA250*0.75 {_ma250 * 0.75:.2f}"
        elif _mode == "loose":
            cond = f"{last:.2f} vs MA20 {ma20:.2f}"
        else:
            cond = f"{last:.2f} vs {ma20:.2f}/{ma60:.2f}"
        r["reasons"].append(f"趋势过滤(mode={_mode})：未通过（{cond}）")
    _kept = sum(1 for r in buys if r["action"] == "buy")
    # P（2026-08-26 可观测性）：盘中 recs=0 时无法区分"没候选"和"被谁拦"——
    # 漏斗打点让每轮决策透明化（signal 表只有 reasons 文本，无汇总视角）。
    logger.info("趋势过滤(mode=%s): 候选 %d -> 通过 %d / 拦截 %d",
                # 2026-10-26：必须打**真实生效的 _mode**。旧实现打 `"loose" if trend_loose else "strict"`
                # ——配 trend_mode=cliff 后日志仍显示 loose（行为对、观测错），会让人误判配置没生效。
                _mode, len(buys), _kept,
                len(buys) - _kept)
    return recs


def build_decision_chain(cfg: dict,
                         ml_scores: dict[str, float],
                         features: pd.DataFrame | None,
                         news_scores: dict[str, float] | None,
                         agent_verdicts: dict[str, dict] | None,
                         holdings: set[str],
                         board_map: dict[str, str] | None = None,
                         index_bars: pd.DataFrame | None = None,
                         snapshot: pd.DataFrame | None = None,
                         store=None,
                         now=None,
                         cycle_id: str = "",
                         breadth_override: float | None = None,
                         bars_provider=None,
                          persist_regime: bool = True) -> tuple[list[dict], str]:
    """实盘/回测共享决策链。返回 (recs, regime)。

    breadth_override: 回测侧无实时快照时由调用方注入当日上涨占比；None 时
    从 snapshot 计算（实盘路径）。breadth 同时是趋势过滤"极端行情跳过"的唯一
    判据（不再用候选池通过率，见 _adaptive_trend_filter）。
    bars_provider: callable(list[str]) -> dict[str, DataFrame|None]；None 时
    趋势过滤跳过（无行情视图）。
    now: 决策时刻（Timestamp 或 'YYYY-MM-DD' 字符串）。

    P0-5 / P0-6（2026-10-22 审计 D 默认值修正）：
      - signals.board_pool_normalize 默认 **False**（全市场单池归一化）。分板块
        归一化会让每板块第 1 名恒为 1.0（强制每板块各占 top5 一席），且归一化
        分母随该板块持仓数漂移（持仓越多的板块越容易再送人 = 正反馈）。
        **分板块双轨（sleeve）后应保持关闭**——轨内单池即正确口径。
      - signals.max_star_frac 默认 **0**（关闭）。它限制的是候选**只数**占比而非
        持仓市值占比（只拦科创板、无下限），**双轨后关闭**：板块资金暴露应由
        sleeve 的资金上限表达。参数与逻辑保留供兼容/回滚。
    """
    sig = cfg.get("signals", {})
    # C11（2026-10-27 审计）：死配置显式告警（每进程一次；不影响决策）
    try:
        warn_deprecated_signal_keys()
    except Exception:  # noqa: BLE001
        pass
    # P（2026-08-13 清理）：buy_threshold/sell_threshold 在否决制下从未被消费——
    # combine 已删除这两个死参数；此处不再读取，避免误导"改阈值能影响买卖"。
    if board_map is None:
        board_map = {s: _board(s) for s in ml_scores}
    holdings_set = set(holdings)

    # ---- P：市场状态（regime）检测 → 三档参数表（牛/中性/熊）----
    regime = "neutral"
    breadth: float | None = breadth_override
    if breadth is None and snapshot is not None and not snapshot.empty:
        chg = pd.to_numeric(snapshot.get("change_pct"), errors="coerce").dropna()
        if len(chg) > 10:
            breadth = float((chg > 0).mean())
    try:
        ib = index_bars
        zt_avg = None
        if store is not None:
            try:
                # P（2026-08-09 as-of 修复）：zt 查询必须按决策日截断——回测逐日
                # 调用时若查最新 20 日（非 as-of），2026-08 回填后的涨停家数
                # （74/日）会让 zt 腿恒 +1 → regime 从不判 bear → 择时门/熊市
                # 参数在回测中永不生效（D4 检测实证：整年 0 次 bear）。
                _zd = now.date().isoformat() if hasattr(now, "date") \
                    else str(now)[:10]
                zrows = store.query(
                    "SELECT trade_date, COUNT(*) AS n FROM limit_up_pool "
                    "WHERE trade_date <= ? GROUP BY trade_date "
                    "ORDER BY trade_date DESC LIMIT 20", (_zd,))
                if len(zrows) >= 10:
                    zt_avg = float(np.mean([r["n"] for r in zrows]))
                else:
                    # P（2026-08-04 审计 E1）：涨停池断供告警
                    logger.warning(
                        "limit_up_pool 涨停池数据不足（%d 日 <10），regime 热度腿失效："
                        "请检查 fetch 任务（断供自 %s 起）",
                        len(zrows),
                        zrows[0]["trade_date"] if zrows else "无数据")
            except Exception:  # noqa: BLE001
                pass
        regime = detect_regime(ib, breadth, zt_avg)
        if store is not None and now is not None:
            _d = now.date().isoformat() if hasattr(now, "date") else str(now)[:10]
            try:
                if persist_regime:
                        save_regime(store, regime, _d)
            except Exception:  # noqa: BLE001
                pass
    except Exception as e:  # noqa: BLE001
        logger.warning("regime 检测失败（中性兜底）: %s", e)
    rp = regime_params(cfg, regime)
    logger.info("[%s] regime=%s breadth=%s position_frac=%.2f max_positions=%d trailing=%.2f",
                cycle_id, regime, f"{breadth:.2f}" if breadth is not None else "-",
                rp["position_frac"], rp["max_positions"], rp["trailing_stop_pct"])
    # P（2026-08-08 动量加成）：f_momentum_20_60 与模型分 rank 平均，按 regime 取权重。
    _mbw = float(sig.get("momentum_blend_weight", 0.0))
    if regime == "bear":
        _mbw = float(sig.get("bear_momentum_blend_weight", 0.5))
    elif regime == "neutral":
        _mbw = float(sig.get("neutral_momentum_blend_weight", 0.4))
    ml_scores_adj = ml_scores
    if _mbw > 0 and features is not None \
            and "f_momentum_20_60" in features.columns:
        try:
            _sym = [str(s) for s in features["symbol"]]
            _sc = np.array([ml_scores.get(s, 0.0) for s in _sym], dtype=float)
            _sr = pd.Series(_sc).rank(pct=True).to_numpy()
            # P（2026-08-12 ReviewPredictPath P2）：NaN 防护——rank 不处理 NaN，
            # 混合后 ml_scores_adj 含 NaN → combine 退化为插入序任意选股
            _mr = pd.Series(features["f_momentum_20_60"].astype(float))
            _mr = _mr.rank(pct=True).fillna(0.5).to_numpy()
            _sr_clean = np.nan_to_num(_sr, nan=0.5)
            _adj = (_mbw * _sr_clean + (1.0 - _mbw) * _mr).astype(float)
            ml_scores_adj = dict(zip(_sym, _adj))
            logger.info("[%s] 动量加成 regime=%s w=%.1f", cycle_id, regime, _mbw)
        except Exception as _me:  # noqa: BLE001
            logger.warning("动量加成失败（用纯模型分）: %s", _me)

    # ---- P0-5（2026-10-22 审计 D）：板块分池归一化默认关闭 ----
    # board_pool_normalize=true 的旧行为：按 main/300/688 三池各自 rank(pct)
    # → 每池第 1 名恒为 1.0 → **强制每板块各占 top5 一席**（与"全市场择优"
    # 无关）；且 norm(第 k 名)=(pool-k)/pool、pool=top_k∪该板块持仓 →
    # **持仓越多的板块越容易再送人（正反馈）**，与"分散"初衷相反。
    # 生产实证：主板第 2 名 raw 0.99867 落选、科创板第 2 名 raw 0.98617 入选；
    # 792 个候选的 final_score 只有 19 个唯一值（分位被量化成 5~9 档）。
    # 现默认 False（全市场单池归一化，纯排名）；开关保留以便回滚。
    # **分板块双轨（sleeve，见 docs/audit_20261022/D_signals.md §6）后应保持
    # 关闭**——双轨后每轨内部天然同板、单池即是正确口径，再分池 = 轨内二次扭曲。
    _pool_bm = board_map if bool(sig.get("board_pool_normalize", False)) else None
    # ---- P（2026-10-23 T4 行业暴露）：行业感知选股（默认沿用 max_per_industry_topk）----
    # 背景：行业约束原先只在选完 top-K 之后由 risk_rules.enforce_topk_industry_cap
    # 事后降级——top-K 里同行业超配的候选被改 hold，**名额直接丢掉**（星轨只有
    # 4 个仓位，丢 1 只 = 25% 资金闲置）。改成选择阶段就带行业上限 + 次优补位：
    # 名额始终填满，行业暴露同样受限。
    # 兼容：signals.industry_selection.enabled 显式 false 可回退旧行为；
    # 未配置 max_per_industry 时沿用 signals.max_per_industry_topk（现网=2）。
    _ind_cfg = sig.get("industry_selection") or {}
    _ind_cap = int(_ind_cfg.get("max_per_industry")
                   or sig.get("max_per_industry_topk", 2) or 0)
    # P2-15（2026-10-25 审查）：**默认关闭**（此前默认 True，与 combine 的 docstring
    # "默认关闭 = 与旧行为逐位一致"直接矛盾）。研究侧该改动的净 alpha t=1.50，
    # 未达采纳线（≥2.5）；且生产库 0 条"行业补位"理由 = 部署版从未真正走过这条路径。
    # 新构建上线会**首次激活未验证行为**——必须先显式开启（config 里 enabled: true）。
    _ind_on = bool(_ind_cfg.get("enabled", False)) and _ind_cap > 0
    # 行业映射有**两个**消费方：选股阶段（_ind_on）和漏斗末端的行业贝塔闸门。
    # 旧实现只在 _ind_on 时加载，导致"选股关、贝塔开"时闸门拿到 None 静默空转
    # （test_chain_beta_gate_only_when_enabled 暴露）。
    _beta_cfg = sig.get("industry_beta") or {}
    _need_ind = _ind_on or bool(_beta_cfg.get("enabled", False))
    _ind_map = _selection_industry_map(store) if _need_ind else None
    if _ind_on and _ind_map is None:
        logger.warning("[%s] 行业约束开启但无行业映射（instrument.industry 空），"
                       "本次退化为纯分数选股", cycle_id)
    recs = combine(ml_scores_adj, news_scores, agent_verdicts,
                   holdings=holdings_set, board_map=_pool_bm,
                   top_k_recommend=int(sig.get("top_k_recommend", 5)),
                   industry_map=_ind_map,
                   max_per_industry=_ind_cap if _ind_on else 0)
    # P（2026-08-26 可观测性）：combine 漏斗起点打点
    logger.info("[%s] combine: ml_scores=%d -> recs=%d (top_k=%d)",
                cycle_id, len(ml_scores_adj or {}), len(recs),
                int(sig.get("top_k_recommend", 5)))

    # P（2026-08-12 4B-1）：已持仓股不重复给 buy 信号（不加仓——信号层/推送
    # 观感干净；holdings_rebalance_sell 的替换比对不受影响）
    for _r in recs:
        if _r["action"] == "buy" and _r["symbol"] in holdings_set:
            _r["action"] = "hold"
            _r["reasons"].append("已持仓，不加仓")

    # ---- P：卖出→买入 24h 冷却 ----
    cooldown_h = float(sig.get("sell_buy_cooldown_hours", 24))
    if cooldown_h > 0 and store is not None and now is not None:
        try:
            _now = pd.Timestamp(now) if not isinstance(now, pd.Timestamp) else now
            _cut = (_now - pd.Timedelta(hours=cooldown_h)).isoformat()
            # P（2026-08-16 回放未来函数修复）：冷却查询加上界——回放历史日期时
            # 无上界会把未来的实盘卖出记录拉进来，误杀历史买入（未来函数）
            _sold = {r["symbol"] for r in store.query(
                "SELECT symbol FROM recommendation "
                "WHERE ts>=? AND ts<=? AND action='sell'",
                (_cut, _asof_upper(_now)))}
            for r in recs:
                if r["action"] == "buy" and r["symbol"] in _sold:
                    r["action"] = "hold"
                    r["reasons"].append("24h 内卖出过，买入冷却")
        except Exception as e:  # noqa: BLE001
            logger.warning("卖出冷却检查失败: %s", e)

    # P（2026-08-08 用户痛点）：弱市极端超跌候选过滤
    _extreme_dd = float(sig.get("weak_extreme_drawdown", -0.25))
    if (regime in ("bear", "neutral") and breadth is not None and breadth < 0.50
            and features is not None and "f_ret_20" in features.columns):
        try:
            _ret20 = dict(zip(features["symbol"].astype(str), features["f_ret_20"]))
            for _r in recs:
                if _r["action"] != "buy":
                    continue
                _r20 = _ret20.get(str(_r["symbol"]))
                if _r20 is not None and _r20 == _r20 and _r20 < _extreme_dd:
                    _r["action"] = "hold"
                    _r["reasons"].append(
                        f"弱市极端超跌过滤：过去20日 {_r20:.0%}（接飞刀风险）")
        except Exception as e:  # noqa: BLE001
            logger.warning("弱市超跌过滤失败（继续）: %s", e)

    # ---- P（2026-08-04 修复）：买入趋势过滤器 regime/市场宽度自适应 ----
    # P0-4（审计 D）：跳过判据 = 市场宽度 breadth（独立于候选池），不再用候选
    # 池通过率——后者在 ≤5 只候选上只有 0/0.2/… 的取值，"通过率 <15%" 实为
    # "本批候选全灭就关闭过滤"（越弱越不拦）。
    if sig.get("trend_filter", True) and bars_provider is not None:
        try:
            _buys = [r for r in recs if r["action"] == "buy"]
            if _buys:
                _bars = bars_provider(sorted({r["symbol"] for r in _buys}))
                _rr = cfg.get("risk_rules", {}) or {}
                _trend_loose = bool(_rr.get("trend_filter_loose", False))
                _trend_mode = _rr.get("trend_mode")     # 2026-10-26 新增，优先于旧布尔
                _adaptive_trend_filter(recs, _bars, regime, breadth=breadth,
                                       trend_loose=_trend_loose,
                                       mode=_trend_mode)
        except Exception as e:  # noqa: BLE001
            logger.warning("趋势过滤失败: %s", e)

    # P（2026-08-05 利空硬过滤层）
    if store is not None and now is not None:
        try:
            _event_thr = float(cfg.get("risk_rules", {}).get("event_sell_threshold", -0.4))
            _hard_bad = ("立案调查", "立案侦查", "终止上市", "退市风险", "重大违法",
                         "财务造假", "虚假记载", "违规担保", "资金占用", "被实施退市风险")
            _bad_news: dict[str, str] = {}
            if news_scores:
                for _s, _n in news_scores.items():
                    if _n is not None and _n <= _event_thr:
                        _bad_news[_s] = f"新闻情绪 {_n:.2f} 重大利空"
            # P0-3（2026-10-25 审查，已复核·证实）：**关键词硬过滤不得依赖 news_scores**。
            # 旧实现把整段嵌在 `if _bad_news:` 里，而 _bad_news 只由 LLM 情绪分产生
            # → llm.enabled=false 期间 news_scores 恒空 → 立案调查/退市风险等硬利空
            # 从 2026-09-29 起 26 天零拦截。叠加"新闻表本身也不再更新"形成双重失效。
            # 关键词匹配只需要 news 表，与 LLM 无关，必须无条件执行。
            _d = now.date().isoformat() if hasattr(now, "date") else str(now)[:10]
            # P（2026-08-16 回放未来函数修复）：利空查询加上界（决策时刻）——
            # 回放历史日期时无上界会把决策日之后发布的立案调查等公告拉进来，
            # 历史买入被未来利空误杀。REPLACE 兼容历史空格格式（同 load_news）。
            _nrows = store.query(
                "SELECT symbol, title FROM news "
                "WHERE REPLACE(publish_time, ' ', 'T')>=? "
                "AND REPLACE(publish_time, ' ', 'T')<=?",
                # P2-12（2026-10-25 审查）：窗口从"决策日零点"扩到 **48 小时**。
                # A 股立案调查/退市风险公告多发于盘后，昨日 15:05~今日 00:00 的
                # 公告此前完全漏拦（且 news_scores 在 LLM 关闭时为空，两道防线都
                # 覆盖不到隔夜公告）。
                # 注意 now 既可能是 datetime 也可能是 "YYYY-MM-DD" 字符串
                # （回放/测试传字符串）——必须统一用 pd.Timestamp 解析，
                # 否则字符串分支会退回旧的"当日零点"窗口，bug 静默保留
                # （第一版实现就是这样被新增的回归测试抓到的）。
                ((pd.Timestamp(now) - pd.Timedelta(hours=48))
                 .strftime("%Y-%m-%dT%H:%M:%S"),
                 _asof_upper(now)))
            _kw_hits = 0
            for _nr in _nrows:
                _sym = str(_nr["symbol"] or "").zfill(6)
                _t = str(_nr["title"] or "")
                if any(_k in _t for _k in _hard_bad):
                    _bad_news[_sym] = f"公告标题含硬性利空：{_t[:40]}"
                    _kw_hits += 1
            if _kw_hits:
                logger.warning("关键词硬过滤命中 %d 只（不受 llm.enabled 影响）", _kw_hits)
            _blocked_bad = 0
            for _r in recs:
                if _r["action"] == "buy" and _r["symbol"] in _bad_news:
                    _r["action"] = "hold"
                    _r["is_candidate"] = False
                    _r["confidence"] = min(_r.get("confidence", 0.0), 0.3)
                    _r["reasons"].append(f"利空过滤：{_bad_news[_r['symbol']]}")
                    _blocked_bad += 1
            if _blocked_bad:
                logger.info("利空硬过滤: 拦截 %d 只候选", _blocked_bad)
        except Exception as e:  # noqa: BLE001
            logger.warning("利空硬过滤失败（继续）: %s", e)

    # P（2026-08-05 用户方向修正）：LLM 裁定汇总（确认/否决）
    if agent_verdicts:
        for _r in recs:
            if _r["action"] != "buy":
                continue
            _v = agent_verdicts.get(_r["symbol"])
            if not _v:
                continue
            _a = _v.get("action") or ""
            _c = float(_v.get("conviction") or 0.0)
            if _a == "sell" and _c >= 0.7:
                _r["action"] = "hold"
                _r["is_candidate"] = False
                _r["confidence"] = min(_r.get("confidence", 0.0), 0.3)
                _r["reasons"].append(f"LLM 高确信卖出({_c:.1f})，剔除候选")
            elif _a == "buy" and _c >= 0.6:
                _r["reasons"].append(f"LLM 确认买入({_c:.1f})")

    # P（2026-08-09 择时硬门）：宽度 <50% 且（指数空头排列 或 bear）→ 买入候选
    # 全部转 hold（卖出不受影响）。D4 检测实证：原 bear-only 门空转（bear 日候选
    # 已被超跌过滤清空），真亏损来自中性阴跌段（breadth 0.40~0.55）买入——
    # 门放宽到覆盖该段（2026-03~07 连亏 -38% 的择时规避）。
    _gate_on = bool(sig.get("bear_empty_gate", False))
    _trend_down = False
    if _gate_on and index_bars is not None and len(index_bars) >= 60:
        try:
            _c = index_bars["close"].astype(float)
            _ma20 = _c.rolling(20).mean().iloc[-1]
            _ma60 = _c.rolling(60).mean().iloc[-1]
            _trend_down = bool(_c.iloc[-1] < _ma20 and _ma20 < _ma60)
        except Exception:  # noqa: BLE001
            _trend_down = False
    if _gate_on and breadth is not None and breadth < 0.50 \
            and (_trend_down or regime == "bear"):
        for _r in recs:
            if _r["action"] == "buy":
                _r["action"] = "hold"
                _r["is_candidate"] = False
                _r["reasons"].append(
                    f"择时空仓门：regime={regime} 宽度 {breadth:.0%}"
                    + (" 指数空头" if _trend_down else ""))

    # ---- P0-6（2026-10-22 审计 D）：科创板候选上限默认关闭 ----
    # 语义错：max_star_frac 限制的是"候选**只数**占比"，不是"持仓市值占比"，
    # 且只拦科创板、不设下限——生产实证 688 三只占持仓市值 38.9%，超配置 30%
    # （上限压根没管到资金暴露）。默认值改 0（关闭）：**双轨拆分后每个轨内部
    # 天然同板**，板块暴露由 sleeve 资金上限（而非只数比）表达。
    # 参数与逻辑保留供兼容/回滚（0 或 ≥1 = 关闭）。
    max_star = float(sig.get("max_star_frac", 0.0))
    if 0 < max_star < 1:
        star_buys = [r for r in recs if r["action"] == "buy"
                     and str(r["symbol"]).startswith(("688", "689"))]
        n_buys = sum(1 for r in recs if r["action"] == "buy")
        if n_buys > 0 and len(star_buys) / n_buys > max_star:
            keep = max(1, int(np.ceil(n_buys * max_star)))
            star_buys.sort(key=lambda r: r["final_score"], reverse=True)
            for r in star_buys[keep:]:
                r["action"] = "hold"
                r["reasons"].append(f"科创板候选超上限 {max_star:.0%}，降级观望")

    # P（2026-08-12 4B-2）：低宽度（<50%）平滑建仓——防刷新后弱市激进建满
    # （实测 3 周期买 8 只超跌）；只保留分最高的前 N 只
    _max_low = int(sig.get("max_buys_low_breadth", 3))
    if _max_low > 0 and breadth is not None and breadth < 0.50:
        _bs = [r for r in recs if r["action"] == "buy"]
        if len(_bs) > _max_low:
            _bs.sort(key=lambda r: r["final_score"], reverse=True)
            for r in _bs[_max_low:]:
                r["action"] = "hold"
                r["reasons"].append(f"低宽度建仓平滑：仅保留前 {_max_low} 只")

    # ---- P（2026-10-23 T4）：行业贝塔闸门（默认关闭）----
    # 放在漏斗最后 = 作用于**最终买入篮子**（前面各层已过滤完）。
    # 实测该规则方向为负（见 `_industry_beta_gate` docstring），默认关。
    if _beta_cfg.get("enabled", False):
        _industry_beta_gate(recs, features, _ind_map, _beta_cfg, cycle_id)

    return recs, regime
