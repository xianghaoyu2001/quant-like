"""板块双轨编排：在并集上下文上逐轨执行后段阶段（2026-10-22）。

## 为什么不是"整个周期跑两遍"

`run_cycle` 的前段（快照 → 股票池 → 特征）是**共享成本**：快照要打网络，
行业动量/行业状态/市场状态都是全市场查询，估值表要扫数百万行。整周期跑
两遍会让这些成本翻倍（生产 9-30 停摆正是估值表全量进内存所致），并把
OOM 概率翻倍。

而特征本身与轨无关（逐股 `f_*` + 全市场聚合特征，见 `aiq.profiles` 文档），
所以正确做法是：**前段在并集上算一次，后段（模型/决策/模拟盘/推送）逐轨**。

## 隔离保证

每个轨拿到一个独立的子 `CycleContext`：
- `cfg` = 基础配置深合并该轨覆盖（`profiles.<name>.signals/risk_rules/...`）
- `universe` / `features` / `predictions` / `holdings` / `recs` 全部只含该轨股票
- `ctx.profile` / `ctx.profile_label` 供下游写库、账户、推送标题使用

轨间不共享任何可变状态；一个轨致命失败不影响另一个轨。
"""

from __future__ import annotations

import logging

from aiq.pipeline.stages._shared import CycleContext, CycleFatal, Stage
from aiq.profiles import profile_cfg, profile_names, profile_spec, split_universe

logger = logging.getLogger(__name__)


def _make_prog(parent_prog, label: str):
    """把父进度回调包一层，进度文案带轨名，便于面板区分。"""
    def _prog(phase: str, pct: int, msg: str, status: str = "running",
              error: str | None = None):
        try:
            parent_prog(f"{label}·{phase}", pct, msg, status, error)
        except Exception:  # noqa: BLE001
            pass
    return _prog


def _filter_features(features, symbols: list[str]):
    """按轨过滤特征帧（保持原列序与 attrs）。"""
    if features is None or getattr(features, "empty", True):
        return features
    if "symbol" not in features.columns:
        return features
    keep = set(str(s).zfill(6) for s in symbols)
    out = features[features["symbol"].astype(str).str.zfill(6).isin(keep)]
    # 保留 feature_version 等 attrs（lgb_model.train 会读 attrs）
    out.attrs.update(getattr(features, "attrs", {}) or {})
    return out


def build_child_context(parent: CycleContext, name: str) -> CycleContext:
    """由父上下文派生某个轨的子上下文（复制前段产物，隔离后段状态）。"""
    spec = profile_spec(parent.cfg, name)
    bucket = split_universe(parent.universe, parent.cfg).get(name, [])
    child = CycleContext(
        cfg=profile_cfg(parent.cfg, name),
        store=parent.store,
        provider=parent.provider,
        now=parent.now,
        cycle_id=parent.cycle_id,
        dry_run=parent.dry_run,
        force=parent.force,
        prog=_make_prog(parent.prog, spec.get("label") or name),
        # 前段产物：快照/视图共享（只读）；股票池与特征按轨过滤
        snapshot=parent.snapshot,
        # 2026-10-26 复核 P1-7：快照采集时刻必须**一并派生给子上下文**，
        # 否则分轨路径拿到 None → 报价年龄无从计算 → 新鲜度闸门失效。
        snapshot_ts=parent.snapshot_ts,
        view=parent.view,
        universe=bucket,
        features=_filter_features(parent.features, bucket),
        # LLM 客户端共享（预算是全站日级，不宜按轨各算一份）
        llm_client=parent.llm_client,
        llm_available=parent.llm_available,
        llm_degraded_reason=parent.llm_degraded_reason,
    )
    child.profile = name
    child.profile_label = spec.get("label") or name
    child.n_universe = len(bucket)
    return child


def run_profiles(parent: CycleContext, tail_stages: list[Stage],
                 names: list[str] | None = None) -> dict[str, CycleContext]:
    """逐轨执行 `tail_stages`，返回 {轨名: 子上下文}。

    `tail_stages` 应只含后段阶段（ML/新闻/智能体/聚合/模拟盘/告警/推送）——
    前段（校验/快照/股票池/特征）由调用方在父上下文上执行一次。

    单轨致命失败：记录该轨 error 并继续下一轨（不中断整个周期）；全部轨
    都失败时由调用方根据返回结果决定周期状态。
    """
    if names is None:
        names = profile_names(parent.cfg)
    out: dict[str, CycleContext] = {}
    for name in names:
        child = build_child_context(parent, name)
        if not child.universe:
            logger.warning("[%s] 轨 %s 股票池为空，跳过该轨", parent.cycle_id, name)
            child.status = "empty"
            out[name] = child
            continue
        ok = True
        for st in tail_stages:
            try:
                st.run(child)
            except CycleFatal as e:
                child.status = "error"
                child.error = str(e) or f"{st.name} 致命失败"
                logger.error("[%s] 轨 %s 致命阶段 %s: %s",
                             parent.cycle_id, name, st.name, e)
                ok = False
                break
            except Exception as e:  # noqa: BLE001
                if st.fatal:
                    child.status = "error"
                    child.error = f"{st.name}: {e}"
                    logger.exception("[%s] 轨 %s 致命阶段 %s 失败: %s",
                                     parent.cycle_id, name, st.name, e)
                    ok = False
                    break
                logger.warning("[%s] 轨 %s 非致命阶段 %s 失败（降级继续）: %s",
                               parent.cycle_id, name, st.name, e)
        if ok and child.status == "ok":
            logger.info("[%s] 轨 %-5s 完成: universe=%d recs=%d regime=%s model=%s",
                        parent.cycle_id, name, len(child.universe),
                        len(child.active_recs), child.regime, child.model_version)
        out[name] = child
    return out


def merge_results(parent: CycleContext, children: dict[str, CycleContext]) -> None:
    """把各轨结果并回父上下文（供 cycle_log / 总进度 / 不变量校验使用）。"""
    parent.recs = [r for c in children.values() for r in (c.recs or [])]
    parent.active_recs = [r for c in children.values() for r in (c.active_recs or [])]
    parent.n_recs = len(parent.active_recs)
    # 预测分并集：父上下文的不变量校验（features/predictions 非空才算成功）
    # 依赖这个字段，否则每个分轨周期都会被误判为"ML 静默失败"。
    merged_pred: dict[str, float] = {}
    for c in children.values():
        merged_pred.update(c.predictions or {})
    parent.predictions = merged_pred
    errs = [(n, c.error) for n, c in children.items() if c.status == "error"]
    if errs and not any(c.status == "ok" for c in children.values()):
        parent.status = "error"
        parent.error = "; ".join(f"{n}: {e}" for n, e in errs)[:300]
    elif errs:
        # 部分轨失败：周期仍算完成，但把失败轨记进 error 字段（面板可见）
        parent.error = "; ".join(f"{n}: {e}" for n, e in errs)[:300]
