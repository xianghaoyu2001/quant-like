"""多周期标签集成（2026-10-23，任务 A）。

## 为什么做

现行 `ml.label_h=20` 单周期：模型只看"未来 20 日相对行业中位数的二值结果"。
短周期（3~10 日）的反转/动量信息在这 20 日窗口里被平均掉——h=20 的标签对
"下周就回落"和"下周继续涨"给出同样的 1。多周期做法是**对每个 h 各训一个
模型**，推理时把它们的分数做**横截面 rank 平均**：排序噪声按成员数开方衰减，
且不需要重算特征（特征与 h 无关，只建一次）。

## 怎么接（三处，全部有默认值 → 不配置即回到单周期）

1. **训练**：`train_multi_horizon(cfg, profile, boards)` — 读
   `cfg["ml"]["horizons"]`（缺省 `[20]`），逐个 h 调 `run_training(horizon=h)`，
   注册为 `<base>_h5` / `<base>_h10` / `<base>_h20`（同一时间戳前缀，互为兄弟）。
2. **推理侧选模型**：`horizon_model_paths(store, cfg, profile, regime)` 返回
   该轨各周期模型文件的路径列表（按 h 升序）。长度 >= 2 时调用方直接
   `lgb_model.predict_ensemble(paths, features)` —— **复用已有实现，不新写
   一套集成**；长度 0 表示"未启用多周期"，调用方走原来的单模型逻辑。
3. **验收指标**：`train_multi_horizon` 返回 `combo_ic_test` —— 三个周期分数
   逐日横截面 rank 平均后，对**主周期**标签算出的 held-out test IC。这是
   "多周期到底有没有用"的唯一判据（各周期自己的 ic_test 只能说明成员好坏）。

## 组合指标的定义（与线上推理严格同口径）

- 逐日 rank 平均：对每个交易日、在该日的候选池内把每个成员的分数做
  rank-normalize（`rank/n`）再等权平均 —— 复用 `lgb_model._weighted_rank_avg`，
  与 `predict_ensemble` / blend 双引擎同一实现。**不能**把多日样本拍平后整体
  rank（那会把不同日期的分数混在一个量纲里，与"每个周期只对当日股票池排序"
  的生产语义不符）。
- 组合 IC：组合分数 vs **主周期标签**（`ml.label_h` 若在周期集合内，否则取
  最大 h）的逐日截面 spearman 均值（`lgb_model._daily_ic_stats`，与注册指标
  同一定义）。
- 对齐口径：只有**所有成员都有打分**的 (date, symbol) 才进组合（inner join），
  保证"组合 vs 成员"的比较是在同一批样本上做的。

## 一个必须处理的坑：注册表的退役语义

`SqliteStore.register_model` 会退役**同 kind + regime + profile** 的旧模型。
多周期的 h5/h10/h20 恰好同桶 → 后注册的把先注册的退役，训完三个只剩最后一个
active。`_revive_horizon_versions` 在全部周期训完后把**本次这一组**恢复为
active（它们是一起产出的相干模型组，不是"被取代的旧代"）。不依赖修改
`sqlite_store`（那是另一条线的文件）。
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from aiq.ml import registry

logger = logging.getLogger(__name__)

DEFAULT_HORIZON = 20
# 少于 2 个周期时"集成"退化为单模型——直接走原来的单模型路径（零行为变化）
MIN_HORIZONS_FOR_ENSEMBLE = 2

_VERSION_H_RE = re.compile(r"_h(\d+)(?:_|$)")


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

def horizons_from_config(cfg: dict | None) -> list[int]:
    """读 `ml.horizons`（升序去重）；缺省回退 `[ml.label_h]`，再回退 [20]。

    非法值（<=0 / 非数字）被丢弃；全部非法时回退 label_h。
    """
    ml = (cfg or {}).get("ml", {}) or {}
    out: list[int] = []
    for x in (ml.get("horizons") or []):
        try:
            v = int(x)
        except (TypeError, ValueError):
            continue
        if v > 0 and v not in out:
            out.append(v)
    if out:
        return sorted(out)
    try:
        h = int(ml.get("label_h") or DEFAULT_HORIZON)
    except (TypeError, ValueError):
        h = DEFAULT_HORIZON
    return [h if h > 0 else DEFAULT_HORIZON]


def is_multi_horizon(cfg: dict | None) -> bool:
    """配置里是否启用了多周期（>=2 个 h）。"""
    return len(horizons_from_config(cfg)) >= MIN_HORIZONS_FOR_ENSEMBLE


def primary_horizon(cfg: dict | None) -> int:
    """主周期：持仓周期（`ml.label_h`）在集合内就用它，否则取最大 h。

    主周期决定**组合 IC 用哪个标签**评估——必须是实盘真正持有的那个周期，
    否则"组合 IC 0.15"可能来自一个没人持有的 5 日标签。
    """
    hs = horizons_from_config(cfg)
    try:
        lab = int(((cfg or {}).get("ml", {}) or {}).get("label_h") or 0)
    except (TypeError, ValueError):
        lab = 0
    return lab if lab in hs else max(hs)


# ---------------------------------------------------------------------------
# 组合评估
# ---------------------------------------------------------------------------

def _member_frame(member: dict) -> pd.DataFrame:
    """成员打分 → DataFrame[date, symbol, score, target]（全部按位置对齐）。"""
    t = member.get("test")
    if t is None or len(t) == 0:
        return pd.DataFrame(columns=["date", "symbol", "score", "target"])
    out = pd.DataFrame({
        "date": t["date"].astype(str).to_numpy(),
        "symbol": t["symbol"].astype(str).to_numpy(),
        "score": pd.to_numeric(t["score"], errors="coerce").to_numpy(),
    })
    tgt = member.get("target")
    out["target"] = (np.asarray(tgt, dtype=float) if tgt is not None
                     else np.full(len(out), np.nan))
    return out


def _daily_pair_corr(df: pd.DataFrame, a: str, b: str, min_group: int = 10) -> float | None:
    """逐日截面 spearman(a, b) 的均值 —— 成员冗余度诊断。"""
    from scipy.stats import spearmanr
    vals = []
    for _, g in df.groupby("date"):
        if len(g) < min_group:
            continue
        x = pd.to_numeric(g[a], errors="coerce").to_numpy()
        y = pd.to_numeric(g[b], errors="coerce").to_numpy()
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < min_group or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
            continue
        r = spearmanr(x[m], y[m])[0]
        if np.isfinite(r):
            vals.append(float(r))
    return float(np.mean(vals)) if vals else None


def combine_horizon_scores(members: dict[int, dict],
                           primary_h: int | None = None) -> dict:
    """把各周期 test 段打分做**逐日横截面 rank 平均**，并给出组合/成员 IC。

    members: `{h: {"version", "horizon", "test"(date,symbol,score), "target", "metrics"}}`
             —— 由 `run_training(collect=...)` 产出，或测试里手工构造。
    primary_h: 组合 IC 用哪个周期的标签评估；缺省取 max(members)。

    返回（全部可 JSON 序列化，便于写日志/写库）：
        horizons / primary_h / versions
        n_days / n_rows                      —— 组合评估覆盖的交易日与样本数
        combo_ic_test / combo_icir_test      —— **验收指标**
        member_ic_own{h}                     —— 成员在共同样本上、对自己的标签
        member_ic_vs_primary{h}              —— 成员在共同样本上、对**主周期**标签
        score_corr{h1,h2}                    —— 成员打分的逐日相关（冗余度）
    """
    if not members:
        return {"horizons": [], "primary_h": None, "combo_ic_test": None,
                "note": "无成员"}
    hs = sorted(int(h) for h in members)
    prim = int(primary_h) if primary_h is not None else max(hs)
    if prim not in hs:
        prim = max(hs)
    frames = {h: _member_frame(members[h]) for h in hs}

    # 逐日 rank 平均：唯一实现是 lgb_model._weighted_rank_avg（predict_ensemble 的核）
    from aiq.ml.lgb_model import _daily_ic_stats, _weighted_rank_avg

    merged = None
    for h in hs:
        f = frames[h].set_index(["date", "symbol"])["score"].rename(f"score_h{h}")
        merged = f.to_frame() if merged is None else merged.join(f, how="inner")
    if merged is None or merged.empty:
        logger.warning("多周期组合：各周期 test 段无重叠样本，无法评估组合 IC")
        return {"horizons": hs, "primary_h": prim, "versions": _member_versions(members),
                "combo_ic_test": None, "note": "成员 test 段无重叠样本"}
    merged = merged.dropna(how="any")

    cols = [f"score_h{h}" for h in hs]
    combo_parts = []
    for d, g in merged.groupby(level=0, sort=True):
        avg = _weighted_rank_avg([g[c].to_numpy() for c in cols])
        combo_parts.append(pd.DataFrame({
            "date": d,
            "symbol": g.index.get_level_values(1).to_numpy(),
            "combo": np.asarray(avg, dtype=float),
        }))
    combo = pd.concat(combo_parts, ignore_index=True)

    # 组合 IC vs 主周期标签（主周期成员自己的 test 行提供标签）
    prim_f = frames[prim][["date", "symbol", "target"]]
    combo_eval = combo.merge(prim_f, on=["date", "symbol"], how="inner")
    combo_ic, combo_icir, combo_days = _daily_ic_stats(
        combo_eval["date"], combo_eval["combo"], combo_eval["target"])

    ic_own: dict[str, dict] = {}
    ic_vs_prim: dict[str, dict] = {}
    merged_flat = merged.reset_index()
    for h in hs:
        f = frames[h]
        common = f.merge(merged_flat[["date", "symbol"]], on=["date", "symbol"],
                         how="inner")
        _ic, _icir, _d = _daily_ic_stats(common["date"], common["score"],
                                         common["target"])
        ic_own[str(h)] = {"ic": _ic, "icir": _icir, "days": _d,
                          "version": members[h].get("version")}
        # 对主周期标签的 IC（同一批样本）——"加短周期到底有没有帮到持仓周期"
        vs = f.drop(columns=["target"]).merge(prim_f, on=["date", "symbol"],
                                              how="inner")
        _i2, _r2, _d2 = _daily_ic_stats(vs["date"], vs["score"], vs["target"])
        ic_vs_prim[str(h)] = {"ic": _i2, "icir": _r2, "days": _d2}

    corr: dict[str, float | None] = {}
    for i, a in enumerate(hs):
        for b in hs[i + 1:]:
            corr[f"{a}v{b}"] = _daily_pair_corr(
                merged_flat, f"score_h{a}", f"score_h{b}")

    result = {
        "horizons": hs,
        "primary_h": prim,
        "versions": _member_versions(members),
        "n_days": int(combo_days or 0),
        "n_rows": int(len(merged)),
        "combo_ic_test": combo_ic,
        "combo_icir_test": combo_icir,
        "member_ic_own": ic_own,
        "member_ic_vs_primary": ic_vs_prim,
        "score_corr": corr,
    }
    logger.info("多周期组合（h=%s，主周期=%d，%d 日 / %d 行）: 组合 IC=%s ICIR=%s；"
                "成员对主周期 IC=%s；成员打分相关=%s",
                hs, prim, result["n_days"], result["n_rows"],
                _fmt(combo_ic), _fmt(combo_icir),
                {k: _fmt(v["ic"]) for k, v in ic_vs_prim.items()},
                {k: _fmt(v, 3) for k, v in corr.items()})
    return result


def _member_versions(members: dict[int, dict]) -> dict[str, str]:
    return {str(h): str((members[h] or {}).get("version") or "")
            for h in sorted(int(k) for k in members)}


def _fmt(v, nd: int = 4) -> str:
    if v is None:
        return "NA"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------

def train_multi_horizon(cfg: dict | None = None, profile: str | None = None,
                        boards: list[str] | None = None,
                        horizons: list[int] | None = None,
                        start: str | None = None, end: str | None = None) -> dict:
    """对 `ml.horizons` 的每个 h 各训一个模型并注册，返回组合评估结果。

    单周期（len(horizons)==1）时退化为**一次普通训练**（不加 `_h` 后缀），返回值
    结构与多周期一致（`combo_ic_test` = 该模型的 ic_test），便于调用方无条件读。

    注意：内部逐 h 调 `run_training`，每次各自获取/释放 `train` 文件锁——
    整组不是原子的。调度器在同一个 job 里顺序调用即可；若同时有另一训练进程，
    后启动的周期会拿到 `skipped_busy_train` 并记为失败（会体现在返回值里，
    不会静默产出半个组合）。
    """
    from aiq.config import load_config
    from aiq.pipeline.train import run_training
    cfg = cfg or load_config()
    hs = sorted({int(h) for h in (horizons or horizons_from_config(cfg)) if int(h) > 0})
    if not hs:
        hs = [DEFAULT_HORIZON]

    if len(hs) < MIN_HORIZONS_FOR_ENSEMBLE:
        v = run_training(cfg, start=start, end=end, profile=profile, boards=boards,
                         horizon=hs[0])
        row = None
        metrics: dict = {}
        try:
            store = _open_store(cfg)
            row = store.query_one(
                "SELECT * FROM model_registry WHERE model_version=?", (v,))
            metrics = _metrics_of(row) if row else {}
        except Exception as e:  # noqa: BLE001
            logger.warning("多周期：读取单周期模型 metrics 失败: %s", e)
        return {"horizons": hs, "primary_h": primary_horizon(cfg),
                "versions": {str(hs[0]): v}, "combo_ic_test": metrics.get("ic_test"),
                "combo_icir_test": metrics.get("icir_test"),
                "n_days": metrics.get("test_days"), "n_rows": None,
                "member_ic_own": {str(hs[0]): {"ic": metrics.get("ic_test"),
                                               "icir": metrics.get("icir_test"),
                                               "days": metrics.get("test_days"),
                                               "version": v}},
                "note": "单周期（horizons 长度 < 2）：未做 rank 平均集成"}

    # 版本号撞车保护需要 store 做存在性检查。注意：单周期分支里的 store 是在
    # `try` 内定义的局部变量，多周期路径走不到 → 这里必须**单独打开**，
    # 否则 UnboundLocalError（2026-10-23 由 test_train_multi_horizon 抓到）。
    store = _open_store(cfg)
    base = registry.gen_model_version(profile, store=store)
    logger.info("多周期训练开始：h=%s 轨=%s（基础版本号 %s）", hs, profile or "-", base)
    collect: dict = {}
    versions: dict[int, str] = {}
    failed: dict[int, str] = {}
    for h in hs:
        try:
            v = run_training(cfg, start=start, end=end, profile=profile,
                             boards=boards, horizon=h,
                             base_version=base, version_suffix=f"_h{h}",
                             collect=collect)
        except Exception as e:  # noqa: BLE001
            logger.exception("多周期：h=%d 训练异常", h)
            failed[h] = f"exception: {e}"
            continue
        if not v or str(v).startswith("skipped"):
            failed[h] = str(v)
            logger.warning("多周期：h=%d 未产出模型（%s）", h, v)
            continue
        versions[h] = str(v)

    if len(versions) >= MIN_HORIZONS_FOR_ENSEMBLE:
        _revive_horizon_versions(cfg, list(versions.values()), profile=profile)

    members = {h: collect[v] for h, v in versions.items() if v in collect}
    if len(members) < MIN_HORIZONS_FOR_ENSEMBLE:
        logger.error("多周期：只成功 %d 个周期（%s），无法做组合评估；失败项 %s",
                     len(members), sorted(members), failed)
        return {"horizons": hs, "primary_h": primary_horizon(cfg),
                "versions": {str(h): v for h, v in versions.items()},
                "combo_ic_test": None, "failed": {str(k): v for k, v in failed.items()},
                "note": "有效周期不足 2，组合未评估"}

    combo = combine_horizon_scores(members, primary_h=primary_horizon(cfg))
    combo["versions"] = {str(h): v for h, v in versions.items()}
    combo["failed"] = {str(k): v for k, v in failed.items()}
    combo["base_version"] = base
    combo["profile"] = profile
    logger.info("多周期训练完成：版本=%s 组合 IC_test=%s（各周期 ic_test=%s）",
                combo["versions"], _fmt(combo.get("combo_ic_test")),
                {h: _fmt((members[h].get("metrics") or {}).get("ic_test"))
                 for h in members})
    return combo


# ---------------------------------------------------------------------------
# 推理侧：按轨/周期列出模型
# ---------------------------------------------------------------------------

def _open_store(cfg: dict):
    from aiq.data.sqlite_store import SqliteStore
    return SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])


def _metrics_of(row) -> dict:
    try:
        return json.loads((row or {}).get("metrics_json") or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def horizon_of_model(row, cfg: dict | None = None) -> int | None:
    """推断一条注册记录属于哪个周期（不可判定返回 None）。

    优先级：① registry metrics 的 `label_h`/`horizon`（P0-5 起写库，权威）；
    ② 版本号后缀 `_h<数字>`（多周期注册的命名约定）；③ 单周期配置 → 全部归该周期。
    """
    m = _metrics_of(row)
    for k in ("horizon", "label_h"):
        v = m.get(k)
        if v is None:
            continue
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if iv > 0:
            return iv
    mm = _VERSION_H_RE.search(str((row or {}).get("model_version") or ""))
    if mm:
        try:
            iv = int(mm.group(1))
        except (TypeError, ValueError):
            iv = 0
        if iv > 0:
            return iv
    hs = horizons_from_config(cfg)
    return hs[0] if len(hs) == 1 else None


def latest_horizon_models(store, cfg: dict | None = None,
                          profile: str | None = None,
                            regime: str | None = None,
                            compat=None) -> dict[int, dict]:
    """该轨（+regime）每个周期的**最新可用**模型：`{h: model_registry 行}`。

    只返回 `cfg["ml"]["horizons"]` 里配置的周期，且默认过滤 retired（退役 = 被
    同桶新代取代或被质量门拒）。多周期训练场景下 `train_multi_horizon` 会把本次
    产出的整组恢复为 active（见模块注释的"退役语义"坑）。
    """
    try:
        rows = store.models_timeline("lgb", regime=regime, profile=profile,
                                     include_retired=False)
    except TypeError:
        # 旧库/旧签名（不支持 profile/include_retired）——按老接口取，轨道过滤失效
        rows = store.models_timeline("lgb", regime=regime)
    newest: dict[int, dict] = {}
    for r in rows:                       # models_timeline 按 trained_at 升序 → 后写更新
        h = horizon_of_model(r, cfg)
        if h is None:
            continue
        newest[h] = r
    wanted = horizons_from_config(cfg)
    out: dict[int, dict] = {}
    for h in wanted:
        if h not in newest:
            continue
        r = newest[h]
        # 2026-10-27 04:00（Codex 指令 A3）：**每个周期用自己的期望 h** 做检查。
        # 审计复现：配置 [5,20] 时真实解析器把 v2/h5 与 v1/h20 一起送进预测
        # （即便 strict=true）—— 因为这里**从来没有做任何口径检查**。
        # 不能把 h5 机械改成 h20 来过检查；期望值就是该周期自己的 h。
        if compat is not None:
            try:
                ok, why = compat(r, h)
            except Exception as _e:  # noqa: BLE001
                logger.warning("多周期成员 %s 检查异常: %s",
                               r.get("model_version"), _e)
                ok, why = False, ["检查异常"]
            if not ok:
                logger.error("多周期入口排除成员 h=%d %s（%s）",
                             h, r.get("model_version"), ",".join(why))
                continue
        out[h] = r
    return out


def horizon_model_paths(store, cfg: dict | None = None,
                        profile: str | None = None,
                          regime: str | None = None,
                          compat=None) -> list[str]:
    """多周期集成用的模型文件路径（按周期升序）；不具备条件时返回 `[]`。

    返回 `[]` 的三种情形，语义都是"调用方走原来的单模型逻辑"：
      * `ml.horizons` 少于 2 个（未启用多周期）；
      * 某个周期没有可用模型（成员不齐 → 不做半吊子集成）；
      * 模型路径解析失败（文件缺失）。

    返回值长度 >= 2 时，调用方应直接
    `lgb_model.predict_ensemble(paths, features)`（本次不新写集成实现）。
    """
    hs = horizons_from_config(cfg)
    if len(hs) < MIN_HORIZONS_FOR_ENSEMBLE:
        return []
    rows = latest_horizon_models(store, cfg, profile=profile, regime=regime, compat=compat)
    data_dir = ((cfg or {}).get("paths") or {}).get("data_dir")
    out: list[str] = []
    for h in hs:
        row = rows.get(h)
        if row is None:
            logger.warning("多周期集成：h=%d 无可用模型（轨=%s regime=%s）→ 回退单模型",
                           h, profile or "-", regime or "-")
            return []
        p = registry.resolve_model_path(row.get("path"), data_dir)
        if not p or not Path(str(p)).exists():
            logger.warning("多周期集成：h=%d 模型文件缺失（%s）→ 回退单模型", h, p)
            return []
        out.append(str(p))
    return out


def _revive_horizon_versions(cfg: dict, versions: list[str],
                             profile: str | None = None) -> None:
    """把本次多周期产出的整组模型恢复 active。

    `register_model` 按 (kind, regime, profile) 退役同桶旧模型，而多周期的
    h5/h10/h20 同桶 → 训完只剩最后一个 active。这里把它们复原：它们是一起
    产出的相干模型组，不是"被取代的旧代"。（旧的上一代模型在本次第一次注册
    时已被退役，不会因复原而复活——只按 model_version 精确命中本组。）
    """
    versions = [v for v in versions if v]
    if not versions:
        return
    try:
        store = _open_store(cfg)
        ph = ",".join("?" * len(versions))
        # profile 一并限制：只命中本轨（profile=None 时靠 `profile IS NULL`；
        # SQLite 的 `IS ?` 对 NULL 同样成立，无需分支拼 SQL）
        store.execute(
            f"UPDATE model_registry SET status='active' WHERE kind='lgb' "
            f"AND profile IS ? AND model_version IN ({ph})",
            (profile, *versions))
        logger.info("多周期：已恢复整组 active（轨=%s，%s）",
                    profile or "-", ",".join(versions))
    except Exception as e:  # noqa: BLE001
        logger.warning("多周期：恢复 active 失败（不影响本次训练，但推理侧可能只"
                       "看到最后一个周期）: %s", e)
