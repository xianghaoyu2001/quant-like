"""板块双轨（profile）：科创板 / 普通A股 分轨的单一实现（2026-10-22）。

## 为什么要分轨

生产实证（2026-07-30~09-29，22 个决策日、8 万条预测，见 Lead 的 OOS 诊断）：

| 板块 | 逐日截面 IC | 十分位多空价差(20日) | top5 相对板块中位 alpha |
|---|---|---|---|
| 科创板 688/689 | **0.1045** | **+3.86pp** | **+5.86pp（95% 胜率）** |
| 创业板 300/301 | 0.0670 | +3.25pp | +2.95pp（50%） |
| 主板 | 0.0975 | +3.19pp | +2.16pp（50%） |

科创板的 alpha 最稳，但它的波动(Beta)也最高——用同一个模型、同一个仓位、
同一套止损同时服务两类风险特征完全不同的股票，等于让模型和风控互相折中。
旧实现对这件事只有两个补丁：`signals.max_star_frac`（候选只数占比，不是
持仓市值占比）与 `signals.board_pool_normalize`（按板块各自 rank 归一化，
反而制造"每板块必须有人"的偏差与正反馈）。两者都是双轨的劣化近似。

## 设计要点（为什么这样分不用改主键）

1. **轨 = 代码前缀的互斥划分**。一只股票只属于一个轨，因此轨间持仓天然
   不相交 → `paper_position` 的 `symbol` 主键无需改动，只需加 `profile`
   列用于查询分组。这是本次改造能保持低风险的关键。
2. **特征与轨无关**。`f_*` 逐股计算；全市场聚合特征（行业动量/行业状态/
   市场状态/指数相对）本来就是全市场 population 口径，与传入的股票池无关
   （`features.py` 的 `_build_ind_mom`/`_build_ind_state` 显式查全市场）。
   旧的 `f_cs_ind_*` 横截面分位列已于 2026-08-12 重写中移除。
   → **因此股票池与特征只需在并集上算一次**，轨只影响后段：模型选择、
   决策池、模拟盘账户、推送分组。这避免了"每轨各跑一遍"的链路翻倍与 OOM。
3. **退化为单轨**。`config.profiles` 缺失时 `is_legacy()` 为真，全部行为与
   改造前逐字节一致（`legacy` 轨 = 原 universe.boards 全量）——回滚只需
   删掉 profiles 段。
"""

from __future__ import annotations

import copy

# 科创板：688 主板一部分（688xxx 全部）、689（CDR）
STAR_BOARDS = ["688", "689"]
# 普通 A 股：沪市主板 600/601/603/605、深市主板 000/001/002/003、创业板 300/301/302
MAIN_BOARDS = ["600", "601", "603", "605", "000", "001", "002", "003",
               "300", "301", "302"]

DEFAULT_PROFILES: dict[str, dict] = {
    "star": {
        "label": "科创板",
        "boards": list(STAR_BOARDS),
        "account_name": "模拟盘-科创",
        "enabled": True,
    },
    "main": {
        "label": "普通A股",
        "boards": list(MAIN_BOARDS),
        "account_name": "模拟盘-主板",
        "enabled": True,
    },
}

LEGACY = "legacy"


def _deep_merge(base: dict, override: dict) -> dict:
    """深度合并（override 覆盖 base）。与 aiq.config._deep_merge 同语义，
    此处内联一份避免 aiq.config ↔ aiq.profiles 的循环导入。"""
    out = dict(base or {})
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def is_legacy(cfg: dict) -> bool:
    """未配置 profiles → 单轨兼容模式（行为与改造前一致）。"""
    return not (cfg or {}).get("profiles")


def profile_names(cfg: dict, include_disabled: bool = False) -> list[str]:
    """启用的轨名（保持配置顺序）。legacy 模式返回 ["legacy"]。"""
    profs = (cfg or {}).get("profiles") or {}
    if not profs:
        return [LEGACY]
    names = [n for n, v in profs.items()
             if include_disabled or bool((v or {}).get("enabled", True))]
    return names or [LEGACY]


def profile_spec(cfg: dict, name: str) -> dict:
    """单轨的声明（label/boards/account_name/enabled），含默认值兜底。"""
    if is_legacy(cfg) or name == LEGACY:
        uni = (cfg or {}).get("universe") or {}
        return {
            "label": "全部A股",
            "boards": [str(b) for b in (uni.get("boards") or [])],
            "account_name": ((cfg or {}).get("paper") or {}).get("account_name", "模拟盘"),
            "enabled": True,
        }
    profs = cfg.get("profiles") or {}
    spec = copy.deepcopy(DEFAULT_PROFILES.get(name, {}))
    spec.update(copy.deepcopy(profs.get(name) or {}))
    spec.setdefault("label", name)
    spec.setdefault("boards", [])
    spec.setdefault("account_name", f"模拟盘-{name}")
    spec.setdefault("enabled", True)
    return spec


def profile_cfg(cfg: dict, name: str) -> dict:
    """该轨生效的完整配置：基础 cfg 深合并 profiles.<name> 的分段覆盖。

    可覆盖段：signals / risk_rules / ml / llm / paper / universe / push。
    结果里带 `_profile` / `_profile_label`，供下游写库与推送标题使用。
    """
    out = copy.deepcopy(cfg)
    spec = profile_spec(cfg, name)
    for section in ("signals", "risk_rules", "ml", "llm", "paper",
                    "universe", "push"):
        ov = spec.get(section)
        if isinstance(ov, dict):
            out[section] = _deep_merge(out.get(section) or {}, ov)
    out["_profile"] = name
    out["_profile_label"] = spec.get("label", name)
    out["_profile_boards"] = list(spec.get("boards") or [])
    # initial_capital 可写在轨顶层（更直观）或 paper 段内（等价）
    _cap = spec.get("initial_capital")
    if _cap:
        out.setdefault("paper", {})
        out["paper"]["initial_capital"] = float(_cap)
    if spec.get("account_name"):
        out.setdefault("paper", {})
        out["paper"]["account_name"] = str(spec["account_name"])
    return out


def profile_of_symbol(sym: str, cfg: dict) -> str:
    """代码 → 轨名（前缀互斥；未命中时回退第一个轨）。"""
    s = str(sym).zfill(6)
    names = profile_names(cfg)
    if len(names) == 1:
        return names[0]
    for name in names:
        for b in profile_spec(cfg, name).get("boards") or []:
            if s.startswith(str(b)):
                return name
    # 未命中任何轨时回退到 main（"其余 A 股"的语义桶）而不是第一个轨——
    # 否则北交所 920 之类未纳入 universe 的代码会被错归到科创板。
    return "main" if "main" in names else names[0]


def filter_symbols(symbols, cfg: dict, name: str) -> list[str]:
    """按轨过滤股票池（legacy/无 boards 时原样返回）。"""
    boards = [str(b) for b in (profile_spec(cfg, name).get("boards") or [])]
    if is_legacy(cfg) or not boards:
        return [str(s).zfill(6) for s in symbols]
    pref = tuple(boards)
    return [str(s).zfill(6) for s in symbols if str(s).zfill(6).startswith(pref)]


def union_boards(cfg: dict) -> list[str]:
    """所有启用轨的 boards 并集（保持顺序去重）——用于并集股票池构建。"""
    if is_legacy(cfg):
        return [str(b) for b in ((cfg or {}).get("universe") or {}).get("boards") or []]
    out: list[str] = []
    for n in profile_names(cfg):
        for b in profile_spec(cfg, n).get("boards") or []:
            b = str(b)
            if b not in out:
                out.append(b)
    return out


def split_universe(universe: list[str], cfg: dict) -> dict[str, list[str]]:
    """并集股票池 → {轨名: 该轨股票}（保持入参顺序）。"""
    if is_legacy(cfg):
        return {LEGACY: [str(s).zfill(6) for s in universe]}
    buckets: dict[str, list[str]] = {n: [] for n in profile_names(cfg)}
    for s in universe:
        ss = str(s).zfill(6)
        buckets.setdefault(profile_of_symbol(ss, cfg), []).append(ss)
    return buckets


def has_column(store, table: str, column: str = "profile") -> bool:
    """表是否已有 profile 列（分轨迁移未跑时的旧库 → 走单轨兼容写库路径）。

    分轨改造要求所有写库点都能在"列还不存在"的库上继续工作（单元测试用
    `_SCHEMA` 建的内存库就没有该列），所以每个写库点都要先探测再决定 SQL。

    注意：`SqliteStore.query` 返回的是 **dict 列表**（不是 sqlite3.Row），
    因此必须按列名取值；`r[1]` 会抛 KeyError（探测被 try/except 吞掉后
    永远返回 False → 分轨写入静默退化，2026-10-23 实测踩到）。
    """
    try:
        for r in store.query(f'PRAGMA table_info("{table}")'):
            try:
                name = r["name"]
            except (KeyError, TypeError, IndexError):
                name = r[1]
            if name == column:
                return True
        return False
    except Exception:  # noqa: BLE001
        return False
