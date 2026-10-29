# -*- coding: utf-8 -*-
r"""审计修复验收器（preflight，**只读**）——逐条验收 2026-10-27 本轮审计修复是否真正生效。

## 为什么需要它

本项目反复踩过"改了代码 ≠ 修复生效""配置存在 ≠ 生效"的坑（AGENTS.md 第 6 节）。
本轮（2026-10-27）修复由多人并行落地：配置层（三份 YAML）、代码层
（walk_forward / eval 脚本 / 特征覆盖率门 / 引擎 / 纸面成交 / 风控）。人工核对
既慢又容易漏，本脚本把"是否生效"变成可重复运行的逐条断言。

## 只读

不写源码、不写配置、不写 DB、不跑重计算：只读取三份 YAML、源码文本，并调用
aiq.config.load_config() 读**生效配置**。可重复运行，无副作用。

## 状态语义（与 Lead 的并行修复协调约定一致）

    PASS     修复已落地，验收条件满足
    PENDING  修复尚未落地（源码/配置里找不到该修复的"着手痕迹"）——不是失败
    FAIL     已发现修复痕迹但验收条件不满足，或配置断言取值错误 → 退出码 1

配合同步进行中的修复：某项还没落地就标 PENDING（不红），一旦看到着手痕迹就不许
"半吊子"——判 FAIL。全部修复收口后可加 --strict：PENDING 也按失败处理（退出码 1）。

## 用法

    cd E:\ai-quant
    $env:PYTHONPATH='E:\ai-quant'
    & D:\ai-quant-data\venv\Scripts\python.exe scripts\preflight_audit_fixes.py
    # 只看配置层 / 只看代码层 / JSON 落盘 / 严格模式
    ... --layer config | --layer code | --json out.json | --strict

退出码：0=无 FAIL；1=有 FAIL（或 --strict 下有 PENDING）。

## 判定口径

- 配置层：load_config() 的**生效值**断言（schema 默认 + YAML 显式值合并后的结果），
  另断言 4 个死键已从三份 YAML 消失（repo / 便携 live / server）。
- 代码层：AST + 源码文本静态检查。每项都有"着手痕迹"判定：痕迹不存在 → PENDING；
  痕迹存在但结构/接线不满足 → FAIL（含"签名加了但没接线""schema 有键但无人消费"
  这类"改了没生效"的经典模式）。
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS = "PASS"
PENDING = "PENDING"
FAIL = "FAIL"
ALL_STATUSES = (PASS, PENDING, FAIL)
LAYER_CN = {"config": "配置层", "code": "代码层"}

REPO_CONFIG = ROOT / "config" / "config.yaml"
LIVE_CONFIG = Path(os.environ.get(
    "AIQ_LIVE_CONFIG", r"E:\aiq-portable\config\config.yaml"))
# 与 tests/test_config_contract.py 同源的"三份配置"：repo / 便携 live / 服务器
SERVER_CONFIG_CANDIDATES = (
    Path(os.environ.get("AIQ_SERVER_CONFIG", r"E:\aiq-portable\config_server.yaml")),
    ROOT / "ops" / "config_server.yaml",
)

# 本轮审计要求从三份 YAML 删除的死键（schema 默认里是否保留不在此检查范围）
DEAD_KEYS = (
    "ml.retrain_weekly",
    "ml.min_bars",
    "ml.history_min_bars",
    "push.include_reasons",
)


def _ensure_utf8_stdio() -> None:
    """Windows 管道默认用 locale 编码（cp936），中文会乱码→显式改 UTF-8。

    pytest 的 capture 对象没有 reconfigure → 静默跳过（不影响测试）。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def _num(v: object) -> float:
    """数值化；bool 不算数值（True 不能被当成 1 通过阈值断言）。"""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return float("nan")
    return float(v)


# 配置层期望：(路径, 谓词, 期望的人类可读描述)
# 谓词写的是"满足即 PASS"。
CONFIG_EXPECT = (
    ("ml.min_ic", lambda v: _num(v) >= 0.05 - 1e-12, ">= 0.05"),
    ("ml.min_test_days", lambda v: _num(v) == 60, "== 60"),
    ("ml.min_critical_coverage", lambda v: abs(_num(v) - 0.5) < 1e-12, "== 0.5"),
    # 2026-10-27 E1 实验（部署文件并入最近 ~10 个月数据）**不显著更好**：
    # Top5 Δalpha −0.465% / t=−1.29、Top10 +0.532% / t=+1.19（均未过 HAC 显著线）
    # → 保持 deploy_refit_all=false（_eval 产物保留诚实 OOS，不做部署全量回灌）。
    ("ml.deploy_refit_all", lambda v: v is False, "is False"),
    ("ml.label_board_neutral", lambda v: v is False, "is False"),
    # 2026-10-29 低本金落地配置（用户决定：3 万本金、万0.86+免五、集中持仓）：
    # k=4 / 单只 25% / 最多 4 只；4 只 × 25% 覆盖 100% 资金（max_frac 30% 仅作整手机动上限）。
    ("signals.top_k_recommend", lambda v: _num(v) == 4, "== 4"),
    ("profiles.main.signals.position_frac",
     lambda v: abs(_num(v) - 0.25) < 1e-12, "== 0.25"),
    ("profiles.main.signals.max_frac", lambda v: _num(v) <= 0.35 + 1e-12, "<= 0.35"),
    ("profiles.main.risk_rules.max_positions", lambda v: _num(v) == 4, "== 4"),
    ("backtest.cap_new_opens", lambda v: v is False, "is False"),
    ("backtest.live_universe_parity", lambda v: v is True, "is True"),
    ("data.qfq_backfill_days", lambda v: _num(v) == 90, "== 90"),
)


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def _result(check_id: str, layer: str, title: str, expected: str,
            actual: str, status: str, detail: str = "") -> dict:
    """统一检查结果结构（可 JSON 序列化）。"""
    if status not in ALL_STATUSES:  # 防御：验收器自己不许产出非法状态
        raise ValueError("非法状态: %r" % (status,))
    return {"id": check_id, "layer": layer, "title": title,
            "expected": str(expected), "actual": str(actual),
            "status": status, "detail": str(detail or "")}


def _flatten(d: object, prefix: str = "") -> dict:
    out: dict = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, "%s%s." % (prefix, k)))
    elif prefix:
        out[prefix[:-1]] = d
    return out


def _yaml_files() -> list:
    """三份配置（名称, 路径）；server 按候选顺序取第一个存在的。"""
    srv = next((p for p in SERVER_CONFIG_CANDIDATES if p.exists()),
               SERVER_CONFIG_CANDIDATES[-1])
    return [("repo", REPO_CONFIG), ("live", LIVE_CONFIG), ("server", srv)]


def _load_yaml_flat(path: Path) -> tuple:
    """读 YAML → (扁平 dict | None, 错误说明)。不抛异常。"""
    if not path.exists():
        return None, "文件不存在: %s" % path
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as e:  # noqa: BLE001 —— 解析失败属于"无法验收"
        return None, "解析失败 %s: %s" % (type(e).__name__, e)
    if not isinstance(data, dict):
        return None, "顶层不是 mapping"
    return _flatten(data), ""


def _yaml_all() -> dict:
    out: dict = {}
    for name, p in _yaml_files():
        flat, err = _load_yaml_flat(p)
        out[name] = {"path": str(p), "flat": flat, "error": err}
    return out


def _read_text(rel: str):
    """读仓库内源码文本；文件缺失返回 None（由调用方判 FAIL）。"""
    p = ROOT / rel
    try:
        return p.read_text(encoding="utf-8")
    except OSError:
        return None


def _runtime_config() -> tuple:
    """load_config() → (生效配置 | None, 配置路径, 错误说明)。"""
    try:
        from aiq.config import CONFIG_PATH, load_config
        return load_config(), str(CONFIG_PATH), ""
    except Exception as e:  # noqa: BLE001
        return None, "", "%s: %s" % (type(e).__name__, e)


def _func_node(src: str, name: str):
    """在模块顶层找函数 AST 节点；找不到/语法错误返回 None。"""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == name:
            return node
    return None


def _func_source(src: str, node) -> str:
    """函数源码文本（优先 ast 精确切片，失败回退行号切片）。"""
    try:
        seg = ast.get_source_segment(src, node)
    except Exception:  # noqa: BLE001
        seg = None
    if seg:
        return seg
    lines = src.splitlines()
    start = max(int(getattr(node, "lineno", 1)) - 1, 0)
    end = int(getattr(node, "end_lineno", start + 1))
    return "\n".join(lines[start:end])


def _assigned_dict_keys(node, var_name: str) -> set:
    """函数体内 var_name = {...} / var_name: dict = {...} 的字符串键集合。"""
    keys: set = set()
    for sub in ast.walk(node):
        targets, value = [], None
        if isinstance(sub, ast.Assign):
            targets, value = sub.targets, sub.value
        elif isinstance(sub, ast.AnnAssign):
            targets, value = [sub.target], sub.value
        if value is None or not isinstance(value, ast.Dict):
            continue
        if not any(isinstance(t, ast.Name) and t.id == var_name for t in targets):
            continue
        for k in value.keys:
            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                keys.add(k.value)
    return keys


# ---------------------------------------------------------------------------
# 配置层检查
# ---------------------------------------------------------------------------

def config_value_checks() -> list:
    """12 个生效配置断言（load_config 合并 schema 默认后的值）+ 加载冒烟。"""
    cfg, src, err = _runtime_config()
    rows: list = []
    yamls = _yaml_all()
    if cfg is None:
        rows.append(_result(
            "config/load_config", "config", "load_config() 可加载",
            "返回 dict", "异常: %s" % err, FAIL, "配置无法加载，所有生效值断言不可用"))
        for key, _pred, exp in CONFIG_EXPECT:
            rows.append(_result(
                "config/%s" % key, "config", "%s %s" % (key, exp),
                exp, "load_config 不可用", PENDING, "load_config() 异常，无法断言"))
        return rows
    flat = _flatten(cfg)
    rows.append(_result(
        "config/load_config", "config", "load_config() 可加载",
        "返回 dict", "%d 个叶子键" % len(flat), PASS, "来源 %s" % src))
    for key, pred, exp in CONFIG_EXPECT:
        cid = "config/%s" % key
        if key not in flat:
            rows.append(_result(
                cid, "config", "%s %s" % (key, exp), exp, "<缺失>", PENDING,
                "schema/YAML 尚无此键（修复未落地）"))
            continue
        val = flat[key]
        try:
            ok = bool(pred(val))
        except Exception:  # noqa: BLE001
            ok = False
        explicit = []
        for name in ("repo", "live", "server"):
            info = yamls.get(name) or {}
            f = info.get("flat")
            explicit.append("%s=%s" % (
                name, "yes" if f is not None and key in f else "no"))
        detail = "load_config 来源 %s；YAML 显式: %s" % (src, ", ".join(explicit))
        rows.append(_result(
            cid, "config", "%s %s" % (key, exp), exp, repr(val),
            PASS if ok else FAIL, detail))
    return rows


def dead_key_checks() -> list:
    """4 个死键必须已从三份 YAML 消失。仍存在 → PENDING（修复未落地），不红。"""
    yamls = _yaml_all()
    rows: list = []
    for key in DEAD_KEYS:
        cid = "config/dead_key/%s" % key
        present = [n for n in ("repo", "live", "server")
                   if (yamls.get(n) or {}).get("flat") is not None
                   and key in (yamls[n]["flat"] or {})]
        unreadable = [n for n in ("repo", "live", "server")
                      if (yamls.get(n) or {}).get("flat") is None]
        if present:
            where = "; ".join("%s=%s" % (n, yamls[n]["path"]) for n in present)
            rows.append(_result(
                cid, "config", "死键 %s 已从三个 YAML 移除" % key,
                "三份 YAML 均不存在", "仍存在于 %s" % ",".join(present), PENDING,
                "修复未落地/未清理：%s" % where))
        elif unreadable:
            rows.append(_result(
                cid, "config", "死键 %s 已从三个 YAML 移除" % key,
                "三份 YAML 均不存在", "YAML 不可读: %s" % ",".join(unreadable),
                PENDING, "部分配置无法读取，暂不能断言"))
        else:
            rows.append(_result(
                cid, "config", "死键 %s 已从三个 YAML 移除" % key,
                "三份 YAML 均不存在", "三份 YAML 均无此键", PASS,
                "; ".join("%s=%s" % (n, (yamls.get(n) or {}).get("path"))
                          for n in ("repo", "live", "server"))))
    return rows


# ---------------------------------------------------------------------------
# 代码层检查（静态）
# ---------------------------------------------------------------------------

def code_lgb_metrics_contract() -> dict:
    """1) lgb_model.train 的 metrics 必须写 feature_contract_version（AST 检查）。"""
    cid = "code/lgb_model_metrics_contract"
    title = "lgb_model.train 的 metrics 含 feature_contract_version"
    src = _read_text("aiq/ml/lgb_model.py")
    if src is None:
        return _result(cid, "code", title, "metrics 写该键", "文件缺失", FAIL)
    node = _func_node(src, "train")
    if node is None:
        return _result(cid, "code", title, "metrics 写该键",
                       "未找到 lgb_model.train", PENDING,
                       "模块结构变化或修复未落地")
    keys = _assigned_dict_keys(node, "metrics")
    if "feature_contract_version" in keys:
        return _result(cid, "code", title, "metrics 写该键",
                       "metrics 含 feature_contract_version", PASS,
                       "metrics 键数 %d" % len(keys))
    # 注意：artifact 里的 feature_contract_version 是**本轮修复之前就有**的字段，
    # 不能当"着手痕迹"（否则"完全没改"的旧代码会被误判 FAIL）。本轮修复的痕迹是
    # "训练即写入 metrics" 的改动（代码注释/说明）。
    _low = src.lower()
    marker = (("训练即写入" in src)
              or ("training writes metrics" in _low)
              or ("db metrics" in _low)
              or ("metrics 写 feature_contract_version" in src))
    if marker:
        return _result(cid, "code", title, "metrics 写该键",
                       "artifact 有写但 metrics 无", FAIL,
                       "已见修复痕迹但 metrics 仍未写：兼容门读 DB 会判缺契约")
    return _result(cid, "code", title, "metrics 写该键",
                   "metrics 未见该键且无修复痕迹", PENDING, "修复未落地")


def code_paper_sell_before_buy() -> dict:
    """2) paper/live.execute_recommendations 必须先卖后买（卖单排在买单前）。"""
    cid = "code/paper_sell_before_buy"
    title = "paper/live.execute_recommendations 先卖后买"
    src = _read_text("aiq/paper/live.py")
    if src is None:
        return _result(cid, "code", title, "卖单排在买单前", "文件缺失", FAIL)
    node = _func_node(src, "execute_recommendations")
    if node is None:
        return _result(cid, "code", title, "卖单排在买单前",
                       "未找到 execute_recommendations", PENDING)
    fsrc = _func_source(src, node)
    # 引号不敏感：真实代码用双引号，单引号写法也要能识别（防重写后检测失效）
    _m_sell = re.search(r"""==\s*["']sell["']""", fsrc)
    _m_buy = re.search(r"""!=\s*["']sell["']""", fsrc)
    i_sell = _m_sell.start() if _m_sell else -1
    i_buy = _m_buy.start() if _m_buy else -1
    raw_loop = bool(re.search(r"for\s+rec\s+in\s+recommendations\b", fsrc))
    ordered_loop = bool(re.search(
        r"for\s+rec\s+in\s+(?:_ordered|ordered|_recs_ordered)\b", fsrc))
    ok = (0 <= i_sell < i_buy) and not raw_loop
    landed = (("_ordered" in fsrc) or ("先卖后买" in src)
              or ("sell before buy" in src.lower()))
    actual = ("sell 过滤位置=%d, buy 过滤位置=%d, 循环有序表=%s, 仍遍历原始列表=%s"
              % (i_sell, i_buy, ordered_loop, raw_loop))
    if ok and ordered_loop:
        return _result(cid, "code", title, "卖单排在买单前", actual, PASS,
                       "满仓换仓时卖出释放现金后再买入")
    # raw_loop=True 是旧实现本来的形态，不是"修复痕迹"——只有真见到改动迹象
    # （_ordered 变量 / 先卖后买注释）才允许判 FAIL，否则 PENDING。
    if landed:
        return _result(cid, "code", title, "卖单排在买单前", actual, FAIL,
                       "已见先卖后买痕迹但结构不满足（防止改了没生效）")
    return _result(cid, "code", title, "卖单排在买单前", actual, PENDING,
                   "修复未落地（仍按调用方列表顺序撮合，买单可能排在卖单前）")


def code_risk_rules_bought_today() -> dict:
    """3) risk_rules.holdings_rebalance_sell 签名含 bought_today 且被调用方接线。"""
    cid = "code/risk_rules_bought_today"
    title = "risk_rules.holdings_rebalance_sell 支持 bought_today 且已接线"
    src = _read_text("aiq/signals/risk_rules.py")
    if src is None:
        return _result(cid, "code", title, "签名+接线", "文件缺失", FAIL)
    node = _func_node(src, "holdings_rebalance_sell")
    if node is None:
        return _result(cid, "code", title, "签名+接线",
                       "未找到 holdings_rebalance_sell", PENDING)
    args = [a.arg for a in list(node.args.args) + list(node.args.kwonlyargs)]
    fsrc = _func_source(src, node)
    used = fsrc.count("bought_today") >= 2
    caller = _read_text("aiq/pipeline/stages/aggregate.py") or ""
    wired = "bought_today=" in caller
    actual = "签名含 bought_today=%s, 函数内使用=%s, 调用方接线=%s" % (
        "bought_today" in args, used, wired)
    if "bought_today" not in args:
        if wired:
            return _result(cid, "code", title, "签名+接线", actual, FAIL,
                           "调用方已传 bought_today 但签名没有 → TypeError/修复失效")
        return _result(cid, "code", title, "签名+接线", actual, PENDING,
                       "修复未落地")
    if used and wired:
        return _result(cid, "code", title, "签名+接线", actual, PASS,
                       "当日买入的持仓不再生成替换卖出")
    return _result(cid, "code", title, "签名+接线", actual, FAIL,
                   "签名有了但%s" % ("函数内未使用" if not used else "调用方未接线"))


def code_engine_cap_new_opens() -> dict:
    """4) backtest/engine.py 的新开仓截断受 cap_new_opens 控制（默认保留旧行为）。"""
    cid = "code/engine_cap_new_opens"
    title = "backtest/engine.py 有 cap_new_opens 分支"
    src = _read_text("aiq/backtest/engine.py")
    schema = _read_text("aiq/config_schema.py") or ""
    if src is None:
        return _result(cid, "code", title, "cap_new_opens 控制新开仓截断",
                       "文件缺失", FAIL)
    in_schema = "cap_new_opens" in schema
    if "cap_new_opens" not in src:
        if in_schema:
            return _result(cid, "code", title, "cap_new_opens 控制新开仓截断",
                           "schema 有键但引擎未消费", FAIL,
                           "配置存在≠生效：引擎仍无条件用 max_drop 截断新开仓")
        return _result(cid, "code", title, "cap_new_opens 控制新开仓截断",
                       "未见该键", PENDING, "修复未落地")
    guarded = bool(re.search(r"if\s+[^\n]*_max_drop[^\n]*cap_new_opens", src)) \
        or bool(re.search(r"if\s+[^\n]*cap_new_opens", src))
    trunc = bool(re.search(r"_new\s*=\s*_new\[:\s*_max_drop\s*\]", src))
    actual = "引擎消费该键=%s, 截断仍在=%s, 受该键门控=%s, schema 有键=%s" % (
        True, trunc, guarded, in_schema)
    if guarded and trunc and in_schema:
        return _result(cid, "code", title, "cap_new_opens 控制新开仓截断",
                       actual, PASS,
                       "cap_new_opens=false 时新开仓不再被 max_drop 截断")
    return _result(cid, "code", title, "cap_new_opens 控制新开仓截断",
                   actual, FAIL, "已见修复痕迹但门控结构不完整")


def code_walk_forward_label_buffer() -> dict:
    """5) walk_forward 可用性门走 label_terminal / train_end 推进 h+1 交易日。"""
    cid = "code/walk_forward_label_buffer"
    title = "walk_forward._buffer_available 走 label_terminal / h+1"
    src = _read_text("aiq/ml/walk_forward.py")
    schema = _read_text("aiq/config_schema.py") or ""
    if src is None:
        return _result(cid, "code", title, "标签成熟期 + 1 交易日门",
                       "文件缺失", FAIL)
    node = _func_node(src, "_buffer_available")
    if node is None:
        return _result(cid, "code", title, "标签成熟期 + 1 交易日门",
                       "未找到 _buffer_available", PENDING)
    fsrc = _func_source(src, node)
    has_terminal = "label_terminal" in fsrc
    has_advance = "advance_trade_days" in fsrc
    h_plus = bool(re.search(r"label_h[^\n]*embargo|embargo[^\n]*label_h", fsrc))
    plus_one = bool(re.search(r"advance_trade_days\(\s*term\s*,\s*1\s*\)", fsrc))
    key = "legacy_model_buffer" in schema
    # schema 先加键、walk_forward 未消费 → 也算着手痕迹（"配置存在≠生效"要抓出来）
    legacy = ("legacy_model_buffer" in src) or ("legacy_buffer" in fsrc) or key
    pnode = _func_node(src, "predict_walk_forward")
    pfsrc = _func_source(src, pnode) if pnode is not None else ""
    wired = ("legacy_model_buffer" in pfsrc) and ("legacy_buffer=" in pfsrc)
    actual = ("label_terminal=%s, 推进h+embargo=%s, +1交易日=%s, 旧口径开关=%s, "
              "调用链透传=%s, schema键=%s"
              % (has_terminal, h_plus, plus_one, legacy, wired, key))
    if not legacy:
        return _result(cid, "code", title, "标签成熟期 + 1 交易日门",
                       actual, PENDING, "修复未落地（仍是 embargo=1 旧口径）")
    if has_terminal and has_advance and h_plus and plus_one and wired and key:
        return _result(cid, "code", title, "标签成熟期 + 1 交易日门",
                       actual, PASS,
                       "严格口径默认生效；legacy_model_buffer=true 可复现旧回测")
    return _result(cid, "code", title, "标签成熟期 + 1 交易日门",
                   actual, FAIL, "已见修复痕迹但门控/接线不完整")


def code_eval_model_quality_horizon() -> dict:
    """6a) eval_model_quality.py 不得硬编码 H=5，必须取 cfg ml.label_h。"""
    cid = "code/eval_model_quality_horizon"
    title = "eval_model_quality.py 的 H 取 cfg.ml.label_h（无 H=5 硬编码）"
    src = _read_text("scripts/eval_model_quality.py")
    if src is None:
        return _result(cid, "code", title, "H 从 cfg ml.label_h 读取",
                       "文件缺失", FAIL)
    hard = re.search(r"(?m)^\s*H\s*=\s*5\s*(?:#.*)?$", src) is not None
    from_cfg = re.search(
        r"(?m)^\s*H\s*=\s*int\(\s*cfg\[.*label_h", src) is not None
    marker = any(k in src for k in ("task-12 D1", "审计 A1", "D1（审计"))
    actual = "H=5 硬编码=%s, H 取 cfg.label_h=%s, 修复标记=%s" % (
        hard, from_cfg, marker)
    if hard and not marker:
        return _result(cid, "code", title, "H 从 cfg ml.label_h 读取",
                       actual, PENDING, "修复未落地（仍用 5 日标签评 20 日模型）")
    if hard and marker:
        return _result(cid, "code", title, "H 从 cfg ml.label_h 读取",
                       actual, FAIL, "已见修复痕迹但 H=5 仍在")
    if from_cfg:
        return _result(cid, "code", title, "H 从 cfg ml.label_h 读取",
                       actual, PASS, "评估 horizon 与生产 label_h 同源")
    return _result(cid, "code", title, "H 从 cfg ml.label_h 读取",
                   actual, PENDING if not marker else FAIL,
                   "H 来源未确认" if not marker else "已见修复痕迹但来源不对")


def code_eval_model_quality_full_sample() -> dict:
    """6a-补) eval_model_quality.py 的 --max-symbols 默认 0=全量（D2）。"""
    cid = "code/eval_model_quality_full_sample"
    title = "eval_model_quality.py 默认全量样本（--max-symbols 0）"
    src = _read_text("scripts/eval_model_quality.py")
    if src is None:
        return _result(cid, "code", title, "--max-symbols 默认 0", "文件缺失", FAIL)
    m = re.search(r'"--max-symbols",\s*type=int,\s*default=(\d+)', src)
    if m is None:
        return _result(cid, "code", title, "--max-symbols 默认 0",
                       "未找到参数定义", PENDING, "修复未落地")
    default = int(m.group(1))
    return _result(cid, "code", title, "--max-symbols 默认 0",
                   "default=%d" % default, PASS if default == 0 else FAIL,
                   "全量样本截面与生产同分布" if default == 0
                   else "默认仍截断样本 → 截面失真")


def code_eval_windows_cost() -> dict:
    """6b) eval_windows.py 的 COST 从 config.backtest 推导（不硬编码 0.0016）。"""
    cid = "code/eval_windows_cost"
    title = "eval_windows.py COST 从 config.backtest 推导"
    src = _read_text("scripts/eval_windows.py")
    if src is None:
        return _result(cid, "code", title, "COST 由成本配置推导", "文件缺失", FAIL)
    # 注意：修复注释里会提到"旧实现硬编码 COST=0.0016"——必须是**行首赋值**才算代码
    hard = re.search(r"(?m)^\s*COST\s*=\s*0\.0016\b", src) is not None
    from_cfg = ("commission_rate" in src) and (
        "cost_rate" in src or "COST" in src)
    marker = any(k in src for k in ("task-12 D3", "审计 A3", "D3（审计",
                                    "commission_rate"))
    actual = "硬编码 0.0016=%s, 从配置推导=%s, 修复标记=%s" % (
        hard, from_cfg, marker)
    if hard and not marker:
        return _result(cid, "code", title, "COST 由成本配置推导",
                       actual, PENDING, "修复未落地（0.0016 低估生产 0.0030 约 1.9x）")
    if hard and marker:
        return _result(cid, "code", title, "COST 由成本配置推导",
                       actual, FAIL, "已见修复痕迹但仍硬编码 0.0016")
    if from_cfg:
        return _result(cid, "code", title, "COST 由成本配置推导",
                       actual, PASS, "与 eval_ab / 生产同一成本口径")
    return _result(cid, "code", title, "COST 由成本配置推导",
                   actual, PENDING if not marker else FAIL,
                   "成本来源未确认")


def code_eval_windows_median_benchmark() -> dict:
    """6b-补) eval_windows.py benchmark 用**中位数**而非均值（D3）。"""
    cid = "code/eval_windows_median_benchmark"
    title = "eval_windows.py benchmark 用中位数（非均值）"
    src = _read_text("scripts/eval_windows.py")
    if src is None:
        return _result(cid, "code", title, "基准用中位数", "文件缺失", FAIL)
    has_median = "median" in src
    cost_fixed = re.search(r"(?m)^\s*COST\s*=\s*0\.0016\b", src) is not None
    marker = any(k in src for k in ("task-12 D3", "审计 A3", "D3（审计"))
    # 任何 D3 着手痕迹（成本已从配置推导 / 修复标记）都说明文件被改过；此时仍无
    # 中位数 → FAIL。完全没动（仍硬编码 COST、无痕迹）→ PENDING。
    touched = marker or ("commission_rate" in src) or ("cost_rate_from_cfg" in src)
    actual = "出现 median=%s, 仍硬编码 COST=%s, D3 痕迹=%s" % (
        has_median, cost_fixed, touched)
    if has_median:
        return _result(cid, "code", title, "基准用中位数", actual, PASS,
                       "与 eval_holdout 的 median 基准同口径")
    if touched:
        return _result(cid, "code", title, "基准用中位数", actual, FAIL,
                       "已见 D3 修复痕迹但基准仍非中位数（均值被极端收益主导）")
    return _result(cid, "code", title, "基准用中位数", actual, PENDING,
                   "修复未落地（均值被极端收益主导）")


def code_eval_ab_buyability_filter() -> dict:
    """6c) eval_ab.py 面板剔除"买不到"样本（次日一字涨停，broker.py:87 口径）。"""
    cid = "code/eval_ab_buyability_filter"
    title = "eval_ab.py 有涨停不可买过滤"
    src = _read_text("scripts/eval_ab.py")
    if src is None:
        return _result(cid, "code", title, "剔除次日一字涨停样本",
                       "文件缺失", FAIL)
    has_limit = "limit_up" in src
    has_rule = bool(re.search(
        r"open\s*>=\s*[^\n]*limit_up|limit_up\s*-\s*1e-3|>=\s*limit_up",
        src)) or bool(re.search(r"不可买|买不到|一字涨停|unbuyable", src))
    fallback = ("prev_close" in src) and (
        "warning" in src.lower() or "logger.warning" in src)
    marker = has_limit or bool(re.search(r"不可买|买不到|一字涨停|unbuyable", src))
    actual = "limit_up 列=%s, 判定规则=%s, close/prev_close 回退+WARNING=%s" % (
        has_limit, has_rule, fallback)
    if not marker:
        return _result(cid, "code", title, "剔除次日一字涨停样本",
                       actual, PENDING, "修复未落地（面板无买入可行性过滤）")
    if has_limit and has_rule:
        return _result(cid, "code", title, "剔除次日一字涨停样本",
                       actual, PASS, "与 broker.py:87 同口径")
    if has_rule and not has_limit:
        return _result(cid, "code", title, "剔除次日一字涨停样本",
                       actual, PASS if fallback else FAIL,
                       "无 limit_up 列时按 close/prev_close 判定（需 WARNING）"
                       if fallback else "回退判定缺 WARNING 提示")
    return _result(cid, "code", title, "剔除次日一字涨停样本",
                   actual, FAIL, "已见过滤痕迹但判定规则不完整")


def code_eval_ab_fail_closed() -> dict:
    """6d) eval_ab.py 缺列护栏 fail-closed：读不出模型列集 → 拒绝评估（不再放行）。

    2026-10-27 实测陷阱：修复注释里会写"旧实现 lower_bound=False……"，所以不能靠
    grep "fail-closed / 无法读取模型列集"判 PASS——必须同时证明三件事：
      ① 读不出列集的分支置 lower_bound=True；
      ② 旧 fail-open 分支（lower_bound=False）已消失；
      ③ 判定逻辑 compare_reports 真的消费 lower_bound（跨文件接线，防"改了没生效"）。
    """
    cid = "code/eval_ab_fail_closed"
    title = "eval_ab.py 缺列护栏 fail-closed"
    src = _read_text("scripts/eval_ab.py")
    if src is None:
        return _result(cid, "code", title, "读不出列集拒绝评估", "文件缺失", FAIL)
    node = _func_node(src, "evaluate_model")
    if node is None:
        return _result(cid, "code", title, "读不出列集拒绝评估",
                       "未找到 evaluate_model", PENDING)
    fsrc = _func_source(src, node)
    branch_closed = bool(re.search(
        r"""["']lower_bound["']\s*:\s*True""", fsrc))
    old_failopen = bool(re.search(
        r"""["']lower_bound["']\s*:\s*False""", fsrc))
    hold = _read_text("aiq/ml/eval_holdout.py") or ""
    cnode = _func_node(hold, "compare_reports")
    hold_fsrc = _func_source(hold, cnode) if cnode is not None else ""
    consumed = "lower_bound" in hold_fsrc
    marker = ("fail-closed" in src) or ("fail_closed" in src)
    actual = ("读不出分支 lower_bound=True=%s, 旧 fail-open(lower_bound=False)=%s, "
              "compare_reports 消费 lower_bound=%s, fail-closed 标记=%s"
              % (branch_closed, old_failopen, consumed, marker))
    if old_failopen:
        if marker or branch_closed:
            return _result(cid, "code", title, "读不出列集拒绝评估", actual, FAIL,
                           "已见修复痕迹但旧 fail-open 分支仍在"
                           "（读不出列集被当成 0 缺列放行）")
        return _result(cid, "code", title, "读不出列集拒绝评估", actual, PENDING,
                       "修复未落地（读不出列集仍被当成 0 缺列放行）")
    if not branch_closed and not marker:
        return _result(cid, "code", title, "读不出列集拒绝评估", actual, PENDING,
                       "修复未落地")
    if branch_closed and consumed:
        return _result(cid, "code", title, "读不出列集拒绝评估", actual, PASS,
                       "读不出契约 → lower_bound=True → compare_reports 判 INVALID")
    return _result(cid, "code", title, "读不出列集拒绝评估", actual, FAIL,
                   "已见修复痕迹但接线不完整（lower_bound 未被判定逻辑消费）")


def code_features_coverage_gate() -> dict:
    """7) aiq/pipeline/stages/features.py 有关键列覆盖率门（A2）。"""
    cid = "code/features_coverage_gate"
    title = "features 阶段有关键列覆盖率门"
    src = _read_text("aiq/pipeline/stages/features.py")
    pipe = _read_text("aiq/features/pipeline.py") or ""
    if src is None:
        return _result(cid, "code", title, "覆盖率不足告警/中止",
                       "文件缺失", FAIL)
    has_cols = "CRITICAL_COVERAGE_COLS" in pipe
    has_helper = "def _critical_coverage" in src
    n_calls = len(re.findall(r"_critical_coverage\(", src))
    has_thr = "min_critical_coverage" in src
    has_fatal = "critical_coverage_fatal" in src
    logs = "logger.error" in src
    marker = has_thr or has_helper or ("critical_coverage" in src)
    actual = ("关键列清单=%s, 检查函数=%s, 调用次数=%d, 阈值键=%s, 致命开关=%s, "
              "ERROR 日志=%s"
              % (has_cols, has_helper, n_calls, has_thr, has_fatal, logs))
    if not marker:
        return _result(cid, "code", title, "覆盖率不足告警/中止",
                       actual, PENDING, "修复未落地")
    ok = has_cols and has_helper and n_calls >= 2 and has_thr and has_fatal and logs
    return _result(cid, "code", title, "覆盖率不足告警/中止",
                   actual, PASS if ok else FAIL,
                   "覆盖率不足 → ERROR + app_state 告警，可配致命" if ok
                   else "已见修复痕迹但检查/接线不完整")


CODE_CHECKS = (
    ("code/lgb_model_metrics_contract", "lgb_model.train metrics 契约版本",
     code_lgb_metrics_contract),
    ("code/paper_sell_before_buy", "paper 先卖后买",
     code_paper_sell_before_buy),
    ("code/risk_rules_bought_today", "risk_rules bought_today",
     code_risk_rules_bought_today),
    ("code/engine_cap_new_opens", "engine cap_new_opens",
     code_engine_cap_new_opens),
    ("code/walk_forward_label_buffer", "walk_forward 标签成熟期门",
     code_walk_forward_label_buffer),
    ("code/eval_model_quality_horizon", "eval_model_quality H=label_h",
     code_eval_model_quality_horizon),
    ("code/eval_model_quality_full_sample", "eval_model_quality 全量样本",
     code_eval_model_quality_full_sample),
    ("code/eval_windows_cost", "eval_windows COST 从配置",
     code_eval_windows_cost),
    ("code/eval_windows_median_benchmark", "eval_windows 中位数基准",
     code_eval_windows_median_benchmark),
    ("code/eval_ab_buyability_filter", "eval_ab 涨停不可买过滤",
     code_eval_ab_buyability_filter),
    ("code/eval_ab_fail_closed", "eval_ab 缺列 fail-closed",
     code_eval_ab_fail_closed),
    ("code/features_coverage_gate", "features 关键列覆盖率门",
     code_features_coverage_gate),
)


def code_checks() -> list:
    """跑全部代码层检查；单个检查器异常 → FAIL（验收器自身缺陷必须暴露）。"""
    rows: list = []
    for cid, title, fn in CODE_CHECKS:
        try:
            rows.append(fn())
        except Exception as e:  # noqa: BLE001
            rows.append(_result(
                cid, "code", title, "检查器正常执行",
                "检查器异常 %s: %s" % (type(e).__name__, e), FAIL,
                "验收器自身缺陷，请修 scripts/preflight_audit_fixes.py"))
    return rows


# ---------------------------------------------------------------------------
# 汇总 / 输出 / CLI
# ---------------------------------------------------------------------------

def collect_checks(layers: tuple = ("config", "code")) -> list:
    rows: list = []
    if "config" in layers:
        rows.extend(config_value_checks())
        rows.extend(dead_key_checks())
    if "code" in layers:
        rows.extend(code_checks())
    return rows


def summarize(checks: list) -> dict:
    counts = {s: 0 for s in ALL_STATUSES}
    for c in checks:
        st = c.get("status", FAIL)
        counts[st] = counts.get(st, 0) + 1
    return counts


def exit_code(checks: list, strict: bool = False) -> int:
    """0=无 FAIL；1=有 FAIL（--strict 下 PENDING 也算失败）。"""
    counts = summarize(checks)
    if counts.get(FAIL, 0):
        return 1
    if strict and counts.get(PENDING, 0):
        return 1
    return 0


def render(checks: list) -> None:
    yamls = _yaml_all()
    print("=" * 118)
    print("审计修复验收器（scripts/preflight_audit_fixes.py）  "
          + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 118)
    print("配置来源: %s"
          % (os.environ.get("AIQ_CONFIG") or (ROOT / "config" / "config.yaml")))
    print("YAML 检查: " + " | ".join(
        "%s=%s" % (n, (yamls.get(n) or {}).get("path"))
        for n in ("repo", "live", "server")))
    for layer in ("config", "code"):
        rows = [c for c in checks if c.get("layer") == layer]
        if not rows:
            continue
        print("\n[%s]（%d 项）" % (LAYER_CN.get(layer, layer), len(rows)))
        print("-" * 118)
        for c in rows:
            print("  %-7s %-46s 期望: %s"
                  % (c["status"], c["id"], c["expected"]))
            print("  %-7s %-46s 实际: %s" % ("", "", c["actual"]))
            if c.get("detail") and c["status"] != PASS:
                print("  %-7s %-46s 说明: %s" % ("", "", c["detail"]))
    counts = summarize(checks)
    print("\n" + "=" * 118)
    print("汇总: PASS=%d  PENDING=%d  FAIL=%d"
          % (counts.get(PASS, 0), counts.get(PENDING, 0), counts.get(FAIL, 0)))
    fails = [c for c in checks if c["status"] == FAIL]
    pend = [c for c in checks if c["status"] == PENDING]
    if fails:
        print("FAIL 明细：")
        for c in fails:
            print("  - %s: 期望 %s / 实际 %s"
                  % (c["id"], c["expected"], c["actual"]))
    if pend:
        print("PENDING（修复尚未落地，不计失败）："
              + ", ".join(c["id"] for c in pend))
    if fails:
        print("RESULT: FAIL（退出码 1）")
    elif pend:
        print("RESULT: PENDING（无 FAIL，退出码 0；全部修复收口后可用 --strict）")
    else:
        print("RESULT: PASS（全部验收项通过，退出码 0）")
    print("=" * 118)


def main(argv: list | None = None) -> int:
    # 先改 stdout 编码再建 parser：否则 --help 走 argparse 的默认 print，中文会乱码
    _ensure_utf8_stdio()
    ap = argparse.ArgumentParser(
        description="审计修复验收器（只读）：逐条 PASS/PENDING/FAIL，FAIL 退出码 1")
    ap.add_argument("--layer", choices=("all", "config", "code"), default="all",
                    help="只跑配置层或代码层（默认 all）")
    ap.add_argument("--json", default=None, help="把结果写入该 JSON 文件")
    ap.add_argument("--strict", action="store_true",
                    help="PENDING 也按失败处理（全部修复完成后/CI 用）")
    ap.add_argument("--quiet", action="store_true",
                    help="只输出一行汇总与 FAIL 明细（供 pytest/CI 调用）")
    args = ap.parse_args(argv)
    layers = ("config", "code") if args.layer == "all" else (args.layer,)
    checks = collect_checks(layers)
    counts = summarize(checks)
    if args.json:
        try:
            out = Path(args.json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(
                {"generated_at": datetime.now().isoformat(timespec="seconds"),
                 "source": str(ROOT), "checks": checks, "summary": counts},
                ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            print("[WARN] JSON 写入失败: %s" % e, file=sys.stderr)
    if args.quiet:
        print("preflight: PASS=%d PENDING=%d FAIL=%d"
              % (counts.get(PASS, 0), counts.get(PENDING, 0), counts.get(FAIL, 0)))
        for c in checks:
            if c["status"] == FAIL:
                print("  FAIL %s: 期望 %s / 实际 %s"
                      % (c["id"], c["expected"], c["actual"]))
    else:
        render(checks)
    return exit_code(checks, strict=args.strict)


if __name__ == "__main__":
    raise SystemExit(main())
