# -*- coding: utf-8 -*-
"""证据采集：为 Codex 独立验收产出机器可读清单（2026-10-27）。

按《给dsh的即时协同指令_20261027.md》的五项要求采集：

  1. 契约链路：artifact → _load_runtime → predict 的实际透传与阻断行为
  2. 全部模型入口：不兼容新模型 + 兼容旧模型并存时的回退行为（最小样例）
  3. 训练与部署配套：逐模型的 train_end / 标签终点 / dv / 契约 / 路径 /
     SHA256 / 种子完整性 / 指标归属 / 训练记录来源
  4. 回归：4 项（行业资金流同量、全同分不入选、单点 NaN 不污染、市场状态版本）
  5. 交付与风险：源码 / exe / 在役模型 / 配置各自状态

输出 JSON 到 `--out`。

用法（在训练机跑，读服务器注册表）：
    python scripts/collect_evidence.py --out ~/aiq-run/evidence.json
用法（在本地生产跑）：
    python scripts/collect_evidence.py --out E:/aiq-portable/evidence.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BJ = timezone(timedelta(hours=8))


def _now() -> str:
    return datetime.now(BJ).isoformat(timespec="seconds")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cv() -> str:
    try:
        from aiq.features.pipeline import FEATURE_CONTRACT_VERSION as v
        return str(v)
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------- 1. 契约链路
def evidence_contract_chain(data_dir: Path, out: dict) -> None:
    """构造一个版本错的 artifact，验证：加载能读到 → strict 下 predict 拒绝。"""
    import joblib

    from aiq.ml.lgb_model import _load_runtime, check_contract, predict

    sec: dict = {"checks": [], "synthetic_artifact": None}

    # 找一个真实 artifact 作母本
    models = sorted((data_dir / "models").glob("lgb_*_main.joblib"))
    if not models:
        sec["error"] = "找不到可用的 main 模型文件"
        out["contract_chain"] = sec
        return
    src = None
    for m in models:
        if "_seed" not in m.name and "_eval" not in m.name:
            src = m
            break
    src = src or models[0]

    art = joblib.load(src)
    base_cv = art.get("feature_contract_version")
    sec["source_artifact"] = {
        "file": src.name,
        "sha256": _sha256(src),
        "stored_feature_contract_version": base_cv,
        "key_present": "feature_contract_version" in art,
    }

    # (a) 透传检查：rt 里必须含该键
    rt = _load_runtime(str(src))
    sec["checks"].append({
        "id": "rt_passes_through_key",
        "expect": "rt 含 feature_contract_version 键",
        "actual": "feature_contract_version" in rt,
        "value": rt.get("feature_contract_version"),
        "pass": "feature_contract_version" in rt,
    })

    # (b) 构造错版本 artifact → 加载后能读到错版本
    tmpdir = Path(tempfile.mkdtemp(prefix="contract_ev_"))
    bad = tmpdir / "lgb_synthetic_wrong_contract_main.joblib"
    art2 = dict(art)
    art2["feature_contract_version"] = "INTENTIONALLY_WRONG"
    joblib.dump(art2, bad)
    # 清缓存（按 mtime 缓存，新文件必然 miss，但显式更稳）
    try:
        from aiq.ml.lgb_model import _PRED_CACHE
        _PRED_CACHE.clear()
    except Exception:  # noqa: BLE001
        pass
    rt2 = _load_runtime(str(bad))
    sec["synthetic_artifact"] = {
        "file": bad.name,
        "stored": "INTENTIONALLY_WRONG",
        "loaded_value": rt2.get("feature_contract_version"),
        "pass": rt2.get("feature_contract_version") == "INTENTIONALLY_WRONG",
    }

    # (c) 三态
    cur = _cv()
    _c_ok = check_contract(cur, cur)
    _c_miss = check_contract(None, cur)
    _c_mis = check_contract("INTENTIONALLY_WRONG", cur)
    sec["checks"].append({
        "id": "check_contract_states",
        "ok": _c_ok, "missing": _c_miss, "mismatch": _c_mis,
        "pass": (_c_ok == "ok" and _c_miss == "missing"
                 and _c_mis == "mismatch"),
    })
    # (d) strict 必须抛
    try:
        check_contract("INTENTIONALLY_WRONG", cur, strict=True)
        raised, msg = False, ""
    except RuntimeError as e:
        raised, msg = True, str(e)[:120]
    sec["checks"].append({
        "id": "strict_mismatch_raises",
        "raised": raised,
        "message": msg,
        "pass": raised,
    })

    # (e) 端到端：strict 配置下 predict 错版本模型必须失败。
    #     用 monkeypatch 覆盖 aiq.config.load_config（predict 在函数内
    #     `from aiq.config import load_config` → 运行时取模块属性 → 生效）。
    import pandas as pd
    import aiq.config as _C
    cols = list(art.get("cols") or [])
    feats = pd.DataFrame({c: [float("nan")] for c in cols})
    if "symbol" not in feats.columns:
        feats["symbol"] = ["999999"]
    e2e = {"attempted": True}
    _orig_lc = _C.load_config
    try:
        try:
            from aiq.ml.lgb_model import _PRED_CACHE as _pc
            _pc.clear()
        except Exception:  # noqa: BLE001
            pass

        def _strict_lc(*a, **k):
            c = _orig_lc(*a, **k)
            c2 = dict(c)
            c2["ml"] = {**(c.get("ml") or {}),
                        "strict_feature_contract": True}
            return c2
        _C.load_config = _strict_lc
        try:
            predict(str(bad), feats)
            e2e["raised"] = False
            e2e["note"] = "未抛（版本门未生效）"
        except RuntimeError as e:
            e2e["raised"] = True
            e2e["message"] = str(e)[:140]
        except Exception as e:  # noqa: BLE001
            e2e["raised"] = False
            e2e["note"] = f"非版本门异常: {type(e).__name__}: {str(e)[:100]}"
    finally:
        _C.load_config = _orig_lc
    e2e["pass"] = bool(e2e.get("raised"))
    sec["checks"].append({"id": "end_to_end_strict_predict", **e2e})

    out["contract_chain"] = sec


# ------------------------------------------------------- 2. 全部模型入口
def evidence_entries(data_dir: Path, out: dict) -> None:
    """最小样例：不兼容新模型 + 兼容旧模型并存 → 过滤结果与回退成员。"""
    from aiq.pipeline.stages.ml import model_compat

    cfg = {"ml": {"label_h": 20, "label_mode": "forward"}}
    cur = _cv()
    compatible = {"data_version": "v1", "label_h": 20, "label_mode": "forward",
                  "feature_contract_version": cur}
    incompatible = {"data_version": "v2", "label_h": 20, "label_mode": "forward",
                    "feature_contract_version": cur}
    no_fields = {}

    cases = []
    for name, metrics, legacy in (
        ("compatible_new", compatible, False),
        ("incompatible_new(dv=v2)", incompatible, False),
        ("legacy_no_fields(no_whitelist)", no_fields, False),
        ("legacy_no_fields(whitelisted)", no_fields, True),
        ("whitelisted_but_wrong_cv",
         {"data_version": "v1", "label_h": 20, "label_mode": "forward",
          "feature_contract_version": "1970-01-01"}, True),
    ):
        ok, why = model_compat(metrics, cfg, "v1",
                               allow_legacy={"m"} if legacy else set())
        cases.append({"case": name, "compatible": ok, "reasons": why})

    out["entries"] = {
        "shared_function": "aiq.pipeline.stages.ml.model_compat",
        "used_by": [
            "自动集成成员过滤（ml.py 集成分支）",
            "单模型回退（latest_model_for 后的核验）",
        ],
        "cases": cases,
        "note": ("缺字段不再自动放行；白名单只豁免『缺失』，不豁免『值错』。"
                 "strict 模式下回退到不兼容模型 → latest=None（无预测→无候选）。"),
    }


# ------------------------------------------------- 3. 模型清单与训练记录
def evidence_models(data_dir: Path, out: dict, profile: str = "main") -> None:
    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore
    from aiq.ml.registry import resolve_model_path

    store = SqliteStore(data_dir / "aiq.db")
    rows = list(store.query(
        "SELECT model_version, path, trained_at, train_end_date, metrics_json, "
        "status, profile, regime FROM model_registry WHERE kind='lgb' "
        "AND profile=? AND regime IS NULL "
        "AND (status IS NULL OR status!='retired') ORDER BY trained_at DESC",
        (profile,)))
    items = []
    for r in rows:
        ver = r["model_version"]
        m = {}
        try:
            m = json.loads(r["metrics_json"] or "{}")
        except Exception:  # noqa: BLE001
            pass
        p = Path(str(resolve_model_path(r["path"], data_dir)))
        if not p.exists():
            alt = (data_dir / "models"
                   / Path(str(r["path"]).replace("\\", "/")).name)
            if alt.exists():
                p = alt
        seeds = {}
        for k in (1, 2):
            sp = p.with_name(p.stem + f"_seed{k}" + p.suffix)
            seeds[f"seed{k}"] = {"exists": sp.exists(),
                                 "sha256": _sha256(sp) if sp.exists() else None}
        items.append({
            "model_version": ver,
            "trained_at": r["trained_at"],
            "train_end_date": r["train_end_date"],
            "label_terminal_date": m.get("train_end_date"),
            "data_version": m.get("data_version"),
            "label_h": m.get("label_h"),
            "label_mode": m.get("label_mode"),
            "feature_contract_version": m.get("feature_contract_version"),
            "feature_contract_evidence": m.get("feature_contract_evidence"),
            "trained_on_test": m.get("trained_on_test"),
            "deploy_has_independent_oos": m.get("deploy_has_independent_oos"),
            "metrics_provenance": m.get("metrics_provenance"),
            "ic_test": m.get("ic_test"),
            "ic_test_refit": m.get("ic_test_refit"),
            "n_features": m.get("n_features"),
            "n_seeds": m.get("n_seeds"),
            "path": str(p),
            "file_exists": p.exists(),
            "sha256": _sha256(p) if p.exists() else None,
            "size_bytes": p.stat().st_size if p.exists() else None,
            "seeds": seeds,
            "seed_completeness": f"{sum(1 for v in seeds.values() if v['exists'])}/2",
            "status": r["status"],
        })
    out["models"] = {
        "profile": profile,
        "active_count": len(items),
        "items": items,
        "training_record_source": "model_registry.metrics_json (由 train.py 写入)",
    }


# ------------------------------------------------------------- 4. 回归 4 项
def evidence_regression(out: dict) -> None:
    import numpy as np
    import pandas as pd

    from aiq.features.pipeline import (_data_fingerprint,
                                       build_industry_state,
                                       load_sentiment_by_date)
    from aiq.ml.lgb_model import _weighted_rank_avg
    from aiq.signals.aggregator import _normalize_pool

    checks = []

    # (1) 行业资金流：训练与实盘同样例均为 0.01
    n = 120
    closes = np.linspace(10, 20, n)
    def _mk_bars(close, amount):
        return pd.DataFrame({
            "trade_date": pd.date_range("2025-01-01", periods=n)
            .strftime("%Y-%m-%d"),
            "open": close, "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": np.full(n, 1e6), "amount": amount,
        })
    bars = {"600000": _mk_bars(closes, np.full(n, 10000.0)),
            "600001": _mk_bars(closes, np.full(n, 10000.0))}
    ff = pd.DataFrame({
        "trade_date": list(bars["600000"]["trade_date"]) * 2,
        "symbol": ["600000"] * n + ["600001"] * n,
        "main_net": np.tile(np.full(n, 100.0), 2),
    })
    st = build_industry_state(bars, {"600000": "银行", "600001": "银行"},
                              fund_flow_df=ff)
    d = sorted(st)[-1]
    v = st[d]["银行"].get("f_ind_flow_5")
    checks.append({
        "id": "ind_flow_same_denominator",
        "expect": 0.01,
        "actual": v,
        "pass": v is not None and abs(v - 0.01) < 1e-9,
        "note": "净流入 100/日、成交额 10000/日 → 5 日和比值 = 0.01",
    })

    # (2) 全同分 / 全 NaN 不入选
    r1 = _normalize_pool({s: 0.5 for s in ("600001", "600002", "600003")},
                         set(), 2, None)
    r2 = _normalize_pool({s: float("nan") for s in ("600001", "600002")},
                         set(), 2, None)
    r3 = _normalize_pool({"600001": 0.9, "600002": 0.5, "600003": 0.1},
                         set(), 2, None)
    checks.append({
        "id": "no_signal_no_candidates",
        "all_same": r1, "all_nan": r2, "normal_nonempty": bool(r3),
        "pass": (r1 == {} and r2 == {} and bool(r3)),
    })

    # (3) 单点 NaN 不污染集成
    a = np.array([0.9, 0.8, 0.7, 0.6])
    b = np.array([0.1, np.nan, 0.3, 0.4])
    o = _weighted_rank_avg([a, b])
    checks.append({
        "id": "single_nan_not_polluting",
        "output": [None if not np.isfinite(x) else round(float(x), 6) for x in o],
        "finite_count": int(np.isfinite(o).sum()),
        "pass": int(np.isfinite(o).sum()) == 4,
    })

    # (4) 市场状态用当前 data_version（静态检查）
    import inspect
    from aiq.pipeline.stages import features as _F
    src = inspect.getsource(_F)
    # 排除注释/文档串 —— 修复说明里会引用旧写法，不能当"还存在"的证据
    code_lines = [ln for ln in src.split("\n")
                  if not ln.lstrip().startswith("#")]
    code = "\n".join(code_lines)
    checks.append({
        "id": "market_state_uses_current_dv",
        "has_bad_import_in_code": "from aiq import registry" in code,
        "uses_registry_current": "registry.current_data_version()" in code,
        "pass": ("from aiq import registry" not in code
                 and "registry.current_data_version()" in code),
    })

    out["regression"] = {"checks": checks,
                         "all_pass": all(c["pass"] for c in checks)}


# ---------------------------------------------------------- 5. 交付与风险
def evidence_delivery(out: dict, data_dir: Path) -> None:
    import subprocess
    exe = Path("E:/aiq-portable/aiq.exe")
    git = {}
    try:
        git["head"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True,
            text=True, timeout=10).stdout.strip()
        git["head_time"] = subprocess.run(
            ["git", "log", "-1", "--format=%ci"], cwd=str(ROOT),
            capture_output=True, text=True, timeout=10).stdout.strip()
        git["dirty"] = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(ROOT),
            capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception as e:  # noqa: BLE001
        git["error"] = str(e)[:100]

    from aiq.config import load_config
    cfg = load_config()
    out["delivery"] = {
        "generated_at": _now(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "data_dir": str(data_dir),
        "features_contract_version": _cv(),
        "git": git,
        "exe": {
            "path": str(exe),
            "exists": exe.exists(),
            "mtime": datetime.fromtimestamp(exe.stat().st_mtime, BJ).isoformat(
                timespec="seconds") if exe.exists() else None,
            "sha256": _sha256(exe) if exe.exists() else None,
        },
        "config": {
            "ml.strict_feature_contract":
                (cfg.get("ml") or {}).get("strict_feature_contract"),
            "ml.legacy_compat_models":
                (cfg.get("ml") or {}).get("legacy_compat_models"),
            "ml.label_h": (cfg.get("ml") or {}).get("label_h"),
            "ml.label_mode": (cfg.get("ml") or {}).get("label_mode"),
            "paths.data_version": (cfg.get("paths") or {}).get("data_version"),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="main")
    ap.add_argument("--skip-contract", action="store_true")
    a = ap.parse_args()

    from aiq.config import load_config
    cfg = load_config()
    data_dir = Path(cfg["paths"]["data_dir"])

    out: dict = {"generated_at": _now(), "script": "collect_evidence.py"}
    if not a.skip_contract:
        try:
            evidence_contract_chain(data_dir, out)
        except Exception as e:  # noqa: BLE001
            out["contract_chain"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        evidence_entries(data_dir, out)
    except Exception as e:  # noqa: BLE001
        out["entries"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        evidence_models(data_dir, out, a.profile)
    except Exception as e:  # noqa: BLE001
        out["models"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        evidence_regression(out)
    except Exception as e:  # noqa: BLE001
        out["regression"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        evidence_delivery(out, data_dir)
    except Exception as e:  # noqa: BLE001
        out["delivery"] = {"error": f"{type(e).__name__}: {e}"}

    Path(a.out).write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    print(f"已写入 {a.out}")
    # 摘要
    cc = out.get("contract_chain", {})
    ok = [c for c in cc.get("checks", []) if c.get("pass")]
    print(f"  契约链路检查: {len(ok)}/{len(cc.get('checks', []))} 通过")
    rg = out.get("regression", {})
    print(f"  回归: {sum(1 for c in rg.get('checks', []) if c['pass'])}/"
          f"{len(rg.get('checks', []))} 通过")
    mo = out.get("models", {})
    print(f"  在役模型: {mo.get('active_count')} 个")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
