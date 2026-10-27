# 模型部署脚本：把训练机产出的模型 + 注册表行带回本地生产库
"""从训练机把模型部署到本地便携版。

## 为什么要专门脚本

模型是**两处状态**：`data/models/*.joblib`（工件）+ `model_registry` 表（元数据）。
只拷 joblib 不带注册表行 → 推理侧 `latest_model` 看不到它；
只插注册表行不拷工件 → `resolve_model_path` 找不到文件。

## 用法（在**本地**跑）

    python scripts/deploy_models.py --from-host fox-c03
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SSH = r"C:\Windows\System32\OpenSSH\ssh.exe"
SCP = r"C:\Windows\System32\OpenSSH\scp.exe"


def run(cmd: list[str]) -> str:
    # 2026-10-26：**必须显式指定 utf-8**。远端 `json.dumps(..., ensure_ascii=False)`
    # 输出含中文（metrics_json 里的 label_mode/reasons），而 Windows 默认用 GBK 解码
    # → 读线程抛 UnicodeDecodeError，stdout 变成 None → json.loads(None) 崩。
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} 失败: {r.stderr[:400]}")
    return r.stdout


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-host", default="fox-c03")
    ap.add_argument("--remote-root", default="/home/xianghaoyu/aiq-data")
    ap.add_argument("--dry-run", action="store_true")
    # 2026-10-26（Codex P1-1 后续）：**受控部署**。
    # 旧实现拉远端 registry 里**所有** active 模型 —— 训练机上跑过的每个实验
    # （base_bin / prod_all / fixed_base / mom_neutral…）都会被带进生产，
    # 而时序集成取"最近 3 个"，可能直接混入实验配置产物。
    # 现在必须显式指定要部署的 model_version（--only），并可一次性退役其余模型。
    ap.add_argument("--only", default="",
                    help="只部署这些 model_version（逗号分隔；空=全部，危险）")
    ap.add_argument("--retire-others", action="store_true",
                    help="部署后把该轨其余模型标记为 retired（干净切换）")
    a = ap.parse_args(argv[1:])

    from aiq.config import load_config
    from aiq.data.sqlite_store import SqliteStore

    cfg = load_config()
    data = Path(cfg["paths"]["data_dir"])
    models_dir = data / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    store = SqliteStore(data / cfg["paths"]["db_file"])

    # 1) 取远端注册表里两轨最新的 active 模型
    # 2026-10-27 修复（**部署事故根因**）：原先只查 active 模型。而 train.py 在
    # 注册新模型时会**自动退役更早的模型** —— 按 version 指定要部署的
    # `fixed_base` 时它已被后续训练退役 → 查询匹配 0 个，而 --retire-others
    # 仍执行，把本地生产注册表**全部模型**标记成 retired（无可用模型）。
    # 现在：指定 --only 时**按版本精确查**（不限 status）—— 部署本身就是重新激活。
    _only_pre = [x.strip() for x in str(a.only or "").split(",") if x.strip()]
    if _only_pre:
        _in = ",".join("'" + v.replace("'", "") + "'" for v in _only_pre)
        sql = ("SELECT model_version, kind, path, trained_at, params_json, metrics_json, "
               "train_end_date, regime, profile, status FROM model_registry "
               "WHERE kind='lgb' AND profile IS NOT NULL AND regime IS NULL "
               f"AND model_version IN ({_in}) "
               "ORDER BY trained_at DESC")
    else:
        sql = ("SELECT model_version, kind, path, trained_at, params_json, metrics_json, "
               "train_end_date, regime, profile, status FROM model_registry "
               "WHERE kind='lgb' AND profile IS NOT NULL AND regime IS NULL "
               "AND (status IS NULL OR status!='retired') "
               "ORDER BY trained_at DESC")
    out = run([SSH, "-o", "BatchMode=yes", a.from_host,
               f"python3 -c \"import sqlite3,json;c=sqlite3.connect('{a.remote_root}/aiq.db');"
               f"c.row_factory=sqlite3.Row;"
               f"rows=[dict(r) for r in c.execute(\\\"{sql}\\\")];"
               f"print(json.dumps(rows,ensure_ascii=True))\""
               ])
    rows = json.loads(out)
    _only = [x.strip() for x in str(a.only or "").split(",") if x.strip()]
    if _only:
        _before = len(rows)
        rows = [r for r in rows if r["model_version"] in set(_only)]
        print(f"--only 指定 {len(_only)} 个，匹配到 {len(rows)}/{_before} 个")
        _missing = set(_only) - {r["model_version"] for r in rows}
        if _missing:
            print(f"⚠ 未在远端 active 清单里找到: {sorted(_missing)}")
    elif not a.dry_run:
        print("⚠ 未指定 --only：将部署远端**全部** active 模型（含实验产物）。"
              "生产升级请务必用 --only + --retire-others。")
    print(f"远端 active 模型 {len(rows)} 个：")
    for r in rows:
        print(f"  {r['profile']:5s} {r['model_version']:34s} {r['trained_at'][:19]}")

    if a.dry_run:
        print("[dry-run] 不落地")
        return 0

    # 2) 拷工件（远端 models/<file>.joblib）
    for r in rows:
        fname = Path(str(r["path"])).name
        remote = f"{a.remote_root}/models/{fname}"
        local = models_dir / fname
        if local.exists():
            print(f"  工件已存在，跳过: {fname}")
        else:
            run([SCP, "-q", f"{a.from_host}:{remote}", str(local)])
            print(f"  工件已下载: {fname}")
        r["path"] = f"models/{fname}"
        # 2026-10-26 审计 P0-1 修复：旧实现只拷主文件，**从不拷 _seed1/_seed2**，
        # 于是生产端 `n_seeds=3` 的模型运行时只加载 1 个种子
        # （aiq/ml/lgb_model.py 遇缺失文件直接 continue，静默降级）。
        # 实测：3 个集成成员设计 9 个种子、实际只加载 5 个（保留 56%），
        # 按矩阵实测"单 seed 差 17% IC"推算 ≈ 损失 8% 的 IC。
        # （已在 2026-10-26 手工补齐 4 个文件，保留率恢复到 100%；此处防复发。）
        _seed_n = 0
        for _k in (1, 2):
            _seed_name = str(fname).replace(".joblib", f"_seed{_k}.joblib")
            if _seed_name == fname:
                continue
            _seed_local = models_dir / _seed_name
            if _seed_local.exists():
                continue
            run([SCP, "-q", f"{a.from_host}:{a.remote_root}/models/{_seed_name}",
                 str(_seed_local)])
            if _seed_local.exists():      # scp 失败不会抛（run 用 check=False）
                _seed_n += 1
                print(f"  种子文件已下载: {_seed_name}")
        if _seed_n:
            print(f"  （{fname} 补齐 {_seed_n} 个种子文件）")

    # 3) 写注册表（INSERT OR REPLACE；列缺失的旧库自动降级）
    cols = [c["name"] for c in store.query("PRAGMA table_info(model_registry)")]
    n = 0
    for r in rows:
        use = {k: v for k, v in r.items() if k in cols}
        # 2026-10-27 修复（**部署事故之二**）：--only 现在按版本查（不限 status），
        # 会把远端的 status='retired' 一起复制过来 → 部署后仍退役 → 生产无可用
        # 模型。部署动作本身就是"重新激活"。
        if _only_pre and "status" in use:
            use["status"] = "active"
        ph = ",".join("?" * len(use))
        store.execute(
            f"INSERT OR REPLACE INTO model_registry ({','.join(use)}) VALUES ({ph})",
            tuple(use.values()))
        n += 1
    print(f"\n注册表写入 {n} 行。")
    # 2026-10-26：干净切换——把该轨其余 active 模型退役，否则时序集成仍会把
    # 旧契约的模型选进去（新旧特征定义不同，混用等于给旧模型喂新输入）。
    # 2026-10-27 修复（**生产事故**）：原实现在 rows 为空时仍执行退役，
    # 把本地生产注册表的**全部模型**标记成 retired → 无可用模型 → 系统无法选股。
    # fail-closed：没有成功部署任何模型 → 拒绝退役。
    if a.retire_others and n == 0:
        print("✗ 没有成功部署任何模型 → **拒绝执行 --retire-others**"
              "（否则会让生产失去全部模型）")
        return 2
    if a.retire_others and _only and "status" in cols:
        # 2026-10-27 审计 B6（**生产实证**）：时序集成 ml.auto_ensemble_k=3 需要
        # "最近 3 个同轨非退役模型"，但本脚本此前把该轨其余模型**全部**退役 →
        # 集成静默退回单模型（生产日志连续出现"自动集成成员不足（需要≥2 实得 1）"，
        # 丢失文档记录的 +0.0179 alpha / t=2.05）。现在只退役"超出集成窗口"的模型：
        # 保留本次部署的版本 + 该轨最近 (auto_ensemble_k-1) 个其余 active 模型。
        # 同时修正另一处隐患：旧查询未按 profile/regime 过滤，会跨轨误退役。
        try:
            from aiq.config import load_config as _lc
            _k = int((_lc().get("ml") or {}).get("auto_ensemble_k", 3) or 1)
        except Exception:  # noqa: BLE001
            _k = 3
        _keep = set(_only)
        # 本次部署模型的 (profile, regime) 组合——只动同轨同桶
        _scopes = {(r.get("profile"), r.get("regime")) for r in rows}
        _ret: list[str] = []
        for _pf, _rg in _scopes:
            _others = [r["model_version"] for r in store.query(
                "SELECT model_version FROM model_registry WHERE kind='lgb' "
                "AND profile IS ? AND regime IS ? "
                "AND (status IS NULL OR status!='retired') "
                "ORDER BY trained_at DESC",
                (_pf, _rg))]
            _others = [v for v in _others if v not in _keep]
            _keep_n = max(0, _k - len(_keep))     # 连同本次部署共保留 k 个
            _ret.extend(_others[_keep_n:])
        for _v in _ret:
            store.execute("UPDATE model_registry SET status='retired' "
                          "WHERE model_version=?", (_v,))
        print(f"时序集成保留窗口 k={_k}；已退役超出窗口的 {len(_ret)} 个模型: "
              f"{','.join(_ret[:10])}")
    print("下一步：确认 paths.data_version 与训练一致后重启调度器。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
