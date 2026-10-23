import pathlib
q = pathlib.Path(r"E:\ai-quant\scripts\eval_ab.py")
t = q.read_text(encoding="utf-8")

# ---- A) resolve_model 返回 dict，并支持 train_end 继承（_sel 未注册） ----
t = t.replace(
'''def resolve_model(spec: str, models_dir: Path, store=None) -> tuple[Path, str, str | None]:
    """把用户给的 spec 解析成 (path, label, model_version)。

    spec 支持：绝对/相对路径、models 目录下的文件名、registry 的 model_version。
    """''',
'''def resolve_model(spec: str, models_dir: Path, store=None,
                  train_end_override: str | None = None) -> dict:
    """把 spec 解析成 {path, version, train_end, train_end_source}。

    spec 支持：绝对/相对路径、models 目录下的文件名、registry 的 model_version。

    train_end 的取值优先级（越靠前越可信）：
      1. `--train-end` 命令行显式声明（批量实验最可靠：同批模型同一天截止）
      2. registry 精确路径命中
      3. **继承同批部署模型**：`_sel`（选择模型）不注册，但它与同 version 的部署
         模型同批训练，按 version 子串匹配继承。方向是**保守**的——`_sel` 真实
         见过的日期更早，用部署模型的 train_end 只会让护栏判得更严。
      4. 无 → None（护栏报 UNKNOWN，不假装样本外）
    """''')

t = t.replace(
'''    # registry 反查版本与训练截止日（按规范化绝对路径匹配）
    ver, train_end = None, None
    if store is not None:
        key = str(path.resolve()).lower()
        for row in store.query("SELECT model_version, path, train_end_date "
                               "FROM model_registry WHERE kind='lgb'"):
            if row["path"] and str(Path(row["path"]).resolve()).lower() == key:
                ver, train_end = row["model_version"], row["train_end_date"]
                break
    if ver is None:
        stem = path.stem
        ver = stem[4:] if stem.startswith("lgb_") else stem
    return path, ver, train_end''',
'''    # registry 反查（按规范化绝对路径匹配；失败则按 version 子串继承）
    ver, train_end, src = None, None, None
    rows = []
    if store is not None:
        rows = list(store.query("SELECT model_version, path, train_end_date, trained_at "
                                "FROM model_registry WHERE kind='lgb' ORDER BY trained_at DESC"))
        key = str(path.resolve()).lower()
        for row in rows:
            if row["path"] and str(Path(row["path"]).resolve()).lower() == key:
                ver, train_end = row["model_version"], row["train_end_date"]
                src = "registry"
                break
    stem = path.stem
    if ver is None:
        ver = stem[4:] if stem.startswith("lgb_") else stem
    if train_end is None:
        for row in rows:
            mv = row["model_version"]
            if mv and mv in stem and row["train_end_date"]:
                train_end = row["train_end_date"]
                src = f"inherited:{mv}"
                break
    if train_end_override:
        train_end, src = str(train_end_override)[:10], "cli"
    return {"path": path, "version": ver, "train_end": train_end,
            "train_end_source": src}''')

# ---- B) 调用点适配 ----
t = t.replace(
'''    resolved = [resolve_model(s, models_dir, store) for s in specs]''',
'''    resolved = [resolve_model(s, models_dir, store, args.train_end) for s in specs]''')
t = t.replace(
'''    for path, ver, te in resolved:
        print(f"  模型 {ver:<34} train_end={te or '?'}  {path.name}")''',
'''    for r in resolved:
        src = r["train_end_source"]
        print(f"  模型 {r['version']:<34} train_end={r['train_end'] or '?'}"
              f"{'' if not src else ' (' + src + ')'}  {r['path'].name}")''')
t = t.replace(
'''    reports = []
    for (path, ver, te), spec in zip(resolved, specs):
        rep = evaluate_model(path, ver, panel, min_n=args.min_n,
                             turnover=args.turnover, k=args.k)
        reports.append(rep)''',
'''    reports = []
    for r in resolved:
        rep = evaluate_model(r["path"], r["version"], panel, min_n=args.min_n,
                             turnover=args.turnover, k=args.k)
        reports.append(rep)''')
t = t.replace(
'''    oos = check_oos({r["label"]: te for r, (_p, _v, te) in zip(reports, resolved)},
                    panel["eval_dates"][0], oos_from=args.oos_from)''',
'''    oos = check_oos({rep["label"]: r["train_end"]
                     for rep, r in zip(reports, resolved)},
                    panel["eval_dates"][0], oos_from=args.oos_from)''')

# ---- C) CLI 新参数 ----
t = t.replace(
'''    ap.add_argument("--oos-from", default=None,''',
'''    ap.add_argument("--train-end", default=None,
                    help="显式声明这批模型的训练截止日（YYYY-MM-DD）——"
                         "批量实验最可靠；覆盖 registry 与继承推断")
    ap.add_argument("--oos-from", default=None,''')

# ---- D) 过期缓存告警更明确 + 记录实际缓存名 ----
t = t.replace(
'''        cache = Path(cands[-1])
        if verbose:
            print(f"  ⚠ 当前 data_version 缓存不存在，退回最新 {cache.name}", flush=True)''',
'''        cache = Path(cands[-1])
        import datetime as _dt
        _mt = _dt.datetime.fromtimestamp(cache.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        print(f"  ⚠ feature_cache_path() 指向的缓存不存在（特征代码改动会使缓存键失效）；"
              f"退回最新 {cache.name}（mtime {_mt}）。\\n"
              f"    若近期改过 aiq/features/**，此缓存的基础层可能与当前代码不一致——"
              f"保险做法是先跑一次训练刷新缓存。", flush=True)''')
t = t.replace(
'''            "label_meta": minfo, "track": track, "boards": list(boards),''',
'''            "label_meta": minfo, "track": track, "boards": list(boards),
            "feature_cache": cache.name,''')
t = t.replace(
'''    fingerprint = {"track": track, "days": days, "h": h, "d0": d0, "d1": d1,''',
'''    fingerprint = {"track": track, "days": days, "h": h, "d0": d0, "d1": d1,
                   "min_n": MIN_N,''')

q.write_text(t, encoding="utf-8")
print("eval_ab patched: resolve_model dict / train_end 继承+override / 缓存告警")
