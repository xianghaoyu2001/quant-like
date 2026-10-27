# scripts/archive/ — 一次性脚本归档（2026-10-27 代码精简）

判定规则：**文件名在 aiq/、dashboard/、tests/、docs/、ops/、config/、根目录 md 中一次都没被引用**
（即没有任何代码/文档/调度器按名字调用）。移动不删除：git 历史完整保留，需要时 `git mv` 回来即可。

归档清单（10 个）：
- check_connectivity.py
- compare_model_files.py
- data_integrity_audit.py
- decay_recheck.py
- server_selfcheck.py
- server_show_results.py
- server_verify_live_features.py
- sync_models_from_server.py
- trend_filter_robust.py
- verify_cap_repair.py

恢复方式：`git mv scripts/archive/<file> scripts/<file>`。
