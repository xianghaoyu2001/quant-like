# 代码精简方案（2026-10-27 实测版）

> 背景：用户提出"代码量太大、经过很多轮修复、有屎山，能否优化精简"。
> 原则：**先测量、再动手；每一项都必须证明不在运行链路，且全量测试通过**；不为了行数牺牲项目最值钱的东西——事故注释。

---

## 1. 实测构成（不是感觉，是数出来的）

| 部分 | 行数 | 文件数 | 占比 |
|---|---|---|---|
| `aiq/`（运行代码）| 25,558 | 102 | 46% |
| `scripts/`（运维/一次性）| 14,219 | 89 | 26% |
| `tests/` | 11,234 | 101 | 20% |
| `research/`（历史探索）| 6,126 | 77 | 11% |
| **合计** | **~57,100** | **369** | 100% |

`aiq/` 内部构成：**代码 60%、注释 12%、docstring 18%、空行 11%** → 注释+文档占 **30%（约 7,583 行）**。

### 关键发现：不是"死代码"太多

用 AST + 全仓引用扫描（aiq/scripts/tests/dashboard/research 全覆盖）：

- **真·未被引用的函数/类只有 23 个、共 216 行**（约 0.8%）。典型：`rl_target_weights`(68)、`sqlite_store.load_features/save_features`(28)、`run_replay_all_profiles`(14)、`TradingAgentsCNPort`(13)。
- 归一化后**完全相同的函数体：0 组**；同名函数仅 9 个，且多为合理（各 Stage 的 `run`、两个 `features`）。
- 结论：**"屎山"不是重复/死代码，而是 ① 30% 的历史注释；② 166 个一次性脚本；③ 评估脚本重复实现（eval_* 8 个）。**

---

## 2. 已执行（2026-10-27 夜，零行为变更）

| 项 | 结果 |
|---|---|
| 归档零引用脚本 | **68 个文件 / 4,975 行**移出活跃面：`scripts/archive/`（10 个 + MANIFEST）、`research/archive/`（58 个 + MANIFEST）|
| 删除死配置键 | 4 个（`ml.retrain_weekly`、`ml.min_bars`、`ml.history_min_bars`、`push.include_reasons`），三份 YAML 同步 |
| 死配置告警 | 10 个 signals 死键改为"显式设置即 WARNING"（不删，保兼容）|
| 验收 | 归档后相关测试 56 passed；全量测试此前 702 passed |

活跃脚本面：`scripts/` 89→79，`research/` 77→19。

---

## 3. 分档计划（按收益/风险排序）

### A 档：低风险，可继续做（预计 -1,000~1,500 行）

1. **删除 23 个真死函数**（216 行）+ 加"无用符号扫描"到 CI（`scripts/preflight` 增加一项）。
2. **评估脚本收敛**：`scripts/eval_ab / eval_oos / eval_windows / eval_model_quality / eval_single_model / eval_model_knobs / eval_meta / eval_mh_weighted`（8 个）→ `scripts/eval_model.py` + `scripts/eval_portfolio.py` 两个入口，旧脚本保留薄 CLI 兼容层（`from ... import main`）。预计 -1,200 行。
3. **Stage 样板合并**：14 个 stage 文件的 `run()` 模板（校验→执行→prog 上报）提取到 `_shared.Stage` 执行器。预计 -300 行。

### B 档：中等风险，需要逐文件 review + 全量测试（预计 -3,500~5,000 行）

4. **注释史书迁移**：把每个函数里 5~30 行的"事故历史/为什么这么改"压缩为 ≤3 行"为什么"，完整历史迁入 `docs/LESSONS.md`（按模块索引，保留检索能力）。
   优先文件：`features/pipeline.py`(1,647)、`pipeline/train.py`(1,534)、`ml/lgb_model.py`(1,301)、`data/incremental.py`(1,118)、`ml/eval_holdout.py`(917)。
   **红线：不许直接删，只许迁移+留索引**——这些注释是事故档案，删了会重蹈覆辙。

### C 档：不建议（除非有强理由）

5. 大重写/换框架：收益低、风险极高（本项目历史上"看起来是 bug 被回测证否"的案例 >10 次）。
6. 删 `aiq/llm/`、`aiq/rl/`：LLM 只是被欠费关闭、RL 有复验价值，保留。

---

## 4. 验收方式

```powershell
cd E:\ai-quant
$env:PYTHONPATH='E:\ai-quant'; $env:AIQ_CONFIG='E:\aiq-portable\config\config.yaml'
& 'D:\ai-quant-data\venv\Scripts\python.exe' -m pytest tests -q                    # 每次改动后必须 702 passed
& 'D:\ai-quant-data\venv\Scripts\python.exe' scripts\preflight_audit_fixes.py --strict
# 行数看板
(Get-ChildItem aiq -Recurse -Filter *.py | Get-Content | Measure-Object -Line).Lines
```

## 5. 现状与下一步

- 已完成：归档（68 文件）+ 死配置清理。
- 下一步（建议明天，需你确认）：A 档 1~3（-1,000~1,500 行，低风险）；B 档注释迁移按文件分批（每批 ≤3 个文件、跑全量测试、可回滚）。
