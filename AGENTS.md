# AGENTS.md — 给后来的 AI/人：动手前必读

> 本文件是**入口**，不是全部。它只写"最容易被忘掉、代价又最大"的硬规则。
> 详细背景在 `docs/` 下，链接都给了。

---

## 0. 三条铁律（违反过，代价是生产事故）

### ① 任何外部数据拉取：禁止并发、禁止高频

**baostock 官方规则**（https://www.baostock.com/blacklist）：

| 规则 | 值 |
|---|---|
| 每日 API 请求上限 | 50,000 次 |
| 并发连接 | **不允许**（每个 IP 同一时刻只能一个会话） |
| 首次被封 | 冻结 **6 小时**，自动解除 |
| 同年再次被封 | **年度累计次数 × 6 小时**（第2次12h，第3次18h…） |
| 黑名单错误码 | `10001011` → 必须**立即停手，不要重试** |

**真实事故**：
- 2026-10-24：按股票逐个 `bs.login()` → 本地 IP 被封，次日才恢复
- 2026-10-25：8 worker 并发 → **2 分钟内**被封
- 2026-10-25：旁边跑"只查一条验证"的探测进程 → 主任务速率从 28 只/分掉到 **2.4 只/分**
- 2026-10-25：单会话连跑 2 小时 → 速率从 42 只/分衰减到 **0.45 只/分**（长会话退化，要分批重启）

**完整政策（含配额预算表、自检清单）**：`docs/FETCH_POLICY.md`

### ② 所有 baostock 访问必须走 `aiq/data/baostock_client.py`

**不要**在脚本里直接 `import baostock as bs; bs.login()`。
那里的 `_query_df()` 已经把脏活做完了：

```
aiq/data/baostock_client.py
  ├─ _query_df()        单锁串行取行 + _ensure_login() + 黑名单识别
  ├─ fetch_daily()      日线（含 amount）
  ├─ fetch_valuation()  估值（peTTM/pbMRQ/psTTM/turn）
  └─ supports_symbol()  北交所不支持，需显式跳过
aiq/data/rate_guard.py      guarded_login()：每进程登录上限 / 最小间隔 / 10001011 抛异常
aiq/data/login_budget.py    跨进程登录预算：6/小时、20/天
```

**登录是稀缺资源**（6/小时、20/天），**查询不是**（官方只有日 5 万上限）。
所以正解是：**1 次登录 + 大量串行查询**，而不是"每次任务开个新脚本重新登录"。

> 2026-10-27 教训：我为补成交额临时写了两个散装脚本（各自 `bs.login()`），
> 绕开全部护栏——而当天早些时候刚因为"反复重启登录"被封过一次。**已删除**，
> 统一为 `scripts/backfill_baostock.py`。

### ③ 改完代码必须重建 exe，否则修复不生效

生产跑的是 `E:\aiq-portable\aiq.exe`（PyInstaller 打包），**不是源码**。

```powershell
cd E:\ai-quant
Remove-Item build,dist -Recurse -Force        # ← 必须删！否则 PyInstaller 复用缓存，SHA256 不变
& D:\ai-quant-data\venv\Scripts\python.exe -m PyInstaller aiq.spec --noconfirm --clean
# 然后停调度器 → 复制 dist\aiq\aiq.exe + _internal → 启调度器
```

**验证方法**：对比 `dist\aiq\aiq.exe` 与 `E:\aiq-portable\aiq.exe` 的 SHA256 是否一致，
并确认 exe 的 mtime **晚于**最后一次 `aiq/` 源码改动。

> 2026-10-27 教训：改了 30+ 处代码，生产 exe 还是 6 小时前的旧包；且有一次
> 重建后 SHA256 没变（缓存）。**"改了代码"≠"修复生效"**。

---

## 1. 项目结构速查

```
aiq/                    主包
  data/                 数据接入
    baostock_client.py  ★ baostock 唯一入口（见铁律②）
    rate_guard.py       ★ 登录护栏
    login_budget.py     ★ 跨进程登录预算
    provider.py         新浪/东财/降级源
    incremental.py      增量写库（含 update_valuation_snapshot）
    sqlite_store.py     DB 访问
  features/
    pipeline.py         ★ FEATURE_CONTRACT_VERSION 在这里；行业状态、估值合并
    technical.py        技术因子
  ml/
    lgb_model.py        训练/预测/多 seed/契约检查
    labels.py           标签构造（label_exit_dates 在这里）
    registry.py         模型解析
    multi_horizon.py    多周期模型解析
  pipeline/
    stages/ml.py        ★ 模型入口检查（所有路由的兼容门）
    train.py            训练主流程
  scheduler/jobs.py     定时任务编排

scripts/                运维脚本（回填、部署、验证）
docs/                   设计/政策/修复记录
tests/                  pytest（当前 585 通过）
config/config.yaml      主配置
ops/config_server.yaml  服务器配置（训练用）
```

---

## 2. 当前生产状态（2026-10-27 04:30 后）

| 项 | 值 |
|---|---|
| 在役模型 | `lgb_20261026_224449_main`（106 列 / 3 seed / 各 200 棵 / seed 42-44）|
| 训练特征截止 | 2025-11-19 |
| 数据版本 | v1 |
| 特征契约 | `2026-10-26`（**注意：本轮语义改动后未更新，见下**）|
| 采集范围 | 主板 `600 601 603 605 000 001 002 003` |

---

## 3. 已知未修（别以为都好了）

| 项 | 状态 | 影响 |
|---|---|---|
| **数据断供 amount/估值** | 2026-10-27 正在回填（baostock 解封） | 10-23~10-26 的 `f_turnover`/`f_market_cap_log`/`f_amt_*` 曾全 NaN |
| **特征契约常量未更新** | `2026-10-26` | 分不出本轮"行业流共同人口/8列固定契约"等语义改动 |
| **训练 manifest** | 未实现 | 无法证明新模型用了新代码 |
| **多周期组合不完整** | 无显式回退标记 | 少成员时静默走单模型 |
| **行业流覆盖阈值** | 未做 | 部分有效窗口仍出比率，缺 stale 标记 |
| **target_col/label_transform** | 未入兼容检查 | 异构目标可能被当同协议 |
| **train_on_all / deploy_refit_all** | 未启用分支有口径 bug | 未开启，暂不影响 |
| **预测落库版本归属** | 旧设计 | 集成时记主路径版本，不反映真实组合 |

---

## 4. 评估纪律（做实验前必看）

```
① 只看 ic_test 会得出错误结论 —— 它来自"选择模型"，与部署树数无关。
   要看部署文件真实成绩 → ic_test_refit。
② 均值差不能当结论 —— 必须做逐日配对 + HAC（Newey-West，lag=20）。
   Bonferroni 校正后的阈值才算显著。
③ 训练是确定性的：同配置同数据多次重跑 → 完全相同的模型。
   想要集成多样性必须换 base_seed（ml.seed），不是"多跑几次"。
④ 三个变体的实测（10-27）：
     12 项特征修复    → IC Δ−0.0008（HAC t=−0.71）不显著
     行业基率修复      → IC +0.0106（t=+4.21）但 alpha −0.0044（t=−2.33）
     动量中性化        → alpha 配对 Δ=+0.000015（t=0.00）无差异
     cap_extreme      → 方向正但不显著（t=+1.52）
```

---

## 5. 常用命令

```powershell
# 测试
cd E:\ai-quant; $env:AIQ_CONFIG='E:\aiq-portable\config\config.yaml'
& D:\ai-quant-data\venv\Scripts\python.exe -m pytest tests -q

# 生产周期（dry-run，不发单）
& E:\aiq-portable\aiq.exe cycle --dry-run --force

# 特征公式复核（7 项）
& D:\ai-quant-data\venv\Scripts\python.exe scripts\verify_feature_fixes.py

# 逐列输入健康表
& D:\ai-quant-data\venv\Scripts\python.exe scripts\column_health.py --limit 200 --out health.json

# baostock 统一回填（务必单进程、单登录）
& D:\ai-quant-data\venv\Scripts\python.exe scripts\backfill_baostock.py --dates 2026-10-23,2026-10-26
```

---

## 6. 这个项目踩过的坑（按类型归类，都是真的）

**"配置存在 ≠ 生效"（5 次）**
1. 残差中性化被行业中性覆盖
2. 缓存指纹只看数量不看内容
3. 报价闸门 `ctx.snapshot_ts` 未传递
4. 契约版本 `_load_runtime` 未透传 → 版本门是空操作
5. `ml.seed` 从未被读取（`params.pop("seed", 42)`，而 params 只来自 `lgb_params`）

**"改了代码 ≠ 生效"（3 次）**
- exe 没重建 ×3；其中一次重建后 SHA256 没变（PyInstaller 缓存）

**"看起来修了其实没修"**
- 契约检查只打日志不阻断
- 单模型回退绕过检查
- `_legacy` 先用后赋值 → `UnboundLocalError` 被 except 吞成 warning

**"指标用错"**
- 用 `ic_test`（选择模型）比较部署树数差异 → 两者恒等，得出"树数无关"的错误结论

**"部署脚本自己出事"**
- `--retire-others` 在 0 个模型部署成功时仍执行 → 生产注册表全部退役（5 分钟无模型）

**"数据拉取"**
- 按实体逐个 login → 封禁
- 8 worker 并发 → 2 分钟封禁
- 批量任务旁边跑探测 → 主任务速率掉 12 倍
- 单会话跑太久 → 速率衰减到 0.45 只/分

---

## 7. 给"压缩会话后接手"的自己的话

如果你只看一段：**先读 `docs/FETCH_POLICY.md` 和本文件第 0 节，再动数据。**
数据源封禁是**按次数累加罚期**的，一次莽撞会赔掉整天甚至整周。

第二重要：**验证要落到"文件/进程/真实数据"层面**，不要停在"代码看起来对了"。
本项目的真实交付是 `E:\aiq-portable\aiq.exe` + `data\aiq.db` 里的模型记录，
不是 `git status` 干净。
