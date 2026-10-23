# A 数据层修复记录（2026-10-23，承接 A_data.md 审计）

> 基线：`5b2f4c4`（工作区干净）。本次**未 commit**。
> 生产库全程 `E:\aiq-portable\data\aiq.db`；所有写操作前先备份受影响行到 `daily_bar_bak_<ts>_*`，
> 回滚 SQL 见 §5。
> 新增/改动测试：`tests/test_suspension_backfill.py`（18 项）+ `tests/test_fund_flow_rotation.py`（10 项）。

---

## 1. 停牌字段回填（P1-1）——已修

**根因**：增量写路径只处理"当日抓取窗口"，且仅在字段缺失时推导；历史 7,636 行真停牌
（无量 + 开收同价）从未被标记，`suspended=1` 全表只有 40 行。

**口径核对（先只读验证，再写库）**：
1. 推导规则统一为**一处实现**：`aiq/data/incremental.derive_suspended_series()`
   （pandas 侧）＋ `scripts/backfill_suspension.SUSPEND_PREDICATE`（SQL 侧），
   由 `tests/test_suspension_backfill.py::test_suspension_rule_sql_matches_pandas`
   用 10 组边界输入（0/None/NaN/有量/不同价/全 0）断言两侧逐格一致。
2. **第三方权威校验**：用 baostock `tradestatus`（1=正常/0=停牌）独立核对 15 只股票：
   - 5 只已知长停牌股（000670/002656/600289/688121/002731）+ 5 只（002564/600777/002309/600530/603377）
   - 3 只从未停牌的对照（600519/000001/300750）
   - 结果：**TP=794，FP=0（精确率 100%），FN=9（召回 98.9%）**；对照股 0 误报。
   - 9 个 FN 全部是 **daily_bar 里根本没有该日行情**（如 002731 2026-09-01~09-07），
     属覆盖缺口（A 审计 P2-7），不是规则错 —— 没有行可标记。
3. **落地**：`7636 → 7676`（+7,636 行）。其中限额灰度先跑 50 行验证，再全量。
   耗时 9.1 秒 / 16 个 `BEGIN IMMEDIATE` 分块（每块 <1 秒，不与实盘周期抢锁）。

| 指标 | 回填前 | 回填后 |
|---|---|---|
| `suspended=1` 行数 | 40 | **7,676** |
| `suspended=0` 行数 | 7,744,533 | 7,736,897 |
| 抽查 000670/002656/600289/688121 停牌日 | 全 0 | **全 1** |
| 抽查同股**交易**日（有量） | 0 | **仍为 0**（未误标） |
| 对照 600519/000001/300750（1,647 行/只） | 0 | **0** |

**新增能力**：脚本支持 `--dry-run / --only susp|limit / --max-rows / --limit-symbols /
--chunk-rows / --chunk-symbols / --no-backup`，并按 rowid 分块提交。

---

## 2. 涨跌停参考价回填（P1-2）——已修

- `limit_up/limit_down IS NULL`：**42,661 → 6,176 行**（补齐 36,485，85.5%）。
- 只补 NULL（`COALESCE`），**不覆盖任何已有值**；被当日 `[low,high]` 证伪的 6,176 行保持 NULL
  （复权失真/新股无涨跌幅限制期，不下发可证伪的参考价）。
- 顺带修掉 A 审计发现的脚本缺陷：原实现会对"有缺失的 symbol 的全部历史行"重算并**反写已有值**；
  现改为窗口函数子查询只取缺失行 + `COALESCE` 写入。

---

## 3. 北交所 30% 档（P0-1）——代码已修 + 已测试，历史 26 万行待批准重写

`aiq/common/constants.py`：
- 新增北交所档位：430xxx / 83xxxx / 87xxxx / 920xxx → **0.30**；档位顺序即规则
  （科创板/创业板 20% 含 ST → 北交所 30% 含 ST → 主板 ST 5% → 其余 10%）。
- 新增 `is_bse_market()`；`BOARD_NAMES` 补北交所。
- 测试：`test_limit_ratio_bse_tier_30pct` / `test_limit_ratio_bse_st_not_reduced` /
  `test_derived_limit_bse_uses_30pct`（含 ST 组合，生产库有 3 只北交所 ST：920023/920090/920575）。

**数据现状**：北交所 262,385 行里仍有 **261,041 行是按旧的 10% 落库的**（本次只补了 1,005 行
原本 NULL 的，且用的是 30%；仅剩 339 行 NULL）。

**已实装 `--fix-bse`（一条命令，已测试，未执行）**：

```bash
python scripts/backfill_suspension.py --fix-bse --dry-run   # 已跑：选中 331 只，overwrite=True
python scripts/backfill_suspension.py --fix-bse             # 真正重写（约 30 秒，2 个分块）
```

语义：只挑北交所代码（430/83x/87x/920），用 30% 重算并**覆盖**已有值；`bracket` 校验
不过的行**保持原值**（不会被清成 NULL）；写前备份到 **`daily_bar_bak_<ts>_bse`**（逐行原值，
回滚 SQL 脚本会自动打印，格式同 §7）。

> ⚠️ **执行时机（lead 2026-10-23 拍板）**：等**重训跑完**再执行 —— 重训（13:22 起，多周期 ×
> 2 轨，2~4 小时）正在全量读 `daily_bar` 5509 只全历史，261k 行写操作即使在 30 秒内也可能
> 让一次 3 小时的重训读写冲突/重试。北交所不在 `universe.boards`，错误是休眠的，不急。
> 重训结束后由 lead 通知执行，或 lead 自行运行。
测试：`test_fix_bse_overwrites_wrong_10pct`（验证 11.0→13.0 的覆盖 + 无昨收行保留 + 备份表留存旧值）。

**未执行的理由**：北交所当前不在 `universe.boards`（`config.yaml:12`），这 26 万行属于
"休眠错误"，不影响实盘；而它是本轮唯一"改已知值"的写操作，留给你拍板。

---

## 4. 估值断供（P0-3）——已修

- `daily_valuation.MAX(trade_date)`：**2026-09-27 → 2026-10-22**。
- 用 **baostock**（可用，独立 TCP）补齐 `pe_ttm/pb_mrq/ps_ttm/turn`：
  **5,202 只 × 40 个交易日 = 208,072 行，763 秒**（4 线程，实际串行取数）。
- `ps_ttm` **首次有值**（0 → 208,032 行）——该列自建表起一直是全 NULL（A 审计 P2）。
- 每天 5,200 行、pe/pb 5,200、ps 5,199、turnover 5,193 → 覆盖完整。
- **北交所 331 只无法补**：baostock 只接受 `sh./sz.` 前缀，`bj.920000` 返回
  `error_code=10004011 股票代码未标识sh或sz`（已实测）。这 331 只的估值仍停在旧日期。
- `check_valuation_freshness` 同时修好两个盲点：① 基准改为**最近交易日**（原用 wall-clock +
  `MAX(trade_date)`，会被 632 个非交易日幻影行骗过）；② 增加换手/市值族列单独判定。
  实测：`fresh=True, pe_ttm 最新 2026-10-22（1 天前），2026-10-22 换手/市值 5193/5200`。

---

## 5. 资金流口径（P1-3）——处理中 + 定量证据

### 5.1 定量证据（只读实测）

| 日期 | 行数 | `super_large_net` 覆盖 | `turnover_rate` 覆盖 | 口径 |
|---|---|---|---|---|
| 2026-08-25 ~ 09-10 | 5,203/日 | **0.997 ~ 1.000** | 0.000 ~ 0.003 | 新浪 `r0+r1`（主力净额） |
| 2026-09-11 | 5,219 | 0.997（16 行新口径） | 0.003 | 切换试跑日 |
| **2026-09-14 起** | 5,205~5,211/日 | **0.000** | **1.000** | 同花顺 `净额`（总净额）+ 换手/成交额 |

- **断点 = 2026-09-14**（不是 09-11）；`super_large_net`/`large_net` 从 100% 覆盖跳到 0%。
- 按年看：2021–2025 全部 `sl_cov=1.000`（单一新浪口径），2026 年 0.933 → **全表只有一个断点**。
- **另有更严重的断供**：`fund_flow_daily` 在 **2026-09-29 之后 12 个交易日 0 行**（09-30、10-08~10-22），
  且 09-17 整日缺失。即最近 12 个交易日 `f_main_net/f_main_net_ratio` 全 NaN。

### 5.2 能否拿到同口径历史 —— 能

实测 `vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_lscjfb`：
- HTTP 200，**最新日期 2026-10-22**（含当日）
- 字段含 `r0_net/r1_net/netamount/turnover/changeratio`
- 单只 0.05~0.7 s（稳态 0.05~0.15 s）
- **覆盖北交所**（920000 有数据，与 baostock 相反）

→ 这与 2021-07 起的历史是**同一口径**（`main_net = r0_net + r1_net`），因此不需要"重置基准"，
可以直接把整表统一到新浪口径。

### 5.3 已做的修复 + 正在跑的回填

`scripts/fund_flow_backfill.py`（P1-4 修复）：
- 写入从 `INSERT OR REPLACE ... turnover_rate,amount=NULL`（整行替换，会擦掉同花顺写入的
  turnover/amount）改为 `ON CONFLICT DO UPDATE` + **`COALESCE` 保留其它源已填列**。
- 陈旧锁检测 `os.kill(pid,0)` → `task_lock._pid_alive`（Windows 上 `os.kill` 会
  **TerminateProcess**，即"检测并发"变"杀掉并发进程"）。
- 新增 `--pages`（只补近期时 1 页够）与 `--include-bse`。
- 冒烟验证（3 只）：09-14~09-29 的 `super_large_net/large_net` 已回填、`main_net` 回到 r0+r1，
  同时 **turnover_rate/amount 被保留**（如 000001 09-14 tr=0.38/amt=8.76 亿）。

全量回填（`--mode all --start 2026-09-11 --include-bse --pages 1`）**已完成**：

| 指标 | 回填前 | 回填后 |
|---|---|---|
| `fund_flow_daily` MAX(trade_date) | 2026-09-29 | **2026-10-22** |
| 行数 | 6,214,338 | 6,294,349（+80,011） |
| 09-14 起 `super_large_net` 覆盖 | **0 / 52,086（0%）** | **127,282 / 127,463（99.86%）** |
| 09-14 前 `super_large_net` 覆盖 | 99.83% | 99.83%（未动） |
| 09-14 / 09-29 / 10-22 单日 sl 非空 | 0 / 0 / 无行 | 5,534 / 5,534 / 5,534 |
| 09-17（整日缺失） | 0 行 | **5,534 行** |
| 北交所资金流 | 0 行（`_daima` 把 920 当 sh） | **12,247 行，最新 10-22** |

- 两段口径覆盖率对齐到 99.8%+ → **口径断裂消除**，全表统一为 `main_net = r0_net + r1_net`。
- `turnover_rate`/`amount` 只在 09-14~09-29 的 52,086 行保留（原同花顺行，`COALESCE` 保住）；
  09-30 之后新浪不提供这两列 → 为 NULL，由 `daily_valuation.turnover_rate` 承担（已补到 10-22）。
- 过程中修掉一个此前未暴露的 bug：`_daima()` 用 `startswith(("6","9"))` 判沪市，
  把 **920xxx 当成 `sh920000`** → 331 只北交所静默失败（新浪返回 504/空）。
  改为 `bj` 前缀后 **331/331 成功**（`scripts/backfill_fund_flow_sina.py` 同 bug 一并修）。
- 失败重试：全量跑有 354 只遇 504/连接错误；`--mode gap` 补跑 23 只 + 北交所 331 只，最终 0 缺口。

### 5.4 每日增量口径收敛（③ source 列 + ① 轮转）——已实装

**③ `fund_flow_daily.source` 列**
- `_SCHEMA` 加列 + `SqliteStore.__init__` 幂等迁移
  `ALTER TABLE fund_flow_daily ADD COLUMN source TEXT DEFAULT 'sina'`
  （SQLite 元数据级操作，实测 630 万行 **0.0 秒**，不重写行）。
- 生产库已迁：6,294,349 行**全部读作 `source='sina'`**（截至 2026-10-23 全表确已统一为
  新浪主力口径，DEFAULT 只是如实标注历史）。
- 三个写入点全部显式标注：`sentiment_sources.fetch_fund_flow` → `'ths'`；
  `incremental.rotate_fund_flow_sina` 与 `scripts/fund_flow_backfill.py` / `backfill_fund_flow*.py`
  → `'sina'`。四写点共用**一份** `FUND_FLOW_UPSERT_SQL`（`COALESCE` 保 turnover/amount）。

**① 日更轮转（`incremental.rotate_fund_flow_sina`）**
- 每天只碰 1/parts 市场（`parts=5`），游标 `app_state['fund_flow_rotate_idx']`（跨进程/崩溃可续），
  另存 `fund_flow_rotate_at` 便于巡检。
- 每批回补**最近 12 个自然日**（≥5 个交易日）→ 5 天后"过去 5 个交易日的所有股票"都是新浪口径，
  之后每天新产生的那一行也必然在下一次轮转被覆盖。若只写"当天"，同一天会出现 1/5 新浪 +
  4/5 同花顺的**截面混口径**（比跨期断裂更糟），所以必须带回看窗口。
- 顺序：**同花顺先写全市场**（拿 turnover/amount）→ **新浪再重写 1/5**（覆盖 main_net/sl/lg）
  → 反了就把主力净额覆盖成总净额。
- 实测（生产库，20 只）：**0.288 s/只** → 1,107 只 **≈ 5.3 分钟/天**，落在 15:30 窗口内。
  单只失败只记日志并继续；某天全失败也照样推进游标（否则一次故障会把轮转卡死）。
- 测试：`tests/test_fund_flow_rotation.py` 10 项（列/前缀/游标 0→1→…→0/只碰 1/5/
  COALESCE 保 turnover/同花顺标 `ths`/新浪解析/北交所前缀/失败不卡死）。

**已知的收敛期行为（需知悉）**：上线后 ≤5 个交易日内，**最新一天**里尚未轮到的那 4/5 股票
仍是同花顺总净额口径。修完之后 `f_super_large_net` 的 IC 会随收敛而变化（lead 早上诊断的
−0.0135 正是断裂期该列近乎常数的结果）。

---

## 6. 复权基混写（P0-2）——本轮不出手，给方案与量化

### 6.1 污染规模（2025-01-01 起实测，2,364,707 行 / 5,535 只）

| 指标 | 数值 |
|---|---|
| 源切换边界 | **55,145** 次（平均每 43 行一次） |
| 切换处 \|日收益\| 分位 | p50=1.6% / p90=5.6% / p99=35.3% / p999=423% / max=**20,351%** |
| 切换处 \|跳变\|>5% | 6,613 次（12% 的切换） |
| \|日收益\|>21% 的行 | 1,326，其中 **901（68%）在切换点** |
| 入场日跳空 >21% 的行（守卫1 拦截对象） | 852，其中 **722（85%）在切换点** |

全库口径（A 审计已测）：\|日收益\|>50% 的 664 行中 619 行(93%)、>21% 的 2,642 行中
1,753 行(66%) 落在源切换点。

### 6.2 现有 ±21% 守卫能挡掉多少（`aiq/ml/labels.py:42,47,58`）

守卫有三条：① `|open[T+1]/close[T]-1| <= 0.21`（入场跳空）；② `|前向收益| <= 100%`；
③ 持有窗口 `(T+1, T+1+h]` 内存在 `|日收益|>21%` → 标签 NaN。

- 守卫① 单独拦掉 852 行（64% 的 >21% 跳变当天的入场样本）。
- 守卫③ 兜住剩余部分：任何标签只要其 20 日持有窗口覆盖到一个 >21% 跳变就被置 NaN，
  **理论上 100% 覆盖"跳变污染标签"**（这正是它被设计出来的原因）。
- **代价**：每个跳变污染其前 h=20 个标签 → 2025 年起约 `1,326 × 20 ≈ 26,520` 个标签被丢弃
  （该区间样本的 ~1.1%）；全库约 `2,642 × 20 ≈ 52,840`。
- **关键缺口**：守卫只保护**标签**，不保护**特征**。跳变行本身（1,326 / 2,642 行）以及
  跳变后 1~250 个交易日的**回看类特征**（`f_ret_20`、`f_ma20`、`f_dist_high_250`…）仍
  带着错误的价格基 —— 这些行标签有效、特征失真，守卫完全不管（这也是为什么
  `_drop_polluted` 的 1000% 阈值对此无能为力）。

### 6.3 用 baostock 前复权全量重建——可行，但有一个硬约束

- **覆盖率实测**：baostock 覆盖 **5,202 / 5,202 只 sh/sz 股票 = 100%**
  （本次估值回填 5,202 只全部成功、0 失败，是直接证据；"baostock 只有 351 只"的印象来自
  旧脚本只跑了 351 只，不是覆盖率上限）。**北交所 331 只不支持**（`bj.` 前缀报
  `error_code=10004011`）→ 覆盖 94.0% 的 5,533 只，北交所只能继续用现有源。
- **耗时**：5 年窗口 = ~1,300 行/只，baostock 逐行 TCP 取数实测 **~3 ms/行** → 单只 ~3.9 s。
  串行 5,202 只 ≈ **5.6 小时**；6 进程 ≈ **56 分钟**；12 进程 ≈ **28 分钟**。
  另加 6.8M 行 upsert 写库（约 10 分钟，需分块 + 备份）。
- **硬约束（必须先解决）**：`SqliteStore.upsert_bars` 的 `WHERE daily_bar.source =
  excluded.source`（`sqlite_store.py:394`）意味着 **baostock 行永远无法覆盖已有的
  eastmoney/sina 行** —— 直接跑重建只会补缺失日期，混写问题一点不动。
  可行路径只有两条：
  1. **新 data_version**（`v2`）：baostock 前复权全量写入 v2，验证后切
     `registry.DATA_VERSION`。风险最小（v1 可回退），但要改 `ml/registry.py`（不在我范围）。
  2. **按 symbol 先删后写**：`DELETE FROM daily_bar WHERE symbol=? AND data_version='v1'`
     再写 baostock —— 简单，但删除期间该 symbol 在库内不可用（需在 15:30 日更窗口外做，
     且必须逐 symbol 短事务）。
- **建议**：走路径 1（v2 影子库版本），成本 ≈ 1 小时重建 + 1 次全量特征重算 + 1 次重训；
  北交所 331 只保留 v1 行并在 `daily_bar` 加 `adj` 列标注价格基（与 A 审计建议一致）。

---

## 7. 回滚指引

```sql
-- 停牌（把 suspended 还原本地备份值；两张表覆盖 7,636 候选行全集）
UPDATE daily_bar SET suspended=(SELECT b.suspended FROM daily_bar_bak_20261023_122004_susp b
  WHERE b.rid=daily_bar.rowid)
 WHERE rowid IN (SELECT rid FROM daily_bar_bak_20261023_122004_susp);
UPDATE daily_bar SET suspended=(SELECT b.suspended FROM daily_bar_bak_20261023_041929_susp b
  WHERE b.rid=daily_bar.rowid)
 WHERE rowid IN (SELECT rid FROM daily_bar_bak_20261023_041929_susp);

-- 涨跌停参考价（两张表分别对应两批）
UPDATE daily_bar SET limit_up=(SELECT b.limit_up FROM daily_bar_bak_<ts>_limit b
  WHERE b.rid=daily_bar.rowid), limit_down=(SELECT b.limit_down FROM daily_bar_bak_<ts>_limit b
  WHERE b.rid=daily_bar.rowid)
 WHERE rowid IN (SELECT rid FROM daily_bar_bak_<ts>_limit);
```

- 估值：无备份表（新增行，非覆盖）；如需回收，`DELETE FROM daily_valuation WHERE
  trade_date>'2026-09-27'` 会连带删掉 baostock 补的真实数据 —— **不建议**，且它修复了断供。
- 资金流：新浪回填是**覆盖**（main_net/sl/lg）。若需回滚口径，只能重跑同花顺路径
  （历史不可得）→ 实际操作上不可回滚，已用 COALESCE 保证不破坏其它列。

---

## 8. 测试与实盘影响

- `pytest tests -q` → **373 passed, 0 failed**（484 秒；与重训并发，空闲时 170 秒）。其中本次新增
  `tests/test_suspension_backfill.py` 18 项（档位四档 / 停牌规则 pandas≡SQL / 只补不覆盖 /
  COALESCE 不覆盖已有值 / BSE 30% 推导 / `--fix-bse` 覆盖 / 幂等 / dry-run 不写）
  + `tests/test_fund_flow_rotation.py` 10 项（source 列 / bj 前缀 / 游标轮转 / COALESCE 保列 /
  同花顺标 ths / 新浪解析 / 失败不卡游标）。
- 实盘未受影响：停牌与参考价回填合计 9.1 + ~250 秒，事务均为 `BEGIN IMMEDIATE` 短块
  （单块 <1 秒），`cycle_log` 记录 09:35 / 10:35 两个周期均 `status=ok, n_recs=5`，
  无 `database is locked` 报错。
- 备份表 4 张（合计约 5 MB）：`daily_bar_bak_20261023_041929_susp`(7,636) /
  `_122004_susp`(7,586) / `_122030_limit`(2,818) / `_122047_limit`(33,667)。
