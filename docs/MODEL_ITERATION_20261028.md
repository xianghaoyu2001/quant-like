# 模型迭代记录（2026-10-28 夜 ~ 2026-10-29 晨）

目标：在 400 天/扩展窗完全 OOS 上选出优于现役 102008 的配置，明早随新程序一起上线；否则保留 102008，仅上新程序。

## 1. 实验设计（事前登记）

- 训练切点统一 `--start 2021-10-26 --end 2024-12-31`（70/15/15 + purge → 注册 train_end=2024-06-12，label_terminal≈2024-07-10）；
- 模型可用起点之后全部 OOS：**扩展窗 2024-07-11~2026-09-17（533 决策日）**、**400 日窗 2025-02-05~2026-09-17（398 决策日）**；
- 评估口径：行业中性标签 `ret_fwd_ind_neutral` 的逐日 rank IC；Top-K 用 `ret_fwd` 等权、30bp 往返成本、HAC(20)；
- 选型门槛：至少一项核心指标（IC 或 k10 alpha）配对 HAC t≥2.5 且两窗口方向一致；
- 服务器：fox-c03，nice 10；与另一用户 hancunxiao 的 fMRIPrep 批次共享（约 53/64 核被占）。

## 2. 主结果：base（102 列，含 f_industry_code） vs drop（101 列，去掉）

### 400 日窗（2025-02-05~2026-09-17，398 日，t4 口径）

| 模型 | IC | ICIR | k10 alpha净 (HAC t) | k10 回撤 | 换手 |
|---|---|---|---|---|---|
| BASE_main(200 棵 refit) | 0.1373 | 1.286 | +1.145% (+4.71) | −11.7% | 51% |
| DROP_main(200 棵 refit) | 0.1367 | 1.242 | +1.843% (+4.50) | −11.1% | 76% |
| BASE_sel(686 棵) | 0.1336 | 1.146 | +1.685% (+6.16) | −6.8% | 65% |
| DROP_sel(686 棵) | 0.1304 | 1.138 | +2.369% (+5.26) | −7.1% | 82% |

同容量配对 Δ = drop − base（HAC 20）：200 棵 k10 **+0.697pp, t=2.41**（差 0.09 未达 2.5）；686 棵 k10 +0.684pp t=2.55、k5 +1.443pp t=3.17。IC 完全不变（−0.0006, t=−0.32）。

### 扩展窗（2024-07-11~2026-09-17，533 日）

| 模型 | IC | k5 alpha净 (t) | k10 alpha净 (t) | k10 回撤 | 换手 |
|---|---|---|---|---|---|
| BASE_main(200) | 0.1224 | +0.819% (+3.83) | +0.990% (+4.71) | −11.6% | 60% |
| DROP_main(200) | 0.1229 | +1.318% (+3.53) | +1.534% (+4.17) | −17.4% | 83% |
| BASE_sel(686) | 0.1340 | +1.920% (+5.90) | +1.906% (+7.66) | −9.2% | 69% |
| **DROP_sel(686)** | 0.1299 | **+3.191% (+6.10)** | **+2.582% (+6.74)** | **−7.3%** | 83% |

配对 Δ（drop−base）：200 棵 k10 +0.544pp **t=2.15**；686 棵 k10 +0.676pp **t=2.84**、k5 +1.272pp **t=3.48**。IC 不变（+0.0005, t=0.32）。

## 3. 树数（容量）发现

- 训练流程：选择模型早停树数 686/660，但配置 `fixed_n_estimators=200` 强制回灌用 200 棵；
- 后果：回灌文件在 test 段真实预测 IC 只有 **0.0828**（选择模型 0.1284）→ 明确欠拟合；
- 400 日窗：200 棵 refit k10 +1.145%（t 4.71） vs 686 棵 sel +1.685%（t 6.16），回撤 −11.7%→−6.8%；配对 HAC t≈1.38（方向明确未达显著）；
- 扩展窗同向且更强：**容量 200→686 使 k10 alpha 从 ~1.0-1.5% 提到 ~1.9-2.6%**；
- 因此「drop 该不该做」与容量绑定：drop 在 686 棵口径两窗口显著（2.84/3.48），在 200 棵口径不显著（2.15/2.41）。

## 4. 候选模型（2026-10-28 夜训练，train_end 同 2024-06-12）

| 候选 | 变量 | 状态 |
|---|---|---|
| h10 | label_h=10 | 训练中（22:40 起） |
| trees686 | fixed_n_estimators=686（回灌路径大容量） | 排队（决策关键） |
| trees500 | fixed 500 | 排队 |
| boardneutral | label_board_neutral=true | 排队 |

## 5. 明早部署决策（待 02:00 填入）

1) 若 trees686 refit 在两窗口上 k10 比 DROP_main(200) 提升≥0.5pp 且 t_HAC≥2.5 → 部署「drop + 大容量」最新数据版；
2) 反之保留 102008，仅上程序；
3) 部署版训练：`srv_train_deploy.sh <template> <200|500|686|cv>`，`--end 2026-09-22` + `ml.train_on_all=true`（用全部标签成熟数据）。

## 6. 已就绪的上线件

- exe：21:36 构建（onedir，apscheduler dist-info ✓，tzdata/akshare ✓；`status` 冒烟通过，新 schema 生效）；
- 部署脚本：`E:\西西弗斯\lab\deploy_bundle_2029.ps1`（备份→stop_all→替换→start_all→验证→失败自动回滚）；
- 模型注册：`E:\西西弗斯\lab\register_model_generic.py`（先备份注册表，再 active/retired）。

## 7. 上线 Runbook（2026-10-29 08:00；09:15 前完成）

### 7.1 程序（无论是否换模型都要做）
```powershell
powershell -ExecutionPolicy Bypass -File E:\西西弗斯\lab\deploy_bundle_2029.ps1
# 内部：备份 -> stop_all -> 替换 aiq.exe/_internal -> start_all -> 验证(proc/sched/panel/status) -> 失败自动回滚
```
回滚（手工）：stop_all → 把 E:\aiq-portable\_backup_<ts>\{aiq.exe,_internal} 复制回根目录 → start_all。

### 7.2 模型（仅当选型通过）
```powershell
# 1) 在服务器上把选定模型重训为最新数据版（02:00 已启动，确认 DONE）
#    nohup bash /home/xianghaoyu/aiq-data/srv_train_deploy.sh <模板> <sel|686|500|200> &
# 2) 本地部署模型（scp 文件 + 注册 + status 验证）
powershell -ExecutionPolicy Bypass -File E:\西西弗斯\lab\deploy_model_2029.ps1 <model_version>
```
模型回滚：`register_model_generic.py` 每次会先写 `E:\西西弗斯\lab\registry_backup_<ts>.json`；把 102008 行的 status 改回 active、其余 retired 即可（1 分钟）。

### 7.3 上线后监控
- `aiq.exe status`：最新模型 = 选定版本；
- `data/logs/scheduler_console.log`：出现 `SimpleScheduler 启动`；
- 面板 8501 health = 200；
- 09:35 周期：特征缓存命中（asof=10-27），周期应 <2 分钟；
- 每天对账：预测分 vs 已实现 IC（前 4 周）。
