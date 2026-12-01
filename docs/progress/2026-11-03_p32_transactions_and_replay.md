# P32：独立回放与文件事务恢复

日期：2026-11-03。长期目标仍在开发中，未启动正式生产。

## 独立回放

使用新工具`apps/replay_p32_task.py`，从记录的初始物理状态重建环境，执行记录的arm7+hand6位置控制序列，使用各任务现有成功判据。每个任务一次回放，外层墙钟上限90秒。

| 任务 | 回放步数 | 最终任务成功 | 最大qpos分量差 | 说明 |
|---|---:|---|---:|---|
| PickPlace | 638 | 是 | 0.01650 | 有执行前初态 |
| Stack | 375 | 是 | 0.21678 | 早期样本无首步前状态，从首步后开始，跳过1步 |
| Push | 605 | 是 | 0 | 有执行前初态 |
| NutAssembly | 599 | 是 | 0.15080 | 有执行前初态 |

结果保存在`outputs/five_task_p32_b_2026-11-03/*_independent_replay.json`。qpos包括关节与物体位置、姿态分量，此误差不能统一解释为米；数值漂移说明这里只验证任务结果复现，未证明逐状态完全一致。Stack的首步缺失明确保留，不将其写成完整376步回放。

Lift此前另通过现有FINAL Strict工具。其余任务使用原任务判据独立回放，不称为已通过Lift FINAL profile。

## 命令时序修复与版本

在PickPlace直接执行控制的分支中，旧适配器在`ctrl`赋值后才采样，导致39D状态的命令部分包含当前动作。新增可选`prepare_recorded_control()`钩子，在赋值之前采集。普通旧环境没有此方法时，任务行为保持不变。

新采集合同为`five-task-online-v3`；新Episode打包合同为`five-task-episode-v3`。v2开发样本保留，读取器保留v2兼容支持。旧样本不会被静默标记为v3。

实际重测`pick_tomato_v3_rgb_00`成功执行638步、31.9秒，712D、双对象/目标记录和1080p20视频通过验收。逐步检查`state[t,-13:] == position_action[t-1]`：v2样本有374处不一致、最大差0.10000002；v3样本不一致0处、最大差0。v3验证器新增该时序不变量。

## 文件与SQLite事务

新增模块：

- `source/data/production_artifacts.py`：统一数组转换、源记录一致性、视频完整解码/PTS/尺寸、文件SHA-256、解码RGB内容Hash、lineage、fsync与原子目录完成；
- `source/data/production_inventory.py`：只读SQLite，逐条重新核对实际文件、时长、成功状态、资产及双Hash，报告孤儿、未完成事务与重复副本；
- `apps/package_p32_development.py`：只把已有P32实际记录打包到项目outputs中的开发目录，不运行仿真；
- `apps/verify_production_inventory.py`：输出文件与数据库对账报告。

队列领取事件记录Linux/WSL boot ID、PID和进程启动ticks。恢复既能处理过期租约，也能确认原worker已经退出，避免仅凭旧状态文件推断进程存活或因PID复用误判。

恢复逻辑会完整验证已落盘结果，再登记入库；多个或无效的临时事务保留并要求检查。重复内容原子移到`duplicates/`，不删除，也不累计有效时长。

## 实际故障注入

开发目录：`outputs/five_task_p32_transactions_2026-11-03/`。

使用同一条已生成的Push记录，分别执行：

1. 完整文件原子rename后、登记前抛出异常，进程退出；重新启动后确认旧worker死亡，验证已有文件并登记为EXPORTED。
2. 文件全部完成但rename之前抛出异常；重新启动后验证临时目录，原子完成并登记。因来源和内容均与第一条相同，状态为DUPLICATE。

两次恢复都没有再次推进MuJoCo。数据库只计1条、30.25秒，第二份完整副本保留在`duplicates/push_staged_smoke`。

实际文件审计`file_inventory_audit.json`结果：passed=true、登记1条/验证1条、孤儿0、临时事务0、独立资产1、all_formally_admitted=false。该目录只验证开发记录恢复，不能加到正式1000小时配额。

## 可复现入口

```sh
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/package_p32_development.py --case outputs/five_task_p32_b_2026-11-03/push_tomato_rgb_00 --root outputs/five_task_p32_transactions_2026-11-03 --job-id push_transaction_smoke
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/verify_production_inventory.py --root outputs/five_task_p32_transactions_2026-11-03 --database outputs/five_task_p32_transactions_2026-11-03/inventory.sqlite --output NEW_AUDIT_PATH.json
```

第一条对已有完成任务只复核，不重复登记。故障测试首次分别增加`--inject-fault after_rename`或`--inject-fault before_rename`，随后去掉该参数恢复。错误日志保留在开发目录`failures/`，任务事件保留在SQLite。

## 验证与下一步

回归范围包含原PickPlace transfer合同、P31数据合同和新增队列、配置、记录器、视频、文件事务测试。共55 passed，相关Ruff通过。文件故障测试还包含真实子进程在rename之后直接退出的场景、文件篡改拒绝、开发包禁止正式准入、重复文件隔离。

下一步整合统一运行协调器，将任务条件、源代码/模型身份、对象角色及资产Hash写入最终合同，建立正式准入条件和配置驱动模板扰动。当前还未完成百物体模板覆盖、自动连续扩增调度、长期恢复测试及用户最终交付。
