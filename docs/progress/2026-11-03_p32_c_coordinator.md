# P32-C：条件扰动与协调器首次运行

日期：2026-11-03。

## 已执行结果

两条独立短程条件测试均成功，使用完整712D及v3因果记录：

| 用例 | 新条件 | 成功 | 步数 | 时长 |
|---|---|---|---:|---:|
| lift_xy_001 | 物体X增加2mm | 是 | 447 | 22.35秒 |
| stack_goal_001 | 支撑X增加2mm、Y减少1mm | 是 | 376 | 18.80秒 |

直接比较记录的第一帧对象位置：Lift变化为`[0.00199997,0,0]`m；Stack支撑物变化为`[0.002,-0.001,0]`m。扰动确实进入新的物理场景，未修改历史NPZ。这两条未录RGB，不计为完整生产Episode，也不足以估计稳定扩增率。

协调器随后自动规划并执行一条新的Lift条件，完成在线1080p20、712D、独立低层回放、FINAL Strict、文件验收、原子完成与SQLite登记。任务ID为`lift_sugar_1fcc07789faaadf213bd`，447帧、22.35秒；worker耗时71.75秒，外层完整链路首次实测89.89秒。该单Lift用例不能直接与P31五任务混合吞吐比较。

结果目录：`outputs/five_task_p32_coordinator_2026-11-03/`。独立文件审计登记1条、验证1条，无孤儿及临时事务，仍明确标记为开发数据。续跑同一目录实际领取0条任务，已登记时长保持不变。

## 实现

- `production_conditions.py`：五任务有限范围的初态/目标条件；角度默认±0.5°、位置默认±2mm，非法字段、非finite及超范围值拒绝。
- `production_templates.py`：模板文件SHA-256、物体注册身份及实际资产内容校验，确定性条件采样。模板与资产变化后拒绝沿用旧身份。
- `production_worker.py`：独立子进程执行一项有界仿真任务，录制、独立回放，Lift另运行原FINAL Strict，写入完整结果及错误。
- `production_coordinator.py`：固定pilot预算、持久队列、单协调器文件锁、最多2worker、子进程墙钟限制、心跳、失败重试、完成结果复用、事务打包和登记。
- `production_preflight.py`：只读核对Windows F挂载身份、根分区回落、容量级、20%余量及依赖/x264。

任务队列会记录协调器和实际worker的启动身份。确认worker仍活着时，不会仅因租约观测过期就重启同一任务。

PickPlace在物体初态发生扰动时改为从新初态重新执行抓取，禁止用历史已抓取状态覆盖新初态。当前首批PickPlace模板只启用放置目标扰动，初态重求解分支还没有实际成功证据。Stack当前只验证支撑目标变化；其他任务条件分支还需要有限实测。

## 当前CLI

```sh
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/five_task_production.py preflight
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/five_task_production.py plan
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/five_task_production.py pilot --pilot-root outputs/NEW_PILOT_ROOT --max-episodes 1 --sampling-seed 32000
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/five_task_production.py pilot --pilot-root outputs/NEW_PILOT_ROOT --max-episodes 1 --resume
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/five_task_production.py status --pilot-root outputs/NEW_PILOT_ROOT
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/five_task_production.py verify --pilot-root outputs/NEW_PILOT_ROOT
```

pilot只允许项目outputs下的独立目录，每次最多5次任务尝试，不会向正式1000小时目录写数据。普通resume只处理冻结队列，不自动追加新候选。每轮报告保存在`runs/`，`summary.json`是最新一次运行摘要。首次实现只保存最新摘要，第一次续跑覆盖了首次摘要；首次89.89秒保留在本报告，worker日志及SQLite事件仍在。现已补上逐轮报告保存。

## 限制与下一步

目前库只有5条模板、4个独立资产，不能称为百物体覆盖。配置中的100物体和1000小时仍是目标。

当前`/mnt/f`实际仍是WSL根分区回落，preflight拒绝正式准入；未修改挂载配置。开发pilot已验证基础链路，但正式run/resume、持续候选追加、物体覆盖和失败优先级、最终准入及更多故障测试尚未完成。

定向回归69 passed，相关Ruff通过。下一步扩大模板兼容清单、验证其余任务条件分支，并把有限pilot协调器发展为用户可独立启动的配额生产程序。长期目标保持进行中。
