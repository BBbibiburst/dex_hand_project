# P33：模板目录与增量调度

日期：2026-11-03

## 模板目录

实际构建并校验`outputs/five_task_p33_catalogue_frozen_2026-11-03/`，包含443条候选、101个独立候选资产。按任务为Lift 210、PickPlace 100、Stack 41、Push 91、NutAssembly 1。清单保存资产、manifest及递归来源依赖的SHA-256，加载时重新核对。两条需要旧RL持物初态的Stack候选被排除，原因见`excluded_templates.json`。

该数量表示历史候选池。没有执行443条重验证，也没有证明当前系统已覆盖100个成功物体。新增配置为`configs/five_task_production_catalogue.json`，原有开发配置保留。

PickPlace的旧RL来源不能再用中途恢复接近状态的方式生成新数据。独立执行入口已改为从reset重新执行抓取；该来源分支尚未进行新的物理验证，不能宣称兼容。

## 增量调度

新增`source/data/production_scheduler.py`，优先补足任务时长缺口和未覆盖资产，再选择使用较少的模板。连续失败或重复达到配置上限后隔离模板，不把其未完成配额转给其他任务。模板计数、候选编号与终态一起写入SQLite事务，重启后继续编号。

有界pilot默认恢复已有任务；只有明确添加`--append-candidates`才允许补充候选，仍受本次`--max-episodes`限制。每次运行报告单独保存在`runs/`，避免最新状态快照覆盖运行记录。数据库入口拒绝不兼容的旧表结构，不修改P31 inventory。

## 实际续跑

运行命令：

```bash
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/five_task_production.py pilot --pilot-root outputs/five_task_p32_coordinator_2026-11-03 --max-episodes 1 --sampling-seed 32000 --resume --append-candidates
```

本次选择`nut_000_ab25a6dd140e8e9d72fe`，真实执行并登记成功，独立回放通过；648帧、32.4秒，worker耗时80.37秒，整个调用105.74秒。没有重复编码旧轨迹充当新时长。

独立`verify`重新读取两个登记Episode：共54.75秒，两个独立资产，均通过712D触觉、动作因果、视频完整解码、帧数、PTS、分辨率及哈希检查，没有孤立或暂存目录。两条仍为`development_verified_not_formal_production`。

## 剩余工作

本轮工程检查：`pytest tests/test_production_*.py -q`实际44 passed；相关新增生产模块、入口及测试的Ruff检查通过。扩展目录`plan`重新加载443条候选并完成资产/依赖校验。

当前只有有界开发协调器，正式持续run/resume及正式准入仍未交付。对象角色与模型版本证明、候选池的当前成功覆盖、小时级恢复与资源保护验证、用户运行手册仍需完成。当前`/mnt/f`为根分区回落，正式启动检查必须拒绝；没有修改挂载配置。

本轮未启动1000小时生产，未commit/push，未修改物理参数、成功判据或旧数据。
