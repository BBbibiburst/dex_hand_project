# P35：任务续租与中断恢复

日期：2026-11-03

## 修复

原协调器仅在仿真worker运行期间续租。worker结束后，模型复制、视频完整解码和最终登记仍可能耗时；原租约在此期间到期，会使已完成数据无法正常登记。新增`LeaseKeeper`，续租覆盖领取后的整个任务生命周期，在打包与登记前检查续租/运行保护是否失败。

挂载检查现在覆盖打包和验证阶段，异常时设置全局停止事件。首次保护检查失败也会立即停止，避免重复领取一批必然失败的任务。正常登记与最后一次续租同时发生时，已完成的EXPORTED/DUPLICATE状态视作正常结束，不误报失去租约。

还修复了进程组清理：worker主进程已经退出时，旧逻辑不会清理仍存活的FFmpeg后代。现在即使主进程已结束，也清理该独立进程组。真实子进程测试已验证这种孤儿进程场景。

## 执行版本

正式run contract记录Python版本、MuJoCo/NumPy/SciPy版本、`source/`下Python文件及五个相关执行入口的SHA-256。恢复时与原合同比较；运行保护检查也会检测这些源码或包版本变化。它不覆盖所有非Python资产，目录资产仍按候选payload校验，机器人XML等共享资源的进一步冻结仍待完成。

## 实际恢复测试

使用已完成的Stack开发输出作为恢复夹具，原文件未修改。真实子进程领取队列后以`os._exit(42)`退出，模拟worker完成后、打包前丢失协调器owner。恢复时明确禁止启动新的物理worker，只有FFmpeg文件校验可启动。

实际结果：恢复一份已有输出并完成登记，耗时15.59秒，物理worker启动数0；新增仿真时长和新增正式生产时长均为0。该诊断目录自己的SQLite有一份导入记录，不能与原开发数据相加计时。

证据：`outputs/five_task_coordinator_recovery_2026-11-03/recovery_check.json`。

复现入口（输出必须是全新目录）：

```bash
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/check_production_recovery.py --case outputs/five_task_p32_coordinator_2026-11-03/work/stack_ring_3508633bc10066bb65d1/attempt_001 --job-file outputs/five_task_p32_coordinator_2026-11-03/work/stack_ring_3508633bc10066bb65d1/job_001.json --output outputs/<新的恢复测试目录>
```

## 定向测试

`pytest tests/test_production_*.py -q`实际63 passed；相关Ruff通过。新增测试包含：短租约超过初始期限后仍可验证、运行保护失败传播、首次保护失败、登记与续租竞态、源码变更检测、worker已退出但后代仍活着的进程组清理。

未进行新的物理仿真。原协调器五条开发数据仍为136.20秒、四个独立资产；没有新增正式数据。小时级耐久、真实F盘端到端、百物体兼容及共享资源冻结仍未完成，长期目标继续进行。
