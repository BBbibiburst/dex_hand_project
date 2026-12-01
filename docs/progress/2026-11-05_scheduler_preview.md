# 调度预览补全

此前 CLI 的 `dry-run` 仅返回已有队列状态，没有显示将要执行的候选。本次改为调用与正式入口相同的 `enqueue_next` 调度器，在系统临时目录的 SQLite 副本上计算下一条任务。已有数据库通过 SQLite 只读连接执行 backup，包含已提交的 WAL 页面；没有数据库时，仅在临时目录建立空队列。不会调用真实队列初始化、领取任务、恢复租约、仿真或渲染。

输出包含任务、模板、资产、候选序号、seed、扰动条件和完整候选 payload。`ENQUEUED` 仅表示临时副本中的调度结果，`jobs_persisted=0` 明确表示未登记真实任务。该预览不是正式生产准入检查，也不预测后续执行的成功率。生产进程持续运行时，预览只代表快照时刻。

实际执行：

```sh
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/five_task_production.py dry-run --config configs/five_task_production.json
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python -m pytest -q tests/test_production_preview.py tests/test_production_scheduler.py
```

默认配置返回 `lift_sugar`、候选序号 0，真实生产队列尚不存在，未创建其目录。定向测试 5 passed，相关 Ruff 通过。测试覆盖无队列时不创建数据目录、已有队列 jobs/events 不变，以及预览与随后正式调度决策一致。首次测试因测试目录不是 Python package 导致导入失败，改用 pytest 的测试模块导入后重新执行通过。

小时级耐久测试仍未通过；本次未重新运行该测试，也未启动正式生产。SQLite 自动重建、失败分类及长期运行验收仍需继续完成。
