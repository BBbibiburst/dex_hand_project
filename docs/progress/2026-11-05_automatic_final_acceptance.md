# 自动文件验收

此前 coordinator 以队列配额完成作为停止原因，完整文件验收需要另行运行 `report`。本次接入 `production_finalization.finalize_dataset`：所有 worker 结束后，若队列配额完成，自动调用现有的独立文件报告。报告重新读取实际 episode、视频、模态、来源和索引，按真实唯一时长及正式准入计算结果。

完整报告保存到数据目录之外的同级新目录，不覆盖既有报告。运行 summary 保存报告路径及文件验收结果；最终验收耗时纳入本次会话墙钟时间。

停止状态：

- `QUOTA_COMPLETE_FILE_VERIFIED`：队列与文件验收均通过。
- `QUOTA_COMPLETE_FILE_REJECTED`：文件证据不支持队列完成结论；CLI 返回 2。
- `FINAL_REPORT_FAILED`：报告抛出异常；CLI 返回 2，并保留原错误及独立失败记录。

测试在临时目录中故意把空队列的 `complete` 改成 True，实际运行 coordinator 和真实文件报告，验证生成的报告仍为零秒、不通过，并写入对应停止状态。另测试报告异常留存和 CLI 非零退出。未通过放宽小时或资产要求使测试成功。

实际验证：

```sh
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python -m pytest -q tests/test_production_finalization.py tests/test_production_coordinator.py tests/test_production_acceptance.py
/home/zmy/miniconda3/envs/mujoco/bin/ruff check source/data/production_finalization.py source/data/production_coordinator.py apps/five_task_production.py tests/test_production_finalization.py
```

结果：17 passed；Ruff All checks passed。测试没有执行新物理 episode，也没有启动正式生产。尚未完成的自动索引采用、失败分类、定期审计与小时耐久要求继续保留。
