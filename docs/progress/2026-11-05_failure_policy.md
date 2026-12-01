# 执行失败分类与重试

新增 `source/data/production_failures.py`，修改 worker、coordinator 和 queue。worker 记录 INPUT_VALIDATION、SIMULATION、REPLAY、STRICT 阶段，保留原 traceback，同时保存结构化策略；coordinator 从当前 attempt 的结果文件读取并验证策略，避免把所有子进程异常变成相同的“exit 1”。策略字段与内置类别不一致时拒绝采用，不能由结果文件自行提高重试上限。

| 类别 | 行为 |
|---|---|
| 输入合同或输出校验错误 | 隔离，不自动重试 |
| 执行超时 | 总尝试上限2次 |
| 编码管道断开 | 总尝试上限2次 |
| 明确的临时I/O错误 | 总尝试上限3次 |
| 内存不足、磁盘满或配额耗尽 | 停止本次会话，保留未耗尽的job预算 |
| 会话中断、运行保护 | 停止本次会话，保留未耗尽的job预算 |
| 未知执行错误 | 隔离并保留日志 |

各类别上限与 job 原有上限取最小值，次数包含首次执行。队列事务持久保存类别、阶段及生效上限，不因重新打开 SQLite 重置。任务本身成功或失败仍由原判据决定；完整且可验证的失败episode不因本次分类而删除。

实际验证：

1. 相关失败策略、队列、coordinator、最终验收测试初轮30 passed。
2. 补充实际worker输入校验和coordinator策略传递测试后，`tests/test_production_failures.py`最终12 passed。
3. 相关Ruff All checks passed。

实际worker测试使用临时人工资产文件及错误hash，独立启动 `apps/production_worker.py`，验证非零退出、INPUT_CONTRACT_ERROR、不进入source_episode采集。调度集成测试使用明确标注的模拟子进程失败结果，验证第一次超时PENDING、第二次QUARANTINED；没有把该测试当作物理仿真成功。

命令：

```sh
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python -m pytest -q tests/test_production_failures.py tests/test_production_queue.py tests/test_production_coordinator.py tests/test_production_finalization.py
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python -m pytest -q tests/test_production_failures.py
/home/zmy/miniconda3/envs/mujoco/bin/ruff check source/data/production_failures.py source/data/production_queue.py source/data/production_coordinator.py apps/production_worker.py tests/test_production_failures.py
```

未新运行物理episode、未启动正式生产。定期文件审计、自动索引采用和小时级耐久测试仍未完成。
