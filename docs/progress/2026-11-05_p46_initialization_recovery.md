# P46：初始化中断恢复

修复首次启动在创建目录、写配置、建库或初始入队之间退出后无法恢复的问题。本次不运行物理episode。

新增 `production_bootstrap.py`：在创建数据目录之前，在同级保留版本化启动意图，绑定数据根、队列路径、配置、seed和执行合同。启动锁转交给协调锁之后，配置与合同通过临时文件、fsync和原子rename写入。各步存在且内容一致时复用，内容不同时拒绝覆盖。

只有初始化完成标记写入后才允许worker执行。恢复未完成初始化时，核对尚无attempt或已登记数据，以持久jobs数量补齐初始入队，不重置候选编号。SQLite只在已验证的启动意图和未完成屏障下允许补建缺表；未知表、执行历史或登记数据阻止自动初始化。

`serve`和canary驱动能识别“仅有启动意图、尚未建库”的状态并选择resume。正式resume仍先执行F卷保护；不因初始化恢复而允许根分区生产。已完成数据丢失冻结配置时不会重新制造一份配置掩盖错误。旧历史目录无启动意图，不自动接管。

## 真实进程故障测试

每个位置独立启动测试进程，调用真实初始化/队列代码后执行 `os._exit(42)`：

1. 启动意图已保存，数据目录尚未创建。
2. 配置已保存，数据库尚未建立。
3. SQLite文件已创建但为0字节。
4. 仅jobs表已提交，其余表尚未创建。
5. 第一条任务已持久入队，第二条尚未入队。

随后调用真实coordinator恢复，使用零有效会话预算阻止任何仿真worker。五个位置均恢复到两条PENDING、0次执行，初始化完成标记有效，没有额外候选。另验证更换seed和接管无归属目录会被拒绝。

实际命令：

```sh
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python -m pytest -q tests/test_production_bootstrap.py tests/test_production_coordinator.py tests/test_production_supervisor.py tests/test_production_index.py
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python -m pytest -q tests/test_production_*.py
/home/zmy/miniconda3/envs/mujoco/bin/ruff check source/data/production_*.py apps/five_task_production.py apps/production_worker.py apps/run_production_canary.py tests/test_production_*.py
```

结果：初轮相关32 passed；最终全部生产测试153 passed（19.63秒），Ruff All checks passed。未降低物理/成功/Strict标准，未伪造物理数据。

这些是进程退出故障测试，不是F盘掉电、WSL重启或一小时耐久通过。实际F卷当前仍未挂载，正式生产未启动。
