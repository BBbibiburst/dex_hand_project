# P43：启动时索引恢复

本次在P42文件重建基础上增加自动采用流程，供运行/恢复入口在独占协调锁下使用。只对SQLite物理损坏、空的既有索引或quick_check明确失败进入重建；其他数据库访问错误和不兼容schema不当作可重置的索引。

流程：核对现有配置/执行合同 → 独占锁 → 检查数据目录的真实worker/FFmpeg进程 → 新目录重建 → 独立文件审计 → fsync激活证据 → 原子切换活动指针。所有旧索引及损坏现场保留。

未完成任务必须有一致的不可变payload和正确job/candidate身份。历史次数不能恢复，按原预算耗尽隔离；不伪造RUNNING，不给旧任务新的重试机会。模板最大候选序号由已保存任务恢复，后续调度从下一序号开始。登记数据全部重新核验hash、视频、模态、来源与独立回放证据。未完成事务或孤立文件使全库审计失败时不激活。

新增 `production_index.py`。status、dry-run、verify、report和相关开发入口均解析同一活动指针。指针绑定原数据库、数据根目录和合法恢复目录，拒绝指向无关SQLite。手工 `rebuild-index` 继续只生成候选，不自动采用。

Python 3.10没有SQLite扩展错误码属性。首次测试因此拒绝识别人工损坏索引，出现3个失败；增加两个精确SQLite损坏消息兼容分支后重新通过。没有将任意DatabaseError都解释为损坏。首次Ruff另发现未使用导入及canary第二处旧队列读取，均已修正。

## 实测

隔离控制目录：`outputs/five_task_p43_auto_recovery_2026-11-05/`。

源文件只读使用P41数据。测试人为创建另一个损坏索引，不破坏P41真实索引；持有P41已有协调锁后执行 `open_inventory`。结果：

- 恢复8条EXPORTED，2条未知重试任务QUARANTINED；各模板最大候选序号保持1。
- 新增仿真秒数0；重建不新增有效小时。
- 原P41索引前后SHA-256均为 `f0e406abaf0b5c2d2adacc490faa5b976e0593b046b2efe32dccd35839057ecc`。
- 实测墙钟111.85秒，包含两轮独立文件/完整视频检查。
- 激活新索引位于 `outputs/five_task_p41_hour_canary_2026-11-03/dataset_index_recovery/`；该指针属于本次隔离控制目录，不修改P41原控制配置，不恢复旧canary。

结果、路径和时间见 `outputs/five_task_p43_auto_recovery_2026-11-05/result.json`，激活证据与重建报告见其活动索引所在目录。

## 测试与边界

相关重建、活动索引、状态、调度、配置、coordinator、最终验收、canary和兼容入口37 passed；后续补充多worker异常及时停止后，coordinator及最终验收11 passed；相关Ruff通过。另实际创建短时无仿真的占位进程验证数据目录PID识别和无关目录排除。

测试覆盖保留损坏文件、耗尽未知重试、下一候选序号不重置、恢复前存活进程阻止、缺payload不激活、无关SQLite拒绝、首条export前的保守恢复。源码变化后的空数据和原有物理标准均未放宽。

实现范围是启动/resume自动重建。运行中SQLite异常会结束会话；本次改为按完成顺序收集worker future，并在任一异常时停止其他worker，避免等待顺序掩盖另一个线程的失败。尚未实现跨会话无人监管自动重启；小时耐久、WSL恢复和最终交付仍未完成。未启动正式生产、未commit/push。
