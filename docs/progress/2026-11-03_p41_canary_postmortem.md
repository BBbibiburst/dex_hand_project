# P41：提前停止与诊断修复

日期：2026-11-03

## 实际结果

计划最长3600秒、80 attempts、2 workers，约150秒一次SIGTERM。实际619.58秒提前结束，没有达到一小时；小时耐久验收未通过，没有重启凑时长。

首次session在150.05秒收到计划SIGTERM，170.36秒返回0；确认旧worker没有存活后，第二个session恢复原合同并继续。第二个session在约619.58秒总时点结束，返回0，但summary为`STOP_OR_WALL_BUDGET`、stopped=true，并非小时预算完成。

最终八条登记数据通过重新解码、模型、因果/连续性、hash及不可变队列payload审计，合计207.60秒、四资产，五任务均有登记样本。它们仍为开发准入，正式数据验收false。最后两个未完成job保留PENDING及工作日志，没有进入有效时长。

证据：`outputs/five_task_p41_hour_canary_2026-11-03/driver_result.json`、`sessions.json`、各session日志，以及`outputs/five_task_p41_terminal_file_report_2026-11-03/report.json`。

## 能确定与不能确定的原因

停止后、修改代码前，实际重新比对执行指纹，仍与run contract一致；保留根约362.92MB，远未到4GB停止水位。因此没有发现源码/共享资源改动，未达到保留文件水位。

旧日志仅保存通用“停止或worker超时”；结束快照又覆盖了最后资源读数。无法从现有证据区分瞬时内存、租约错误、外来信号或其他停止原因。当前系统内存读数不能倒推当时情况，不将原因写成内存不足。停止根因记为`UNKNOWN_DIAGNOSTIC_GAP`。

## 有依据的修复

- LeaseKeeper首次错误调用持久化失败回调，保存完整错误、job、阶段与时间，不再只设置stop事件。
- 内存与卷保护异常包含实际读数；错误事件单独保留在`runtime/failures/`，不被最终worker快照覆盖。
- 主worker等待循环先检查本keeper错误；summary分别记录收到的信号与runtime guard事件，区分会话预算和真正的保护失败。
- 写失败日志本身出错时仍保留原始异常，并明确报告第二个日志错误，不用后者掩盖根因。

修复后的定向pytest实际90 passed，相关Ruff通过。新增测试模拟首次/后台保护错误与日志写失败，不为测试填满磁盘或耗尽真实内存。本轮没有盲目重跑完整小时测试；尚需针对性验证新诊断，再决定下一次耐久预算。

## 存储及交付

该五任务样本的分任务目标加权登记数据外推约3.153TB，按当前保留副本倍率约6.291TB。这是小样本保留成本，仍非实测峰值或百物体容量批准；模型文件已占主要成本，不能沿用旧0.247TB预算。

当前测试进程已确认结束、没有遗留worker，解除源码冻结；旧测试代码保存在`outputs/five_task_p41_code_snapshot_2026-11-03/`。`docs/progress/active_canary.json`标记为STOPPED_EARLY_NOT_ACCEPTED。

等待期间已在隔离副本开发索引重建原型，三个格式测试通过；尚未整合和自动采用，不能声称SQLite自动修复已交付。完整需求核对见`2026-11-03_delivery_requirements_audit.md`。

未启动正式生产、未删除/覆盖历史数据、未改物理/成功/Strict标准，未commit/push。
