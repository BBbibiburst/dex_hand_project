# P51：去重前后时长统计

日期：2026-11-05

结果目录：`outputs/five_task_p51_duration_monitoring_2026-11-05/`

## 修改

生产队列新增可空的 `candidate_seconds`，逐次尝试记录去重前候选时长。只有本次执行输出通过在线合同检查、数组 SHA-256 相符、时间戳连续且控制间隔为 0.05 秒时才记录。时长由 `next_timestamp[-1] - timestamp[0]` 计算，不根据文件数或视频标称时长推断。

`status` 和已有报表的 runtime statistics 增加以下字段：

- `known_pre_dedup_candidate_seconds`：已有证据的候选时长之和；
- `unknown_candidate_attempts`：缺少时长记录的尝试次数，包括未留存完整计时的尝试；
- `pre_dedup_candidate_seconds`：记录完整时的总值，否则为 null；
- `post_dedup_registered_seconds`：登记的唯一成功、失败轨迹时长之和；
- 每资产另有 `known_duplicate_candidate_seconds`，用于观察重复候选浪费。

这些是监控数据，不替代独立文件验收。恢复时可能再次看到同一候选，因此去重前候选时长不能解释为新推进的物理仿真时间。成功/失败配额仍只由唯一登记 Episode 累计，未改变配额规则。

新建或明确 resume 的队列会在事务中补充监控列；只读查询兼容没有该列的旧数据库，不会迁移或补写历史记录。索引重建后未知的执行历史仍标为未知。尝试记录不可修改，重复写入必须数值一致。

## 验证

- 队列、恢复、统计与协调器定向检查：29 passed。
- `tests/test_production_*.py`：174 passed，19.96 秒。
- 修改文件 Ruff 检查通过。
- 对 P48 已有 Push 输出只读复核，实际时间戳给出 30.50 秒。旧索引只有登记时长，没有去重前记录，因此新统计正确返回 null，而不是猜测 30.50 秒。
- 该旧索引、result 和数组 SHA-256 均保持不变；没有新增仿真或登记小时。

首次单元检查发现全空 SQL SUM 返回 null，导致汇总 TypeError；已使用 COALESCE 处理已知部分，未知标记保留，相关测试重跑通过。首次历史样本检查误用了 pilot 配置中的正式队列默认路径，在读取前报 FileNotFoundError；改用实际 `dataset/inventory.sqlite` 后通过。记录在结果目录，未启动仿真。

## 环境复用检查

当前 `RobotGymEnv` 在任务 augment_spec 后编译模型。物体与任务条件参与模型构建，不能只按 task 或 object ID 缓存整个环境。触觉滤波器、MjData 和渲染器也不能跨 Episode 无条件继承。本轮没有启用未经等价性验证的环境缓存。

已有的完成输出恢复复用和 P49 打包解码复用继续保留。后续若实现模型资源缓存，必须按完整场景、传感器合同和依赖内容区分，并用独立状态验证；当前没有把这项标为完成。

## 尚未完成

整机墙钟 ETA、环境资源复用、实际 F 卷检查和最终交付验收仍需完成。P50 ZIP 是冻结的旧候选包，本轮没有覆盖它；最终交付必须重新打包。

未修改旧结果、真实数据、物理参数、成功标准或 Strict，未启动正式生产，未 commit/push。
