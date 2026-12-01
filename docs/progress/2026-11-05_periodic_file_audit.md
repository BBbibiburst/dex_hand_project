# 运行期间文件轮巡审计

本次从完整文件验收中提取 `verify_inventory_row`，定期审计与最终验收共用同一条记录的校验合同。新增 `production_periodic_audit.py`，接入正式运行及canary；普通短pilot保留原行为。

启动时检查一条已有记录，默认每10次完成的attempt再检查一条。游标、每轮上界、尝试计数和未解决失败保存在 `queue_meta`。每轮开始固定当时的最大rowid，新登记记录进入下一轮，因此不会为了追赶不断新增的数据而无限延长旧轮次。各轮从旧记录重新开始，允许再次发现登记后发生的损坏。coordinator使用独立锁串行执行审计，解码期间不持有SQLite写事务。

只审计已登记episode，不因另一个worker正在写事务目录而误报孤立文件。每条检查完整解码视频，核对文件、模态、模型、来源、payload、结果、时长与数据库。失败不推进游标，状态持久保存；再次检查不会被通常间隔跳过。新会话启动强制检查，未解决的错误仍停止。日志fsync保存到 `runtime/integrity/`。

审计失败设置停止事件，其他运行中的worker按既有停止逻辑退出，不继续领取新任务。summary停止状态为 `INTEGRITY_AUDIT_FAILED`，CLI退出码2。它不会替代目标完成后的全文件报告，也不声称全库即时无损。

实际测试：

- 首轮相关回归：`tests/test_production_periodic_audit.py tests/test_production_artifacts.py tests/test_production_coordinator.py tests/test_production_config.py`，26 passed。
- 补充启动阻止worker与无效配置测试后，审计及配置测试12 passed；相关Ruff通过。
- 实际人工格式fixture编码视频后登记，再篡改数组文件或SQL时长，审计均拒绝；没有物理仿真数据被修改。
- 在重新打开队列后验证计数与失败保留；在新记录持续加入时验证轮次上界及旧记录再次检查。
- coordinator集成测试注入明确的启动审计失败，验证零worker启动、零attempt，停止状态正确。

配置新增 `integrity_audit_interval_attempts=10`，必须为正整数。旧冻结运行合同仍不得更改后冒充同一运行恢复。

未启动正式生产或新增物理episode。长时性能和小时级耐久仍需后续有界验证。
