# P44：五任务短程集成验证

本轮先运行全部 `tests/test_production_*.py`，实测135 passed（10.61秒）。随后启动五任务新执行，检查近期新增的失败策略、定期审计、不可变attempt计时、范围配置及活动索引解析能否共同工作。

控制目录：`outputs/five_task_p44_integration_2026-11-05/`。

预算为单worker、最多5次attempt、600秒会话墙钟、630秒外层超时（再给15秒退出清理），本地数据保留停止水位4GB。启动时可用内存3.72GB，使用1GiB内存保留。每次attempt后审计一条已登记episode；范围合同显式采用原默认范围。仍使用原物理、任务判据及Lift FINAL Strict。

实际命令：

```sh
PYTHONPATH=. timeout --signal=TERM --kill-after=15s 630s /home/zmy/miniconda3/envs/mujoco/bin/python apps/five_task_production.py canary --config outputs/five_task_p44_integration_2026-11-05/config.json --pilot-root outputs/five_task_p44_integration_2026-11-05/dataset --max-episodes 5 --wall-budget-seconds 600 --sampling-seed 44000
```

输出重定向到该控制目录的 `run.log`。源码与共享资源指纹保存在 `plan.json`；测试运行期间冻结源码。当前状态由 `docs/progress/active_canary.json`、真实进程及工具会话共同核对，不能仅凭状态文件认定仍运行。

启动记录：exec session 7586；coordinator PID32410，boot `f8be484e-ec7d-400c-9376-b2c296832ecf`，start_ticks `213103`。本次进程已以退出码0结束，独立文件审计也已完成。这是短程集成测试，不是一小时耐久通过或正式生产批准。

## 实际结果

5次attempt全部EXPORTED，均成功；5次运行中轮巡审计通过；实测575.247秒，在600秒预算内，停止原因为 `ATTEMPT_BUDGET_OR_EMPTY_QUEUE`。没有runtime guard失败和残留worker。attempt计时5条全部保存，没有缺失计时。执行期间的既有源码/资源指纹与启动计划一致。

| 任务 | 帧数 | 唯一物理秒 | 成功 | 独立回放 |
|---|---:|---:|---|---|
| Lift | 447 | 22.35 | 是 | 通过，另有FINAL Strict |
| PickPlace | 638 | 31.90 | 是 | 通过 |
| Stack | 381 | 19.05 | 是 | 通过 |
| Push | 613 | 30.65 | 是 | 通过 |
| NutAssembly | 648 | 32.40 | 是 | 通过 |

合计136.35秒、2727帧、4个独立资产。五任务各一条不等于五个独立物体。相对本会话有效吞吐0.23703倍实时，不能用这个小样本直接承诺百物体1000小时工期。

独立 `report` 再次读取全部文件，5/5完整视频解码、1080p/PTS/帧数、hash、命令因果、物理连续性、模型与回放证据均通过。直接读取数组另确认五任务state/action/tactile分别为float32 `[T,39]`、`[T,13]`、`[T,712]`；完整积分状态与实际ctrl为float64。Stack保存cubeA/cubeB；Nut保存Bolt和固定Nut；PickPlace保存物体和目标区域。触觉来自本次执行，五条均非全零。

文件证据：`execution_result.json`、`independent_verification.json`、`recorded_array_contracts.json`、`file_report/report.json`。原始worker日志、结果和SQLite均保留。

## 源码冻结补充

运行期间只读检查发现，原冻结函数仅显式列出5个apps入口，遗漏其导入的4个旧辅助脚本。P44运行过程中未修改这些文件。待进程结束并确认无残留进程后，增加静态传递导入扫描，当前冻结9个实际依赖的apps脚本，包括函数内部导入和多层回放/导出辅助脚本。新增回归证明修改传递依赖会改变执行指纹；相关10项测试及Ruff通过。

`plan.json`保存运行时指纹；`execution_fingerprint_after_dependency_fix.json`保存修复后的新指纹，二者不混称相同版本。没有重跑物理实验凑数量；这项修复只增强源码身份检查，不改变物理执行或数据合同。旧冻结合同不能直接以新源码续跑。

## 容量与正式启动限制

登记目录114,092,365字节，整个保留数据根226,494,010字节。本样本按五任务各200小时加权，登记文件约3.144TB，按当前保留副本倍数约6.240TB；包括压缩编译模型与回放辅助字段，不是实测瞬时峰值或百物体准确码率。

本轮正式preflight确认 `/mnt/f`仍落在 `/dev/sdd`、ext4的WSL根分区，总容量1.081TB，正式生产准入拒绝。未挂载实际F盘，未修改系统配置，未启动正式生产。详情见 `infrastructure_preflight.json`。

结论：近期模块通过五任务短程集成验证；小时级耐久、更多资产兼容、无人监管恢复和最终交付仍未完成。
