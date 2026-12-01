# P49：打包重复解码优化

P48实测打包与登记校验合计25.70秒。本轮核对发现同一次 `package_episode` 先完整解码取得内容hash，创建metadata后又对同一份stage视频完整解码一次。两次之间没有视频写入。

新增进程内 `_DecodedVideoProof`，在首次完整解码前后保存并核对视频SHA-256，绑定准确路径及帧数；同一次打包后续检查复用此结果前再次核对字节。保留全部数组、模型、时序、来源、回放和文件hash检查。proof不保存为可采信的JSON，不跨进程、目录rename或文件变化使用。登记、事务恢复、轮巡和最终验收仍默认执行独立完整解码。

## 对照执行

目录：`outputs/five_task_p49_packaging_2026-11-05/`。

使用P48已经执行的同一条Push case，只复制并验证，不推进仿真。baseline通过包装调用恢复原来的第二次完整解码，其余步骤与optimized相同。两组均在新诊断目录执行，所有副本未入SQLite。

```sh
PYTHONPATH=. timeout --signal=TERM --kill-after=10s 120s /home/zmy/miniconda3/envs/mujoco/bin/python outputs/five_task_p49_packaging_2026-11-05/benchmark.py
```

| 项目 | Baseline | Optimized |
|---|---:|---:|
| 视频帧数 | 610 | 610 |
| 打包墙钟秒 | 15.9926 | 8.1392 |
| 打包内完整解码次数 | 2 | 1 |
| 独立最终文件检查 | 原打包第二次全检查 | 另行全检查通过 |

本次打包减少约49.1%墙钟时间；这是单次顺序微基准，受缓存/CPU波动影响，不能外推成整个生产系统提速49%。视频没有重新编码，内容hash和lineage hash完全相同。原case全部文件hash和执行源码指纹均未变；新增仿真秒数0、新增登记秒数0。诊断副本保留，不计有效数据。

## 测试

最终相关23项测试通过，Ruff通过。真实人工格式视频测试确认：打包解码1次，登记后累计2次，最终审计后累计3次；没有省略独立阶段的完整解码。另覆盖变更帧数、路径、解码中修改字节、解码后修改字节和伪造JSON证明均被拒绝。

证据为 `benchmark.py`、`benchmark.log`、`result.json` 及两组诊断副本。脚本拒绝覆盖旧输出；重复测试需要新的测试目录。没有启动正式生产、没有新物理episode、没有删除历史文件，未commit/push。
