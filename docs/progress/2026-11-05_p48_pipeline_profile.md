# P48：生产链路分阶段计时

本轮新增墙钟计时和分层汇总，实际执行一条Push，检查计时加入后仍满足原数据合同。控制目录为 `outputs/five_task_p48_profile_2026-11-05/`。

## 实现

新增线程安全 `PhaseProfile`。只在原函数调用前后读取单调时钟，不增加env.step、传感器读取或观测帧。原有传感器缓存与命令因果测试继续通过。

- 协调器：恢复、worker完整进程、打包/验证、登记/验证；每attempt独立保存，不因长运行summary只保留最后100项而丢失早期计时。
- worker：输入、在线执行、独立回放、Lift FINAL Strict。
- 在线执行：环境创建/reset、执行前状态触觉采集、renderer创建、RGB渲染、控制/物理步、模型与源/规范数组写入。
- 视频：编码器启动、主线程提交、异步管道写入、收尾、完整解码。

计时仅为诊断元数据，没有改变v4学习数组或频率。不同层级包含关系及异步重叠显式标注，汇总不生成误导性的跨层总和。缺失和损坏的计时另行报告，不伪造旧数据计时。

## 执行记录与修复

首个CLI调用在仿真开始前拒绝pilot的墙钟参数，日志为 `run.log`，退出1且未创建数据目录。底层pilot原本支持该预算，CLI遗漏了允许列表与参数传递；修复后增加回归，保留第一次失败。

正式有界测试命令：

```sh
PYTHONPATH=. timeout --signal=TERM --kill-after=15s 260s /home/zmy/miniconda3/envs/mujoco/bin/python apps/five_task_production.py pilot --config outputs/five_task_p48_profile_2026-11-05/config.json --pilot-root outputs/five_task_p48_profile_2026-11-05/dataset --max-episodes 1 --wall-budget-seconds 240 --sampling-seed 48000
```

输出为 `run_02.log`。源码在实际运行中冻结，结束时指纹一致，没有残留worker。一次Push成功，610帧、30.50秒、39D/13D/712D、1080p20，独立回放和全部文件复核通过，触觉非零比例0.0050032。仍是开发数据，不是正式生产准入。

## 实测耗时

协调器总墙钟101.329秒：

| 层级 | 阶段 | 秒 |
|---|---|---:|
| 协调器 | worker进程，包含以下在线执行与回放 | 75.543 |
| 协调器 | 打包及验证 | 16.940 |
| 协调器 | 登记及验证 | 8.757 |
| worker | 在线执行，包含以下环境/采集/渲染 | 60.921 |
| worker | 独立物理回放 | 13.351 |
| 在线执行 | 环境创建 | 10.524 |
| 在线执行 | RGB渲染，610次 | 37.020 |
| 在线执行 | 控制/物理步，610次 | 2.568 |
| 在线执行 | 执行前状态触觉采集 | 0.089 |
| 在线执行 | 模型保存 | 1.427 |
| 视频 | 管道写入，与渲染重叠 | 3.751 |
| 视频 | 收尾等待 | 0.465 |
| 视频 | 在线编码后完整解码 | 7.690 |

不得把此表所有行相加。最上层worker/打包/登记组成主要总时间；其余是展开项。本例说明除了渲染，环境初始化和重复的完整验证也值得检查，但不能据此省略必要验证或改变物理结果。尚未实现环境复用。

## 测试与证据

分阶段采集/编码/回放/协调器/失败策略相关初轮33 passed，进一步计时和CLI回归13 passed，Ruff通过。新增汇总测试首次因测试代码放置错误产生KeyError，已修正并重跑；不是生产链路失败。

机器结果：`execution_result.json`、`independent_verification.json`、`file_report/report.json`、work内原始结果和 `runtime/profiles/`。计时汇总没有错误。未启动正式生产、未修改物理或成功/Strict标准、未commit/push。
