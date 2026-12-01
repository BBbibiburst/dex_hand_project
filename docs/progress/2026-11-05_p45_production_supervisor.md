# P45：持续运行监督入口

新增 `source/data/production_supervisor.py`，CLI增加 `serve`。仅由用户显式调用该入口启动正式路径，未将其接入任何开发实验的自动启动。

监督器拥有独立控制锁、原配置hash和源码/资源合同、逐session日志。每次启动重新检查F盘/资源，选择run或resume；传递同一个sampling seed和剩余会话预算。默认最多重启3次，支持0–10次。

重启白名单是退出码75（SQLite明确损坏）及SIGKILL/SIGSEGV/SIGABRT/SIGBUS。普通结束、人工SIGTERM、验收拒绝和一般错误均不自动重启。重启前等待原数据目录worker/FFmpeg在有界时间内退出，残留进程仍在则停止，不并行叠加生产。配置或源码变化拒绝重启。

人工停止监督器会转发SIGTERM，给协调器清理时间；若无法正常退出则终止协调器并记录残留进程。监督结果写 `supervisor.json`，不把停止事件写成数据通过。没有新summary时也不沿用旧summary声称完成。

## 清理缺陷修复

检查发现Popen之后、进入finally之前的 `queue.attach_worker` 可能抛出数据库错误，导致已启动worker没有进入进程清理逻辑。本次将登记PID、deadline和等待全部放入同一个try/finally。SQLite异常独立留存并停止其他worker；CLI仅对明确物理损坏返回75，其他SQLite错误保持一般失败。

数据目录进程识别改为读取实际worker `--output` 和FFmpeg的mp4参数，结合进程cwd解析路径；不再只支持`outputs/`前缀，避免其他合法相对目录漏检。

## 验证

相关监督、coordinator、最终验收、索引恢复29项测试通过，Ruff通过。补充路径识别修改后监督及索引测试18项通过。

覆盖：

- 人工75退出后以resume重启；到达重启上限停止。
- 正常停止、退出1/2和SIGTERM不重启。
- 重启间配置改变时停止，preflight拒绝不创建控制目录。
- 独立启动无仿真的sleep子进程，向监督器发送真实SIGTERM，验证子进程结束且只有一次启动。
- 独立启动无仿真的sleep子进程，在attach_worker注入SQLite错误，验证finally确实清理该进程。
- CLI明确损坏映射为75，不依赖Python 3.10缺失的SQLite错误码属性。

这些测试使用明确的人工故障和占位进程，没有生产真实数据。没有在未挂载F卷上强行启动生产，也没有把模拟session当作五任务仿真证据。

当前仍缺首次初始化中断、监督器自身异常、WSL重启与小时级耐久的完整覆盖。P44短程五任务验证仍有效，但不能据此宣称P45监督器完成小时级验证。未启动1000小时生产、未commit/push。
