# P50：交付候选包

本轮生成用户可检查的完整开发快照，不将其标为最终开发验收通过。

归档：`outputs/five_task_p50_delivery_candidate_2026-11-05/five_task_production.zip`。

| 项目 | 实测 |
|---|---:|
| ZIP字节数 | 742,240,124 |
| 文件数，不含manifest自身 | 2,712 |
| 原始输入字节数 | 1,119,914,486 |
| 历史候选模板 | 443 |
| 独立候选资产hash | 101 |

SHA-256：`f4ea737d26bd9f2258cee9236b2f58cb3284eb42238a9f33170a89e8808d922f`。

## 内容与校验

新增 `production_delivery.py` 和 `apps/build_production_delivery.py`。构建有2GiB未压缩上限及20%磁盘余量检查，输出必须为新的项目outputs目录，逐文件计算hash后归档并从ZIP重新读取校验。拒绝重复/未列出文件、路径穿越、Windows盘符路径和symlink条目。没有启动任何仿真或写入正式数据根。

包内包括执行代码及管理入口、生产测试、五任务配置、原始冻结模板和registry、所选101候选资产的实际网格/资源、模板依赖manifest/数组、用户手册与schema说明。历史轨迹仅作为生产输入，不能计作新生产时长。没有复制全部1160对象或历史开发视频。

新增 `production`依赖extra，包含现有代码必需的imageio-ffmpeg和psutil；实际测试Python及核心依赖版本保存为 `RUNTIME_ENVIRONMENT.json`。这里记录版本，不声称已在全新操作系统重建环境。

## 冻结与路径修复

执行合同的传递导入扫描扩展到实际使用的tools辅助脚本，并包含包初始化文件。新增回归证明修改这些代码改变指纹。旧合同不能以新代码直接续跑。

发现历史源manifest可包含旧绝对路径。迁移时若旧工程仍存在，原加载器可能优先读取旧文件。本次优先选择当前工程中同相对outputs路径的已打包副本，缺失时保留原兼容回退。模板声明的依赖仍在输入校验中核对hash；没有修改旧manifest或物理配置。

## 隔离目录实际检查

将归档解压到本次全新的 `unpacked/`，从该目录运行，PYTHONPATH明确指向新目录：

- source/apps/tools模块实际文件均来自新目录。
- 冻结库443条/101候选资产全部通过输入加载/hash检查。
- 306个不同Lift/Handle源输入实际加载，检查的306次Episode读取全部位于新目录，不借用原项目的旧绝对文件。
- 包内实际CLI `plan`退出0，返回443模板和101候选资产。
- 包内CLI `preflight`退出0并正确报告infrastructure_ready=false：实际F卷未挂载，路径回落WSL根分区；没有进入生产。

对应证据为 `verification.json`、`manifest.json`、`isolated_read.json`、`isolated_cli.json`及完整stdout/stderr。构建命令为：

```sh
PYTHONPATH=. timeout --signal=TERM --kill-after=15s 180s /home/zmy/miniconda3/envs/mujoco/bin/python apps/build_production_delivery.py --output outputs/five_task_p50_delivery_candidate_2026-11-05
```

相关交付、路径与源码冻结测试9 passed；Ruff通过。没有物理episode，不增加有效数据小时。程序候选校验不替代百物体实际覆盖、长时稳定、环境复用、可信整机工期和最终逐项软件验收；长期目标仍未完成。未commit/push。
