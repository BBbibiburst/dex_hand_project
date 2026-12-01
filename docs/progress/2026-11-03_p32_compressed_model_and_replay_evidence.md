# P32：模型压缩与回放证明

日期：2026-11-03

## 模型保存

新执行使用`compiled-model-provenance-v2`：模型直接保存到有界内存buffer，以gzip level 6、固定mtime无损写入`source_episode/model.mjb.gz`。记录原始模型与压缩文件各自的SHA-256和字节数。原v1的`model.mjb`仍可读取，旧Episode不转换、不覆盖。

校验压缩文件哈希后，最多解出256 MiB，通过MuJoCo虚拟文件系统加载，不产生第二份原始MJB临时文件。超限、大小不符、损坏和实体身份不符均拒绝。该上限也是新模型保存时的明确限制；遇到更大模型必须先重新评估内存预算，不能无限分配。

## 实测存储

使用已登记PickPlace模型，不推进仿真：原始52,283,598字节，压缩20,025,379字节，节省61.70%。压缩后加载与实体核验通过，原始MJB哈希仍为`08a00fa4dbce8bf3e0ef406ab15ea4fbf993b65b9b32de1812e7065bbaa1cc4a`。

以该31.9秒Episode为例，模型项单独外推1000小时为2.260 TB，原始格式为5.900 TB。该值不包含视频、数组、工作副本或任务构成差异；不能写成最终五任务容量预测。当前协调器仍保留工作副本，正式容量预算必须计算这部分或定义可验证的保留策略。

实测文件：`outputs/five_task_model_storage_2026-11-03/summary.json`。复现命令：

```bash
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/audit_production_model_storage.py --source outputs/five_task_p32_coordinator_2026-11-03/episodes/pick_tomato_dd47a104d051870c1494/source_episode --output outputs/<新的模型测量目录>
```

该程序拒绝覆盖已有输出，生成的是来源模型测量，不计新增Episode或有效时长。

## 回放证明

此前独立回放和Strict报告只保留在worker工作目录。新打包把`independent_replay.json`、存在时的`strict_final.json`及`worker_result.json`带入Episode校验清单。校验器核对独立回放对应的源manifest哈希、任务、帧数、原始成功标记与未修改成功判据说明。

若Episode自称`production_verified`，缺少模型证明、独立回放、v3因果校验或对象身份完成标记均拒绝；成功Lift还必须携带对应源manifest的FINAL Strict通过记录。此项只是补齐准入检查，不会自动升级现有开发数据。完整正式准入和持续run/resume仍待完成。

## 验证

实际执行`pytest tests/test_production_*.py -q`：53 passed；相关Ruff通过。测试覆盖无损字节一致性、压缩损坏、解压上限、伪写正式准入字段及回放报告错配。

## Stack实际执行

有界续跑`stack_ring_3508633bc10066bb65d1`完成并登记：381帧、19.05秒、调用墙钟73.54秒。新Episode带压缩模型与独立回放报告，重新从最终文件解码和验证通过。两个对象分别为body 26 `cubeA_body`、body 27 `cubeB_body`，均有动态自由度，逐帧位姿完整保存。

独立回放使用完整381步、未跳过初始动作，再次任务成功，最大qpos分量偏差约`1.43e-4`。视频381帧及PTS、分辨率均通过，触觉非零比例约0.2048。该结果是任务专用独立回放，不是Lift FINAL Strict。

独立文件复核保存在`outputs/five_task_p32_coordinator_2026-11-03/compressed_stack_file_audit.json`。协调器累计四条、105.70秒、四个独立资产；仍全部是开发验证记录，没有登记正式1000小时数据。

未启动正式生产，未改物理或成功判据，未commit/push。
