# P42：文件索引重建

本次新增 `source/data/production_rebuild.py` 和 CLI `rebuild-index`。原放在 `/tmp` 的隔离原型已经不存在，未把旧快照覆盖回当前代码。

重建读取 episode 的实际文件，完整解码视频，校验形状、时序、hash、模型及回放证据，从保存的 job payload 或 work 文件恢复不可变任务定义。内容或 lineage 重复、payload 无法恢复、文件被篡改时拒绝重建。输出必须为数据目录以外的新目录，原 SQLite 不参与重建，不被替换。

新索引使用 `INDEX_REBUILT` 记录。不会为了登记已有文件而伪造 RUNNING 事件或仿真尝试。历史尝试次数不能由文件确定，因此标记 UNKNOWN；数值 attempts=0 只表示本次重建没有执行尝试。未完成 work 目录逐项列出，不自动发放新的重试预算。当前仅交付候选索引，`automatic_resume_allowed=false`，自动采用和损坏后的无人工恢复仍未完成。

实际命令：

```sh
PYTHONPATH=. /home/zmy/miniconda3/envs/mujoco/bin/python apps/five_task_production.py rebuild-index --pilot-root outputs/five_task_p41_hour_canary_2026-11-03/dataset --output outputs/five_task_p42_index_rebuild_2026-11-05
```

执行结果：8条已有 episode 重建并通过第二轮独立文件审计，207.60000000006752秒、4个独立资产、全部为开发验证数据。两个未完成任务为 `nut_000_c8ce8a4cb2b18c2fc569` 和 `pick_tomato_caa05eafcb3896f0dc0b`。未生成新仿真数据，没有新增有效小时，也没有采用新索引替换旧索引。

测试命令：`pytest -q tests/test_production_rebuild.py tests/test_production_preview.py tests/test_production_queue.py`，13 passed。相关 Ruff 通过。首次 Ruff 检查报告导入 fixture 与参数重名，改为显式 fixture 包装后重跑通过；不影响实际数据。测试包含损坏原索引保留、未完成任务不自动领取、无伪造 RUNNING、被篡改文件拒绝及输出目录不覆盖。

结果见 `outputs/five_task_p42_index_rebuild_2026-11-05/rebuild_report.json`。小时级耐久验证仍未通过，正式生产未启动。
