# P36：新资产零扰动兼容验证

日期：2026-11-03

## 固定范围

从冻结443条历史候选中明确选择两个此前基础协调器未覆盖的资产：PickPlace使用EGAD C1，Push使用GSO Android Figure Chrome。先检查零扰动兼容，不将扰动造成的失败与版本漂移混在一起。

本轮预先限制两次attempt、单worker、每worker180秒、会话450秒，外层`timeout`上限600秒。每条只执行一次，不失败后继续换参数。所有新数据保存在独立目录，未覆盖原模板或历史输出。

## 执行结果

| 任务 | 资产 | 结果 | 当前物理秒 | Worker墙钟 |
|---|---|---|---:|---:|
| PickPlace | EGAD C1 | 成功，独立回放通过 | 30.9 | 81.13秒 |
| Push | Android Figure Chrome | 成功，独立回放通过 | 28.8 | 69.36秒 |

协调器完整调用199.49秒，两个Episode均登记为开发验证数据。总计59.7秒是本轮真实新执行数据，不是历史帧复制；没有新增正式生产计时。当前结果只能证明各一个零扰动条件，不能证明扰动成功率或整个百物体候选池兼容。

## 工具

新增`apps/probe_production_compatibility.py`，要求显式提供`TASK=OBJECT_ID`，最多五个case，零扰动执行，禁止覆盖输出。保留原依赖哈希，独立生成子库，不改原模板。新增兼容性汇总模块按任务/独立资产统计；只有登记成功且最终文件审计通过的条目才标记当前单条件成功。仅数据库成功、重复轨迹或更多窗口不能增加已验证物体数。

本轮命令：

```bash
PYTHONPATH=. MUJOCO_GL=egl timeout --signal=TERM --kill-after=10s 600s /home/zmy/miniconda3/envs/mujoco/bin/python apps/probe_production_compatibility.py --output outputs/five_task_new_asset_probe_2026-11-03 --case pick_place=egad:C1 --case push=gso:Android_Figure_Chrome --wall-budget-seconds 450
```

原进程启动后补充了自动文件审计与兼容矩阵输出功能，本次则在进程结束后独立执行审计生成相同口径文件；没有重跑物理执行。

结果目录：`outputs/five_task_new_asset_probe_2026-11-03/`，包括选择合同、子库、逐条日志、数据、`probe_results.json`。最终文件审计及跨目录覆盖结果以该目录的`file_audit.json`、`compatibility_matrix.json`和`combined_current_coverage.json`为准。

最终重新审计通过。两条新数据均为`CURRENT_SINGLE_CONDITION_SUCCESS`；与此前五任务协调器的数据按content/lineage跨根去重后，共7条、195.90秒、6个独立成功资产，没有跨根重复。恢复夹具与导入复制件未纳入。该总量仍为开发数据，正式生产计时为0。

工程检查：`tests/test_production_*.py`实际65 passed，相关Ruff通过。

仍需继续验证其余资产、非零扰动和长期调度，不能将本轮两条成功外推为百物体已完成。未修改物理/成功/Strict标准，未运行正式生产，未commit/push。
