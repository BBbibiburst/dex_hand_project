# 历史测试证据清单

以下重数来自已有summary的results数组。成功标签属于历史文件声明，本轮未重放。缓存、模板复用和变体分别标注。

|来源|登记行数|重数状态|cached=True|无cached字段|
|---|---:|---|---:|---:|
|outputs/dex_hand_top100_v2/summary.json|100|{'LATTICE_SUCCESS': 98, 'RL_SUCCESS': 2}|0|100|
|outputs/pick_place_top100_final/summary.json|100|{'SUCCESS': 100}|100|0|
|outputs/stack_task_valid_v24/summary.json|48|{'SUCCESS': 43, 'FAILED': 5}|0|0|
|outputs/push_top100_final/summary.json|100|{'SUCCESS': 100}|98|0|
|outputs/nut_assembly_top100_final/summary.json|100|{'SUCCESS': 100}|0|100|

Lift的100行是98 LATTICE_SUCCESS和2 RL_SUCCESS路由结果；不等同于100次独立重跑。搬放旧100条有缓存，Stack为task-valid的48条而非全部对象。Push当前final为100/100；本轮检索outputs/push*/summary.json未定位71/76的原始同口径汇总，该参考数标“待人工确认”。Nut100行为程序化变体成功库存，不是100独立物体或Root。详见HISTORICAL_BATCH_RECOUNT.json。

## 五个单例

|任务|历史目录|success|contract|帧数|视频|
|---|---|---|---|---:|---|
|抓取抬升|outputs/five_task_p32_b_2026-11-03/lift_sugar_rgb_00|True|True|447|True|
|抓取搬放|outputs/five_task_p32_b_2026-11-03/pick_tomato_v3_rgb_00|True|True|638|True|
|堆叠|outputs/five_task_p32_b_2026-11-03/stack_ring_rgb_01|True|True|376|True|
|推动|outputs/five_task_p32_b_2026-11-03/push_tomato_rgb_00|True|True|605|True|
|插销装配|outputs/five_task_p32_b_2026-11-03/nut_retain_lower_rgb_00|True|True|599|True|

这些单例均有result、源manifest、NPZ，详细数组维度和依赖见SINGLE_CASE_INVENTORY.json。Nut还保存成功与失败的相邻开发尝试，不能仅按成功案例估计成功率。历史结果与当前代码逐文件版本一致性未全认证。视频存在已核对，本轮没有重新完整解码或把旧画面命名为本次执行。

## 现场需新增保存

当前HEAD和未提交源码摘要、实际命令、环境版本、输出目录、控制台退出状态、result/manifest、完整NPZ、模型与资产摘要、原视频及截图帧号。任务失败也保留完整文件。正式表格应报告测试次数和成功次数，不能用历史库缓存替代本次操作。
