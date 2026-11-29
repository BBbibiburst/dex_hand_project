# 证据与版本对应

|补充内容|直接来源|核对范围|
|---|---|---|
|100物体来源与指标|configs/underactuated_top100_v2.json；source/grasping/affordance.py；tools/rank_underactuated_candidates.py|100条实际记录、几何字段、类别、替换字典；未重新选物体或验证抓取|
|旧评分公式|Git f54aea6:source/grasping/affordance.py（副本sources/affordance_f54aea6.py）|旧权重0.25/0.25/0.30/0.20，与92条登记数值一致|
|8项替换评分|当前affordance.py及配置replacements|新权重0.26/0.26/0.30/0.18，与8条登记一致；非统一重排；1项低于配置门槛|
|合作采集目标|用户本轮确认1000小时是目标未完成；生产配置的五任务配额；storage_recheck历史合同|项目名称未提供，不添加合作方名称或合同验收声明|
|实际规模|outputs/storage_recheck_2026-11-24/inventory.json及REPORT.md；collection_quality_audit_20261125/task_distribution.csv|summary时间2026-11-18；107773条、745.138569可计入小时，非实时数据库或全量数据认证|
|GMM与字典图|ch05_figures_sources.json列示的GMM参数、Paired Train及dictionary_responses|仅现有Train与字典；直接核对sensor_metadata的Patch切片，不从名字猜维度|
|候选图|inverse_gmm_train_000.json与inverse_attempts.csv|47个分量展示前12项与Top-5；实际三个候选均失败，保留拒收|
|双域VAE与Translator结构|C3/code/models.py及第五章已核验公式|独立参数、BOS/Mask条件、Gamma均值尺度恢复、冻结Decoder输入梯度；未运行模型|
|C0结果图|C11 probe_metrics.csv role=validation group=F；C13 frozen validation metrics.csv；C27 route improvement metrics.csv|11实例同角色；联合1/11、1/11、2/11；没有使用C27重现基线CSV替代原C3|

所有属于L2静态读取核对；没有本轮训练、神经推理、物理推进或C0复验。几何评分的字段算术复核不升级为新抓取实验。分数差异按版本解释，不重写历史值。
