# P33-Final：712D域混淆有限对照

日期：2026-11-14
结果：`outputs/tactile_p33_final_2026-11-14/`

## 结论

已完成数据配对审计、五组简单方法、一个无对抗对照及两轮轻量DANN。没有达到0.90；按照停止条件结束，不增加候选。本轮全部新运行约86.63秒（另有启动失败、定向测试和重载验证）。没有重训P24—P32历史模型，没有修改生产程序、原Real或冻结测试索引。

Real/Sim没有物理配对；Real内部同帧raw/processed和训练BASELINE可用。共同阶段名不代表共同物体、载荷或控制协议。数据可用性、条件覆盖及逐trial配对表均已保存。

## 结果摘要

| 方法 | 空间 | validation最低D |
|---|---|---:|
| 原始processed | 完整4×712 | 0.02083 |
| 训练背景扣除 | 两域均变换的4×712 | 0.02083 |
| 逐taxel稳健标准化 | 标准化特征空间 | 0 |
| 条件分位校准 | 生成4×712，对比未变Real | 0 |
| 四帧残差时序校准 | 生成4×712，对比未变Real | 0 |
| 同结构无对抗Encoder | 64维 | 0.04167 |
| DANN seed3314 | 64维 | 0 |
| DANN seed3315 | 64维 | 0.02083 |

DANN为755,268参数，共享Encoder+GRL域头+阶段/patch统计辅助头+Decoder，600步。无对抗对照patch统计RMSE为0.39645，两轮DANN为0.55659、0.56121，没有有效任务保持。阶段分类只是代理，不是五任务成功率。

所有物理候选的最坏BA/AUC偏离分数同为0.5，所以保留最简单原始输入作退路；不存在新最优合格转换器，不能把identity包装成Real-like模型。冻结test的最低D：原始空间0.03125、选定背景特征空间0.03125、无对抗Decoder诊断0。原始与特征空间均失败。

## 划分和评估

原22训练trial中固定划分16训练、6validation，原8测试trial不变。Sim为38/13/26个隔离root。每域窗口128/48/64。校准和训练仅用train，候选选择仅用validation，test不参与调参。测试历史上已暴露，只是校准session内的分组开发测试，不是新盲测。

最终probe为独立Logistic（三seed、float64凸LBFGS）、MLP（三seed、300步）及kNN5，报告BA/AUC/D、300次完整trial/root bootstrap区间及阶段结果。probe预算比历史短程probe更充分，数据训练数量也不同，不把两套数字直接排名。

首次启动因本地没有sklearn在import时失败，当时尚未拟合或评估；改用PyTorch凸LBFGS并在预注册中说明。没有更改生产依赖。定向测试3 passed；训练后checkpoint重载输出逐位一致。

## 交付与验收建议

- `metric_definition_proposal.md`：原始、条件、任务代理保持特征三种方案，均需负责人确认范围，不能相互冒充。
- `data_pairing_audit.md`、`pairing_relationship.csv`、`condition_coverage.csv`：配对、条件与数据资格。
- `code/core.py`、`code/run.py`、`code/infer.py`、冻结校准与checkpoint：可复现实现。默认物理推理是未改输入退路，不是已通过模型。
- `independent_acceptance_report.md`、`independent_evaluation.json`、`all_probe_results.csv`：真实失败结果和独立probe报告。
- `pre_registration.json`、`split.json`、`data_and_model_hashes.json`、`integrity.json`、日志：来源和复现。

本轮没有任何可申报通过的空间。11月23日前应先由负责人确认验收定义和合格最终组；不通过选容易trial、仅输出stage标签、常量、微小噪声或只选kNN制造0.90。不再训练大型GAN或继续DANN超参搜索。
