# 实验事实保护与核验

## 版本与执行范围
基准为outputs/thesis_advisor_revision_20261202的111页PDF及同目录source。按既有integrity.json核对PDF及27份实际接入TeX文件Hash一致，再复制为独立副本。未替换当前thesis/工作区、基准PDF或源码；未训练、推理、仿真、运行实机或改变实验协议。

## 保持不变

REVISION_CHECKS.json中，前后实际接入正文的引用键、行内数学、显示数学及equation/align内容多重集均完全相同。图像资源、reference.bib逐文件Hash相同。表中原有模型指标、损失权重、训练规模及门槛未改。原工作区173个保护文件Hash变化0。

## 本轮有证据的内容补充与纠正

1. **原表3-12**：原有目标栏和空白栏按用户授权替换为真实采集统计，不以原目标200/1000充当成果。数据来自12月1日固定CSV，共142347行，经元信息错误、内容Hash及来源Hash重复检查后均纳入。逐任务数量、成功状态、资产并集及秒数重新计算；总时长1000.403833h，成功986.171500h，分别列示。
2. **时长**：既有verification.duration_seconds为直接字段，原审计代码还检查每条与frames×0.05s一致。本轮重新累加CSV的秒数与帧数，五任务差值均小于1e-6s。没有把本轮读元信息称作重新读取全部轨迹时间戳或全盘数组认证。
3. **历史五任务结果**：直接读取各summary.results，重计抬升100对象（98格点/2RL路径）、搬移放置100成功、有效对象堆叠48条/43成功、推动100成功及100装配变体。搬移放置100条和推动98条为缓存条目，论文在同一处说明历史口径。另一stack_top100_final批次41/47单独记录，不覆盖task-valid批次43/48。
4. **Sugar Box**：10份strict_replay_final.json的result.success均为true，verification_status均为FINAL_VERIFIED。没有只检查JSON顶层的不存在passed字段。
5. **90次抬升尝试**：generation_formal_summary.json直接记录accepted=46、STRICT_REPLAY_INSTABILITY=18、LIFT_FAILURE=26，三类互斥汇总为90。
6. **PRDC叙述纠正**：P48原始P47_reused_prdc_metrics.csv，full2848、k=5：Original的P/R/D/C为0.181615/0.195821/0.303236/0.016667，A_K1为0.108859/0.039936/0.092431/0.022769。原文“各项均低”与Coverage不符，本版改为三项低、Coverage略高，表格数值不变。
7. **D指标解释纠正**：保留原三个D数值，仅将D单项解释限定为BA等价门槛，排序判别仍由AUC评价。不再由最小D直接断定有多少域判别信息。

## 正反结果共同保留

指定SWD=0.411343→0.206609、相对下降49.77%及组区间[40.85%,56.67%]；原冻结联合1/11→2/11；多轮SWD/MMD退化及跨窗标准差收缩；多视角残差终点SWD/MMD退化；PRDC、输入依赖和D50跨Session结果全部保留。没有把不同版本结果拼成同一模型；D50判断不扩展到原第三轮判别器。

## 附件
DATA_COLLECTION_STATISTICS.json/CSV及HISTORICAL_RESULTS_RECHECK.json记录来源路径、原始文件Hash和本轮重计结果。TEXT_EDITS.json保存每处文字原文、修改及理由。所有核对均为现有材料只读分析。
