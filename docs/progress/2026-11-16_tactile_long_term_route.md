# 触觉跨域重建技术路线（2026-11-16修订）

后续实验遵循用户2026-11-16的修订要求。每轮完成后停止，等待下一阶段指令。0.90尚未达到。

## 固定推理路径

MuJoCo Original Sim processed `[B,4,712]` → Real Train拟合的GMM → Sim Encoder → 共享潜变量 → Real Decoder → 完整Real-like `[B,4,712]`。

712D通道顺序、精确零Mask、正值幅值、四帧接触转移、阶段与输入响应性均需保留。GMM使用固定索引坐标及代理锚点；真实物理Taxel映射未经认证，不称接触力场。

## 当前证据和未完成项

- P42已定位逐帧逐Taxel独立Mask采样与过快翻转的关系。新阶段优先改Mask，幅值作为冻结控制项。
- 原联合Dual-VAE具备自重建、KL、条件MMD/CORAL、阶段和结构损失，但缺少显式跨域循环损失。P43冻结Encoder，不能声称已补齐跨域语义约束。
- 原幅值修正使用有界经验CDF插值，存在端点限制。P43不调端点、不加截断，也不把该限制描述为已解决。
- GMM训练缓存与冻结推理入口的阶段条件使用方式正在复核，结果记录到P43。

## P43范围

仅训练新增条件时序Mask Decoder；冻结GMM、ER/ES、旧DR骨干及Mask先验、幅值头、DS、阶段与结构头、预处理和划分。Mask条件包括潜变量、前帧生成Mask和当前帧先前生成Taxel；索引顺序仅是联合概率分解顺序。

Real训练5153窗口、32 Session、755 Trial；Sim训练1824窗口、36 Root、76源Episode。Validation为Real1408窗口、7 Session、210 Trial，Sim406窗口、8 Root、17源Episode。窗口不等于独立采集单位。

3个固定模型Seed；最少30、最多100 Epoch，patience15。每轮完整覆盖Real监督窗口；全部Sim经过冻结Encoder与跨域生成，不伪造配对Mask监督。报告实际Step、访问次数、参数、Loss、耗时、GPU及显存。所有最终Mask指标使用自由运行输出，Teacher Forcing只用于训练和检查点选择。

先比较Real自重建与Sim跨域Mask的激活率、空Patch、0→1/1→0、四帧内接触持续和空间联合结构，再评价完整712D与五种独立Probe。冻结原分类器结果仅为辅助，与重新训练Probe分开。

## 后续数据与训练

P42嵌套学习曲线仍未执行：Real8/16/24/32 Session、Sim9/18/27/36 Root，每规模3固定Seed。不得提前称数据充足或不足。若有证据支持扩充，分两批各新增18训练Root并配独立开发验证Root，优先保持Lift-derived及CLOSE/HOLD/LIFT协议；不同Seed但相同物理初态不算独立Root。采集前登记资源、空间、Worker和停止条件，仅MuJoCo，不操作实机。

## 评价与边界

重建质量、任务结构保持和域混淆分别报告。全部Logistic、kNN、MLP、GRU、Transformer及规定Seed须同时达到BA[0.45,0.55]、AUC[0.475,0.525]、D≥0.90；D=1−2|BA−0.5|。不得以潜空间成绩替代完整712D，不挑分类器或Seed。

不读取历史Holdout，不改Real、历史产物、物理或Strict，不影响服务器采集，不commit/push。不自动进入P44。

## P43附件执行补充与实际结果

附件指定分层Mask：Temporal GRU、Patch Transformer、共享/局部随机潜变量、真实Δt及Scheduled Sampling；Batch64。实际Seed4301完成45轮、3645 Step，best30；其余两个Seed不再启动。此前未核验子进程而报出的“零训练”状态已更正。

完整独立Probe最差D约0.02051，未通过0.90。冻结分类器与重训Probe单列；Real自身自由生成的时序也未通过，优先检查新Mask后验与自由运行先验的一致性，ES→DR潜变量完全可分另列为风险。本轮停止，不自动进入P44。权威报告：outputs/tactile_p43_autoregressive_mask_2026-11-16/hierarchical_v2/p43_report.md。
