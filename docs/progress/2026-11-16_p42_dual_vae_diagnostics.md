# P42：Dual-VAE数据规模与Mask时序诊断

日期：2026-11-16。第一阶段诊断与学习曲线设计已完成；未延长训练、未补采、未重训Probe、未读取Holdout或修改服务器采集。0.90目标未完成。

训练数据为Real5153窗口/32 Session/755 Trial，Sim1824窗口/36初态指纹组/76源Episode。当前数据不是服务器五任务大规模采集库。训练Sim只有1664种不同数值窗口；完整源触觉数组有73种，不能据此直接等同独立机器人轨迹数。

冻结D的同口径Real Train重建NLL从epoch19的1.239降至epoch34的0.846，Validation却从1.469升至2.379，不支持简单增加Epoch。最终Optimizer状态确认2754次Step；D幅值头执行40轮、选35，C幅值头实际31轮、选21。

独立Bernoulli采样公式预测Validation条件翻转率0.09628/0.53379，实际生成0.09684/0.53350，联合转移TV为0.000493；Real为0.01113/0.05121。当前时序损失只约束Patch平均概率变化，没有直接约束二值Taxel转移。

25/50/75/100%完整Session/Root嵌套学习曲线已经设计，尚未执行，新增数据收益仍为UNKNOWN，未触发补采。下一轮建议仅修改Real Decoder的Mask时序生成机制；本轮到此停止，不进入P43。

详细报告：[p42_report.md](../../outputs/tactile_p42_dual_vae_diagnostics_2026-11-16/p42_report.md)。全部CSV、实际冻结推理日志、训练曲线、配置Hash、五项测试和核验记录位于同一结果目录。
