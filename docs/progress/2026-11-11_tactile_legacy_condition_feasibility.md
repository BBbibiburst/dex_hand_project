# 恢复记录的条件支持与供样检查

日期：2026-11-11

## 数据资格与条件

8个恢复session使用旧processed配置，物体标签为test或haimian，不能与当前ShuiRongC条件直接混合。按物体、任务及完整hand/arm/tactile配置内容固定hash分组，未根据分类分数修改条件。保留历史train/validation角色。

全部session配置均为dry_run=true，但tactile/hand/arm的fake=false，samples中arm_status.fake=false，commands含hand.close返回轴状态和arm.lift返回值。因此不能简单将其判为伪造传感器数据，也不能据此证明完整物理执行；dry_run的实际语义缺少当时采集代码验证。本轮仅作有标注的暂定数据诊断，不认证为最终Real验收集。

## 支持情况

5个精确条件中，4个缺少匹配train或held角色，不运行指标、不将不同速度/物体混合凑数。唯一有支持的海绵条件有3个训练session与1个validation session。按固定hash选1个session供样，其余2个session训练独立probe，在原validation的26个窗口上评估。供样与probe训练session互斥，donor不来自held。

## 实际结果

| Probe | seed | BA | AUC | D |
|---|---:|---:|---:|---:|
| logistic | 11 | 0.6538 | 0.7515 | 0.6923 |
| logistic | 12 | 0.7115 | 0.7944 | 0.5769 |
| logistic | 13 | 0.6731 | 0.7633 | 0.6538 |
| mlp | 11 | 0.7308 | 0.8402 | 0.5385 |
| mlp | 12 | 0.7308 | 0.8047 | 0.5385 |
| mlp | 13 | 0.7308 | 0.8151 | 0.5385 |
| knn | None | 0.7500 | 0.8047 | 0.5000 |

最低D=0.538462，必需AUC=0.751479—0.840237，未通过0.90可达性门槛。只有1个held session及1个donor session，session级bootstrap不能估计可靠总体不确定性；即使工具输出数值区间，也不得将其当作稳定跨session置信区间。完整seed、kNN、阶段结果及原始预测均保存。

## 停止与剩余要求

恢复了原先漏读的数组，不等于找到了可达的目标条件。此组供样也失败，因此不以此训练新Transformer或GAN；其他4组不放松物理条件，不改变原split制造高分。

现有已检查数据中仍没有满足全部必需probe阈值的条件子域；正式目标没有完成，现有0.28125仅是已暴露校准集内的数值观察。后续推进必须有新的可检验信息，例如旧采集程序对dry_run的执行语义、可复现的真实processed处理/校准合同，或稳定条件数据覆盖，而不是继续加候选和训练步数。用户未提供额外真实数据，本轮没有将补采作为已授权动作。

尚缺的最小数据证据应针对同一物体、相同控制及背景校准状态，在独立重复session中确认供样可复现性；具体数量必须由session方差与目标置信精度估算，不能无依据承诺补几条就能达到0.90。原始数据、P23—P28、生产代码未改动，未commit/push。
