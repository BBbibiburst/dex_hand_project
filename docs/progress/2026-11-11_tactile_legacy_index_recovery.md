# 旧版sample_idx触觉记录恢复

日期：2026-11-11

## 发现与证据

检查现有真实数据能否保留最终独立组时发现，P24/P26实际11110个Real窗口仅来自68个session；77是有完整资产并进入注册split的session数量。过去报告将资产有效session与实际窗口来源混淆。这里新增更正，不覆盖P24—P28历史报告。

8个2026-06-10 session的samples.jsonl没有sync_id，使用sample_idx；同一整数与processed NPZ的proc_索引对应。历史_real_stage_frames只接受sync_id，因此在打开这些NPZ前就返回无窗口。P19、P23、P24、P26保存数组的real_group均不含这8个session，具体集合交叉结果保存在integrity.json。该检查尚不等于所有历史临时探索完全无暴露，不能直接宣称全新盲测。

## 恢复规则

独立脚本要求sample_idx等于原记录行序号、16个proc patch键完整；使用tactile_ts，重复时间戳不重复选取，逆序时重新起段。只构造同一连续stage内的非重叠4帧窗口，约20Hz采样，窗口内相邻间隔50—100ms，不插值、不跨阶段。保持原16patch顺序转换合同。恢复数组另存timestamps和frame_indices，保留source SHA。

恢复输出是712D processed原值，没有归一化、去零、阈值选择或分布修改。原始Real文件没有改动。

## 恢复数量

| Session | CLOSE | HOLD | LIFT |
|---|---:|---:|---:|
| 20260610_153845_hardness_slip_session | 0 | 4 | 0 |
| 20260610_154002_hardness_slip_session | 0 | 4 | 0 |
| 20260610_160012_hardness_slip_session | 24 | 4 | 0 |
| 20260610_161558_hardness_slip_session | 23 | 4 | 3 |
| 20260610_161731_hardness_slip_session | 17 | 4 | 3 |
| 20260610_161841_hardness_slip_session | 18 | 4 | 4 |
| 20260610_161941_hardness_slip_session | 18 | 3 | 1 |
| 20260610_163506_hardness_slip_session | 18 | 4 | 2 |

共8个session、162窗口，CLOSE/HOLD/LIFT为118/31/13。全部finite、非负、162个唯一窗口，通过时间与shape检查。原注册split保留：106个训练窗口、56个validation窗口，没有擅自将validation改称test。首次恢复文件缺少逐窗口时间数组，已保留在legacy_index_recovery_initial；补存timestamps与frame_indices后以独立输出重跑，数值和窗口数量一致。

## 适用范围

这为不追加采集的后续工作提供了新的原始记录来源，但这些是旧配置和不同协议的数据，不能直接混入当前ShuiRongC校准session或宣称增加了同条件独立session。部分trial没有CLOSE/LIFT采样行，即使stage_events写了进入阶段，也没有补造帧。

下一步先核对这8个session的物体/控制协议和训练支持，按既有训练/validation角色做条件化可达性检查；仅有可达性证据才考虑训练。没有根据指标重分组或筛选窗口。最终跨session全局0.90依然未达到，已有转换器不能用于正式批量对齐。
