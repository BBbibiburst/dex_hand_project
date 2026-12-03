# 数据一致性审核

只读来源：outputs/innovation2_final_multicandidate_20261203/method_summary.csv、per_object_results.csv、60份cases下result.json、48份final_strict.json，以及28个进化成功对象的grasp下run.json。检查脚本check_data.py只读取这些原件，详细结果在DATA_CHECKS.json；补充比例保存在verified_rates.json，未覆盖任何原CSV。

## 两种分母

| 路线 | 固定对象数 | 实际回放 | 严格合格 | 主指标 | 补充指标 |
|---|---:|---:|---:|---:|---:|
| GraspQP | 15 | 15 | 0 | 0/15，0.00% | 0/15，0.00% |
| Ultra-style适配 | 15 | 13 | 2 | 2/15，13.33% | 2/13，15.38% |
| DexGraspNet能量适配 | 15 | 10 | 4 | 4/15，26.67% | 4/10，40.00% |
| GenDexGrasp接触图适配 | 15 | 10 | 1 | 1/15，6.67% | 1/10，10.00% |

总体补充指标为7/48＝14.58%。60个方法—物体组合完整，48份实际回放、7份通过；12份未执行保持原None状态，主指标仍纳入各路线固定15物体。没有新增“总体固定对象排名”，表中总体行仅汇总已执行轨迹指标。

## 阶段归属的直接证据

1. imported_evolve.py:194—215在进化后对档案调用disturbance_lifetime并重评分，记录mujoco_archive_revalidation；215—234按原执行容差筛选输出可达候选，记录strict_reachability。这些步骤均在进化入口内部。
2. imported_evolve.py:273—329调用execute_grasp形成最终实际执行，run.json.success来自final_episode.success，而非只用档案fitness或几何指标。
3. run_one.py:50及56附近从run.json.success取得dexevolve_success，再决定直接终验或进入默认格点；因此表3-11的10/8/5/5基于阶段实际输出。
4. 本次读取28个进化成功对象的run.json，均有success=True、strict_execution_attempts>0，以及内部扰动复验、输出可达性和实际执行的正耗时记录。逐对象证据路径及原数值保留在DATA_CHECKS.json/phase_evidence。

上述“输出可达性/执行”仍属进化阶段内部；最终统一Strict Replay另列，未将档案复验虚构成独立恢复阶段。

## 表格、判据和全文同步

直接解析V2交付TeX，四行阶段新增、覆盖与主指标同原CSV，新增子集比例按各自实际执行数计算。表3-9、3-10、3-12的tabular数值主体不变，表3-12增加的只是判据说明；引用表3-2得到完整条件，与原始验收实现保持一致。所有图标签、图题及像素文件保留。

中英文摘要均明确四种路线、15个固定物体、共享分级执行和严格回放；1.4与结论对应同一目标手适配与下游框架。结论逐项保留15、13、10、10与0、2、4、1，DexGraspNet最高合格比例由共同15物体分母直接支持。未来方向基于已完成四路线对照扩展。

608个保护文件Hash与修改前相同，包括正式论文及V1源文件、原始CSV、实验结果和执行入口。V1基线PDF也与本目录备份逐字节相同；正式PDF与当前LATEST.json登记Hash一致。没有改原始数据、阈值、配置、模型或权重，没有执行新实验。
