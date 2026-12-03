# 最终多候选生成器替换实验报告

固定15物体、4生成器，独立新结果60组。原候选池→共同IK预检/排序→最多12种子实测→DexEvolve（24/12/16）→按失败触发默认格点/恢复/PPO→统一FINAL严格回放。阶段任务成功与最终严格通过分列，输入不按抓取成功筛选。完整配置见`EXECUTION_CONTRACT.json`。

## 候选与种子

| 方法 | 原生候选 | 合法候选 | IK可达候选 | 进化种子 | 种子执行成功次数 |
|---|---:|---:|---:|---:|---:|
| GraspQP | 960 | 960 | 162 | 157 | 29 |
| Ultra适配 | 833 | 833 | 130 | 130 | 12 |
| DexGraspNet能量适配 | 240 | 240 | 42 | 42 | 8 |
| GenDexGrasp接触图适配 | 240 | 240 | 38 | 38 | 1 |

## 分级处理与最终严格结果

| 方法 | DexEvolve成功对象 | 默认搜索新增 | Recovery新增 | PPO新增 | FINAL执行 | FINAL通过/15 | 成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GraspQP | 10 | 3 | 2 | 0 | 15 | 0/15 | 0.00% |
| Ultra适配 | 8 | 4 | 1 | 0 | 13 | 2/15 | 13.33% |
| DexGraspNet能量适配 | 5 | 4 | 0 | 1 | 10 | 4/15 | 26.67% |
| GenDexGrasp接触图适配 | 5 | 4 | 1 | 0 | 10 | 1/15 | 6.67% |

以上阶段指标按对象统计，候选与种子表按候选/执行次数统计。未得到最终轨迹的对象仍保留在15对象分母中，其严格回放字段为未执行。历史71→81→98→100不参与以上任何计算。

## 逐对象结果

| 对象 | 生成器 | 入选种子 | 退出阶段 | 状态 | FINAL执行/通过 |
|---|---|---:|---|---|---|
| ycb:004_sugar_box | GraspQP | 12 | dexevolve | COMPLETED | True/False |
| ycb:004_sugar_box | Ultra适配 | 9 | dexevolve | COMPLETED | True/False |
| ycb:004_sugar_box | DexGraspNet能量适配 | 4 | dexevolve | COMPLETED | True/False |
| ycb:004_sugar_box | GenDexGrasp接触图适配 | 2 | dexevolve | COMPLETED | True/False |
| ycb:009_gelatin_box | GraspQP | 11 | recovery | COMPLETED | True/False |
| ycb:009_gelatin_box | Ultra适配 | 10 |  | NO_SUCCESSFUL_FINAL_TRAJECTORY | False/ |
| ycb:009_gelatin_box | DexGraspNet能量适配 | 5 |  | NO_SUCCESSFUL_FINAL_TRAJECTORY | False/ |
| ycb:009_gelatin_box | GenDexGrasp接触图适配 | 3 | default_lattice | COMPLETED | True/False |
| ycb:008_pudding_box | GraspQP | 12 | default_lattice | COMPLETED | True/False |
| ycb:008_pudding_box | Ultra适配 | 9 | default_lattice | COMPLETED | True/False |
| ycb:008_pudding_box | DexGraspNet能量适配 | 3 |  | NO_SUCCESSFUL_FINAL_TRAJECTORY | False/ |
| ycb:008_pudding_box | GenDexGrasp接触图适配 | 4 |  | NO_SUCCESSFUL_FINAL_TRAJECTORY | False/ |
| ycb:077_rubiks_cube | GraspQP | 12 | dexevolve | COMPLETED | True/False |
| ycb:077_rubiks_cube | Ultra适配 | 10 | dexevolve | COMPLETED | True/False |
| ycb:077_rubiks_cube | DexGraspNet能量适配 | 3 | default_lattice | COMPLETED | True/False |
| ycb:077_rubiks_cube | GenDexGrasp接触图适配 | 0 |  | NO_SUCCESSFUL_FINAL_TRAJECTORY | False/ |
| ycb:005_tomato_soup_can | GraspQP | 7 | dexevolve | COMPLETED | True/False |
| ycb:005_tomato_soup_can | Ultra适配 | 6 | dexevolve | COMPLETED | True/False |
| ycb:005_tomato_soup_can | DexGraspNet能量适配 | 3 | dexevolve | COMPLETED | True/True |
| ycb:005_tomato_soup_can | GenDexGrasp接触图适配 | 1 | dexevolve | COMPLETED | True/True |
| ycb:007_tuna_fish_can | GraspQP | 12 | default_lattice | COMPLETED | True/False |
| ycb:007_tuna_fish_can | Ultra适配 | 9 |  | NO_SUCCESSFUL_FINAL_TRAJECTORY | False/ |
| ycb:007_tuna_fish_can | DexGraspNet能量适配 | 2 | ppo | COMPLETED | True/False |
| ycb:007_tuna_fish_can | GenDexGrasp接触图适配 | 4 | recovery | COMPLETED | True/False |
| ycb:006_mustard_bottle | GraspQP | 9 | dexevolve | COMPLETED | True/False |
| ycb:006_mustard_bottle | Ultra适配 | 11 | default_lattice | COMPLETED | True/False |
| ycb:006_mustard_bottle | DexGraspNet能量适配 | 3 | dexevolve | COMPLETED | True/False |
| ycb:006_mustard_bottle | GenDexGrasp接触图适配 | 3 | default_lattice | COMPLETED | True/False |
| gso:STACKING_RING | GraspQP | 7 | dexevolve | COMPLETED | True/False |
| gso:STACKING_RING | Ultra适配 | 8 | dexevolve | COMPLETED | True/False |
| gso:STACKING_RING | DexGraspNet能量适配 | 3 | default_lattice | COMPLETED | True/True |
| gso:STACKING_RING | GenDexGrasp接触图适配 | 3 | default_lattice | COMPLETED | True/False |
| ycb:065-a_cups | GraspQP | 8 | dexevolve | COMPLETED | True/False |
| ycb:065-a_cups | Ultra适配 | 8 | dexevolve | COMPLETED | True/False |
| ycb:065-a_cups | DexGraspNet能量适配 | 1 | dexevolve | COMPLETED | True/False |
| ycb:065-a_cups | GenDexGrasp接触图适配 | 4 | dexevolve | COMPLETED | True/False |
| egad:F2 | GraspQP | 8 | dexevolve | COMPLETED | True/False |
| egad:F2 | Ultra适配 | 7 | dexevolve | COMPLETED | True/True |
| egad:F2 | DexGraspNet能量适配 | 3 | default_lattice | COMPLETED | True/True |
| egad:F2 | GenDexGrasp接触图适配 | 2 | dexevolve | COMPLETED | True/False |
| ycb:025_mug | GraspQP | 12 | dexevolve | COMPLETED | True/False |
| ycb:025_mug | Ultra适配 | 9 | dexevolve | COMPLETED | True/False |
| ycb:025_mug | DexGraspNet能量适配 | 3 | default_lattice | COMPLETED | True/True |
| ycb:025_mug | GenDexGrasp接触图适配 | 2 |  | NO_SUCCESSFUL_FINAL_TRAJECTORY | False/ |
| ycb:072-d_toy_airplane | GraspQP | 11 | recovery | COMPLETED | True/False |
| ycb:072-d_toy_airplane | Ultra适配 | 9 | dexevolve | COMPLETED | True/False |
| ycb:072-d_toy_airplane | DexGraspNet能量适配 | 2 |  | NO_SUCCESSFUL_FINAL_TRAJECTORY | False/ |
| ycb:072-d_toy_airplane | GenDexGrasp接触图适配 | 2 | default_lattice | COMPLETED | True/False |
| ycb:073-b_lego_duplo | GraspQP | 12 | dexevolve | COMPLETED | True/False |
| ycb:073-b_lego_duplo | Ultra适配 | 7 | default_lattice | COMPLETED | True/True |
| ycb:073-b_lego_duplo | DexGraspNet能量适配 | 1 | dexevolve | COMPLETED | True/False |
| ycb:073-b_lego_duplo | GenDexGrasp接触图适配 | 3 | dexevolve | COMPLETED | True/False |
| egad:E0 | GraspQP | 12 | dexevolve | COMPLETED | True/False |
| egad:E0 | Ultra适配 | 10 | recovery | COMPLETED | True/False |
| egad:E0 | DexGraspNet能量适配 | 2 |  | NO_SUCCESSFUL_FINAL_TRAJECTORY | False/ |
| egad:E0 | GenDexGrasp接触图适配 | 1 |  | NO_SUCCESSFUL_FINAL_TRAJECTORY | False/ |
| egad:G0 | GraspQP | 12 | default_lattice | COMPLETED | True/False |
| egad:G0 | Ultra适配 | 8 | default_lattice | COMPLETED | True/False |
| egad:G0 | DexGraspNet能量适配 | 4 |  | NO_SUCCESSFUL_FINAL_TRAJECTORY | False/ |
| egad:G0 | GenDexGrasp接触图适配 | 4 |  | NO_SUCCESSFUL_FINAL_TRAJECTORY | False/ |

## 耗时（各阶段实际墙钟总和，秒）

| 方法 | 候选恢复/生成准备 | 种子执行 | DexEvolve | 默认搜索 | Recovery | PPO | FINAL |
|---|---:|---:|---:|---:|---:|---:|---:|
| GraspQP | 44.792 | 387.467 | 6694.516 | 182.891 | 103.809 | 0.000 | 313.283 |
| Ultra适配 | 140.016 | 320.388 | 6063.883 | 232.678 | 91.179 | 691.480 | 270.792 |
| DexGraspNet能量适配 | 129.812 | 95.060 | 5944.896 | 265.526 | 166.928 | 1872.133 | 236.821 |
| GenDexGrasp接触图适配 | 46.271 | 84.486 | 5005.821 | 192.638 | 79.815 | 557.763 | 267.966 |

候选准备中GraspQP多数为历史读取，其余为本轮原配置生成；不同原生预算和缓存读取不用于直接速度排名。并发运行墙钟保留实际调度条件。PPO计时包含等待单PPO资源锁的时间。

## 失败及证据

逐对象`phase_errors`保留完整阶段原因，程序错误与物理失败分开。原生入口在无可达种子时停止进化，后续无完整轨迹或模板时不能执行恢复/PPO。各条件均使用现有实现，未放宽阈值。

- 输入池、顺序、来源Hash：`pools/<method>/<object>/pool.json`。
- 共同预检及入选顺序：`methods/<method>/grasp/<object>/input_selection.json`。
- 真实种子及进化轨迹：对应`graspqp_attempts/`、`seed_*/manifest.json`及NPZ。
- 最终严格结果：`methods/<method>/cases/<object>/final_strict.json`。
- 数据表：`per_object_results.csv`、`method_summary.csv`、`pool_inventory.csv`。
- 受保护文件检查：`protected_hash_check.json`。

本报告只归纳本轮记录，供人工审核；不自动写入正式论文。单候选调试与本轮输入池不同，分别保存。
