# P24：扩大现有712D触觉训练数据并重新训练GAN

日期：2026-10-26  
项目根目录：`/home/zmy/dex_hand_project`  
基线HEAD：`54e7eef37c06ecf3f6f12c604b58d170cd9ebd2d`  
输出目录：`outputs/tactile_p24_data_expansion_gan_2026-10-26/`  
执行边界：未修改真实原始数据、P18–P23产物、物理、Strict或生产策略；未运行实机，未commit/push

## 1. 结论摘要

P24实际扩大了Real和Sim两侧的完整712D数据并重新训练，但域混淆仍未改善。

- Real从P23的16个session、370个窗口扩大到77个有效session、1,645个完整trial、11,110个`4×712`窗口；
- Sim从24条轨迹、8个root、792个窗口扩大到271个既有episode、119个独立初态组、6,359个窗口；
- 第三个Real配置版本已纳入，共8个session；P23的主要遗漏原因是冻结24-session抽样、每session最多2个trial及阶段窗口筛选，而不是全库普遍损坏；
- 完成P23基线引用、只扩Real、Real+Sim同时扩容，以及按独立组25%/50%/75%/100%的训练量曲线；
- 所有扩容候选的验证Logistic仍为BA/AUC=1.000，`D_confusion=0`；学习曲线从25%到100%完全停滞；
- 锁定Real+Sim扩容候选后只做一次P24分组测试：Logistic、MLP、kNN及CLOSE/HOLD/LIFT分层全部BA/AUC=1.000，`D_confusion=0`；
- 输出finite、非负、5,518个不同窗口，未出现全零或常数坍塌。

结论：**现有数据量不足不是P23失败的主要解释。** 增加约30倍Real窗口、8倍Sim窗口，并显著增加独立组后仍没有任何域混淆收益。当前瓶颈更可能是两域不配对的采集条件、真实processed合同与仿真处理差异、逐taxel空间排列未验证，以及生成目标无法区分传感器域与任务/设备协议差异。

## 2. 数据扩容审计

### 2.1 Real数据漏斗

| 项目 | 数量 |
|---|---:|
| session目录 | 79 |
| 同时有samples、raw、processed的session | 77 |
| 完整trial | 1,645 / 1,649 |
| 最终712D窗口 | 11,110 |
| CLOSE/HOLD/LIFT窗口 | 4,881 / 2,990 / 3,239 |
| 配置版本session | 52 / 17 / 8 |

排除项为4个缺必要资产trial、2个无完整trial的session，以及阶段不足或同步失败：CLOSE 18、HOLD 599、LIFT 22。这里的阶段排除是按stage-trial计数，不是额外删除独立session。

P23仅使用16个session、31个实际贡献窗口的trial和370个窗口。P24取消每session最多2个trial的限制，并让每个有效trial每阶段最多均匀贡献3个窗口，避免少数长trial无限主导。由此新增61个有效session、1,614个完整trial来源和10,740个窗口。第三配置版本`a585fe7c2bd8`也成功进入P24，证明其原数据可读；此前缺席来自旧子集/窗口流程，而非格式合同不可用。

### 2.2 Sim数据

扫描`outputs/dp_*/**/episode.npz`得到271个同时具有`tactile/stage/qpos/object_position`的有效episode。按初始qpos与物体位置的量化hash归并为119个独立状态组，防止把同一初态的mode或重复回放计为独立root。

| 项目 | P23 | P24 |
|---|---:|---:|
| episode | 24 | 271 |
| 独立组 | 8 | 119 |
| `4×712`窗口 | 792 | 6,359 |

本轮无需重新运行物理仿真：仓库已有episode足以扩容。新增数据仍来自历史执行，因此P24 Sim测试组是新的分组切分，不是新采集的盲测root。

## 3. P24分组划分与合同

- Real按session隔离；注册划分为53/13/11 train/validation/test；实际有目标阶段窗口的训练组为47；
- Sim按初始状态组隔离；注册划分为83/18/18，实际有目标阶段窗口的训练组为77；
- 同一session/root的所有trial、mode和窗口只在一个split；
- 测试优先使用未进入历史冻结24-session清单的Real session；
- 主信号始终为processed，输入输出均为`[B,4,712]`；
- dataset SHA-256：`1f935fd750e7fe464cc9c05307cd60d063119c2d5c96b50c6067bcc761f039fe`；
- split SHA-256：`f53186e433dd03ce2633bcce9e9ed460520ae148145c7d72a7d02b90084edb19`。

所有归一化、分位数传输和checkpoint选择仅使用train/validation。测试只在锁定候选后执行一次。

## 4. 对照实验

### 4.1 实验A：P23基线

P23保存的原始结果可直接复核：16个Real sessions、8个Sim roots，验证Logistic BA/AUC=1.000。旧checkpoint和数据未覆盖。它作为扩容前对照，不重复利用旧holdout调参。

### 4.2 实验B：只扩大Real

使用P24 Real与P23 Sim，保持1,472,928参数Patch-aware GAN、4帧窗口及量化/对抗配置。

| 项目 | 结果 |
|---|---:|
| seed / epochs | 10 / 30 |
| 最佳epoch | 5 |
| validation BA / AUC / D | 1.000 / 1.000 / 0 |
| checkpoint | `79f602514b49347147ef268ad1e5809ad6ae524534e4026f04d67b0926c21050` |

只扩大Real没有带来可测改善。

### 4.3 实验C：同时扩大Real与Sim

| 项目 | 结果 |
|---|---:|
| seed / epochs | 11 / 30 |
| 最佳epoch | 5 |
| validation BA / AUC / D | 1.000 / 1.000 / 0 |
| checkpoint | `b1e664a1849d04d32950232589236554aab2ffe18cecc17cca50ff00a0380c19` |

相比实验B，生成输出平均taxel标准差由0.0231增加到0.0365，但域分类完全不变。Sim扩容改善了输出多样性，没有改善Real-like联合分布。

### 4.4 实验D：独立组训练量曲线

| 训练比例 | Real组/窗口 | Sim组/窗口 | Validation BA/AUC/D |
|---:|---:|---:|---:|
| 25% | 12 / 1,706 | 19 / 1,032 | 1.000 / 1.000 / 0 |
| 50% | 24 / 3,537 | 38 / 1,992 | 1.000 / 1.000 / 0 |
| 75% | 35 / 5,775 | 58 / 3,024 | 1.000 / 1.000 / 0 |
| 100% | 47 / 7,796 | 77 / 4,104 | 1.000 / 1.000 / 0 |

25%–75%使用15 epochs、24 steps/epoch；100%使用实验C的30 epochs、32 steps/epoch。尽管预算不完全等长，每个规模在最早评估点已完全可分且后续没有下降，因此不存在随独立组数量增加的改善趋势。

一次命令曾误写为`fraction_25`而非`fraction_025`，触发训练脚本默认重建P23小数据。该三次运行已完整移入`excluded_accidental_p23_rebuild/`并排除；训练入口现会对显式但不存在的数据路径立即报错。正式曲线全部使用manifest中带前导零且hash固定的数据。

## 5. 锁定候选的P24测试

验证候选全部未达标；为完成实际评估，按选择分数锁定实验C，只执行一次测试，之后未按测试结果调参。

| Probe | seeds | BA | AUC | D_confusion | grouped BA 95% CI |
|---|---|---:|---:|---:|---:|
| Logistic | 11/12/13 | 1.000 | 1.000 | 0 | [1.000,1.000] |
| MLP | 11/12/13 | 1.000 | 1.000 | 0 | [1.000,1.000] |
| kNN | — | 1.000 | 1.000 | 0 | [1.000,1.000] |

混淆矩阵均为generated `984/984`、Real `1578/1578`正确分类。CLOSE、HOLD、LIFT三阶段也全部BA/AUC=1.000。目标要求BA `[0.45,0.55]`、AUC `[0.475,0.525]`及`D_confusion>=0.90`，因此明确失败。

## 6. 输出合法性与坍塌检查

| 检查 | 结果 |
|---|---:|
| finite | 通过 |
| min / max | 0 / 28.4835 |
| zero fraction | 0.4255 |
| unique windows | 5,518 |
| mean taxel std | 0.04681 |
| constant taxel fraction | 0.06039 |

输出没有NaN/Inf、负值、全零或常数坍塌。失败来自仍可识别的完整712D空间—时间分布，而非用非法输出制造的伪混淆。

## 7. 工程验证与产物

新增：

- `apps/build_tactile_p24_dataset.py`；
- `apps/prepare_tactile_p24_experiments.py`；
- `apps/summarize_tactile_p24.py`；
- `tests/test_tactile_p24_data_expansion.py`；
- 对`apps/train_tactile_712d_gan.py`增加显式dataset与每epoch步数支持，并拒绝不存在的显式路径。

验证结果：定向pytest **5 passed**；相关Ruff **All checks passed**。旧P18–P23产物及`outputs/realdata/`未修改。

关键索引：

- `dataset_712d_expanded.npz`、`dataset_inventory.json`、`split_manifest.json`；
- `experiments/manifest.json`；
- `experiment_b_real_expanded/`、`experiment_c_both_expanded/`；
- `learning_curve/`；
- `final_evaluation/summary.json`；
- `summary.json`、`integrity.json`、`run_commands.json`；
- `p24_data_expansion_results.png`。

## 8. 最终回答

1. **P23遗漏多少可用真实数据？** 相对P24，少用了61个有效session、1,614个完整trial来源和10,740个`4×712`窗口；P23实际由31个trial贡献370个窗口。
2. **扩容后使用多少数据？** Real为77 sessions、1,645 trials、11,110窗口；Sim为271 episodes、119个独立初态组、6,359窗口。
3. **Real扩容是否改善域混淆？** 没有，验证BA/AUC仍为1.000。
4. **Sim扩容是否额外改善？** 没有域混淆改善；仅观察到生成输出多样性增加。
5. **测试是否达到0.90？** 没有。所有独立probe与阶段均`D_confusion=0`。
6. **是否收益递减，下一瓶颈是什么？** 是。25%到100%训练组的曲线完全平坦。下一瓶颈最可能是未配对任务/采集协议与真实processed合同差异，以及未验证的逐taxel空间映射；继续单纯增加同分布历史窗口缺少证据基础。

P24到此停止，未启动新一轮训练。
