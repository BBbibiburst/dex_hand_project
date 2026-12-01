# P27：712D触觉显式零掩码与激活支持建模

日期：2026-10-27  
项目根目录：`/home/zmy/dex_hand_project`  
基线HEAD：`54e7eef37c06ecf3f6f12c604b58d170cd9ebd2d`  
结果目录：`outputs/tactile_p27_support_modeling_2026-10-27/`  
执行边界：未修改真实数据、P23–P26产物、物理、Strict或生产策略；未运行实机，未commit/push

## 1. 结论摘要

P27实际审计了精确零值合同，并训练了两个固定seed的显式二值支持＋条件幅值模型。结果明确为**失败，不进入完整训练**。

- P26 train中的精确零比例为：Real 0.8244、原Sim 0.8709、epoch-zero 0.9295；validation为0.8310、0.8743、0.9278；
- epoch-zero不是“仍然太密”，而是比Real明显更稀疏；
- P27使用straight-through硬二值mask，推理输出严格0/1；mask=0的位置输出精确0，mask=1的位置严格为正；
- 两个seed把总体zero fraction调整到0.8233和0.8222，已经接近Real validation的0.8310；
- 但两个seed的mask-only Logistic仍为BA/AUC=1.000，说明总体激活率接近并不代表patch内联合支持对齐；
- 完整`4×712`结果更差：seed 2701所有Logistic、MLP、kNN均BA/AUC=1.000；seed 2702的Logistic BA 0.997–0.998、MLP 0.999、kNN 1.000，AUC近乎或等于1；
- P26 epoch-zero最差必需`D_confusion=0.042`，P27最佳seed只有0.002，实际下降0.040；没有达到“至少提高0.05”的继续门槛；
- 输出合法且没有整窗全零或常数坍塌，但条件幅值仍高度可分，并产生了`1e-6`的最小正值原子和过大的尾部；
- 按预注册规则停止，没有完整训练、额外seed、超参数搜索或历史test复评。

核心结论是：**显式二值化解决了输出合同，也匹配了全局零比例，但没有匹配Real的联合空间—时间支持分布。** 当前非配对小样本目标仍可找到边际统计的捷径，不能生成可泛化的Real-like mask。

## 2. 零值与有效激活合同审计

本轮只审计train与开发validation，没有读取历史P24 test。精确零值定义固定为`x == 0`，敏感性阈值预先固定为`1e-6、1e-4、1e-3、1e-2`。

### 2.1 总体与阈值敏感性

| Split/Domain | `x==0` | `x<=1e-6` | `x<=1e-4` | `x<=1e-3` | `x<=1e-2` |
|---|---:|---:|---:|---:|---:|
| Train Real | 0.8244 | 0.8267 | 0.8303 | 0.8619 | 0.9277 |
| Train Sim | 0.8709 | 0.9303 | 0.9367 | 0.9403 | 0.9546 |
| Train epoch-zero | 0.9295 | 0.9464 | 0.9477 | 0.9537 | 0.9726 |
| Validation Real | 0.8310 | 0.8322 | 0.8374 | 0.8775 | 0.9407 |
| Validation Sim | 0.8743 | 0.9316 | 0.9376 | 0.9409 | 0.9541 |
| Validation epoch-zero | 0.9278 | 0.9444 | 0.9457 | 0.9518 | 0.9719 |

Real确实包含许多很小正值：validation从精确零0.831上升到`<=0.001`的0.878、`<=0.01`的0.941。但Sim的`0`到`1e-6`跳变更大，说明两域不仅精确零定义不同，近零数值的生成机制也不同。不能用单个阈值把问题简化成“接触/非接触”。

### 2.2 Stage与patch差异

Validation精确零比例：

| Domain | CLOSE | HOLD | LIFT |
|---|---:|---:|---:|
| Real | 0.8321 | 0.8158 | 0.8400 |
| Sim | 0.9186 | 0.8638 | 0.8410 |
| Epoch-zero | 0.9415 | 0.9229 | 0.9191 |

原Sim在LIFT总体零比例接近Real，但CLOSE差异很大；epoch-zero在三个阶段都过稀疏。因此分阶段边际quantile没有保持Real激活支持。

Real validation的16个patch零比例范围为0.638–0.964；Sim为0.716–1.000；epoch-zero为0.761–1.000。多个Sim patch在validation中完全不激活，而Real相应patch并非全零。各patch不能共享一个目标激活率。

### 2.3 时间转移

Validation逐taxel状态转移：

| Domain | 0→0 | 0→1 | 1→0 | 1→1 |
|---|---:|---:|---:|---:|
| Real | 0.8152 | 0.01605 | 0.01542 | 0.1533 |
| Sim | 0.8737 | 0.00098 | 0.00008 | 0.1252 |
| Epoch-zero | 0.9271 | 0.00082 | 0.00055 | 0.0715 |

Real的出现和消失频率比Sim/epoch-zero高一个数量级以上。4帧窗口中的mask动态本身就是强域标志。

## 3. 模型与训练目标

P27沿用Patch Encoder、16-patch拼接、双向GRU、4帧窗口和712D输出，不扩大容量。

| 项目 | P26 | P27 |
|---|---:|---:|
| 参数量 | 1,472,928 | 1,424,488 |
| 输入/输出 | `4×712` | `4×712` |
| 输出分支 | 连续残差 | 二值support logits＋条件幅值 |

每个patch共享48维decoder trunk，再分别产生mask logits和amplitude residual。mask采用straight-through hard threshold：训练前向和推理均为真正0/1，反向使用sigmoid梯度。最终物理输出为`hard_mask × positive_amplitude`。

训练目标只包含五项：

1. 分patch激活率；
2. 分patch激活taxel数量分布；
3. 二值patch模式的随机投影分布；
4. 相邻帧0→0、0→1、1→0、1→1转移；
5. 仅激活位置的log1p条件幅值分位数和均值。

各项先独立计算对Generator的梯度L2，再做`[0.1,10]`范围内的梯度平衡。两个seed的初始梯度和权重接近，说明结果不是单次尺度偶然。

训练合同与P26相同：8个Real train groups、12个Sim train groups、每域最多512个窗口、160步；stage按CLOSE/HOLD/LIFT轮换采样。Validation不参与参数更新。

## 4. 输出合法性

| 检查 | Seed 2701 | Seed 2702 |
|---|---:|---:|
| finite / nonnegative | 通过 | 通过 |
| mask严格0/1 | 通过 | 通过 |
| mask=0输出精确0 | 通过 | 通过 |
| mask=1输出严格正 | 通过 | 通过 |
| zero fraction | 0.8233 | 0.8222 |
| unique windows | 961/1000 | 961/1000 |
| mean taxel std | 0.0615 | 0.0578 |
| maximum | 66.35 | 37.78 |

没有全零、整窗常数、NaN或Inf坍塌。模型确实把全局零比例调到接近Real，但这不足以满足联合支持合同。

幅值分支采用严格正的`+1e-6`下限，因此生成正值P01/P05出现`1e-6`原子；Real validation的正值P01约`2.32e-5`、P05约`1.40e-4`。生成P50为0.018–0.021，而Real为0.00393；生成最大值达38–68，Real最大值为13.47。这个严格正参数化满足合法性，却产生新的条件幅值域标志。

## 5. 独立域probe结果

### 5.1 完整4×712窗口

| Candidate | Probe | Validation BA | AUC | D_confusion |
|---|---|---:|---:|---:|
| P26 epoch-zero | Logistic | 0.948–0.954 | 0.9872–0.9879 | 0.092–0.104 |
| P26 epoch-zero | MLP | 0.977–0.979 | 0.9925–0.9928 | 0.042–0.046 |
| P27 seed 2701 | Logistic/MLP/kNN | 1.000 | 1.000 | 0.000 |
| P27 seed 2702 | Logistic | 0.997–0.998 | 0.9999–1.000 | 0.004–0.006 |
| P27 seed 2702 | MLP | 0.999 | 1.000 | 0.002 |
| P27 seed 2702 | kNN | 1.000 | 1.000 | 0.000 |

CLOSE、HOLD、LIFT三个阶段同样接近或达到完全可分。分组bootstrap区间也接近或等于`[1,1]`。

### 5.2 Mask、支持统计和幅值

| Candidate | Mask-only BA/AUC | 支持统计BA/AUC | 条件幅值BA/AUC |
|---|---:|---:|---:|
| Seed 2701 | 1.000/1.000 | 0.990/0.997 | 0.951/0.995 |
| Seed 2702 | 1.000/1.000 | 0.979/0.991 | 0.952/0.990 |

显式模型没有降低mask-only可分性。即使总体zero fraction几乎对齐，逐taxelmask仍被完全识别；压缩为每patch激活数量与转移统计后也仍接近完全可分。条件幅值同样是强域标志。

### 5.3 Patch诊断

Seed 2701的单patch BA范围为0.679–1.000，seed 2702为0.771–1.000。两者的patch 00、06、09均达到BA/AUC=1.000；seed 2702的patch 04也完全可分。域标志不是单一patch造成。

尽管多数patch的零比例边际差已压到几个百分点，生成mask的0→1频率约0.027–0.028，仍高于Real的0.016；生成0→0约0.791–0.792，低于Real的0.815。模型用过多快速出现事件补偿总体激活率，形成新的时序识别规则。

## 6. 为什么P26 soft sparsity和P27显式mask都失败

P26 soft sparsity只匹配连续occupancy均值，无法表达精确零、每patch激活数量、联合空间模式和状态转移，因此失败是预期可解释的。

P27补上了这些目标，但短程非配对分布损失仍只约束有限投影和低维统计。模型可以同时满足总体zero fraction及若干batch统计，却通过以下方式离开Real联合分布：

- 不同patch之间的联合激活组合仍不一致；
- 出现/消失频率被推过Real目标；
- 若干patch保持完全可分；
- 条件幅值产生`1e-6`原子、偏高的中位数和过长尾部；
- train batch内分布匹配没有泛化到独立session/root上的逐taxelmask。

所以“显式二值支持”是必要的输出合同，但当前非配对目标不足以使支持分布可泛化。

## 7. 停止条件与验收

| 条件 | 结果 |
|---|---|
| 零值合同审计 | 完成 |
| 两个固定seed短程训练 | 完成 |
| Mask/幅值/patch/时间诊断 | 完成 |
| 输出合法性 | 通过 |
| Mask-only可分性下降 | **否** |
| 完整712D跨seed一致改善 | **否** |
| 最差D相对A提高至少0.05 | **否；实际下降0.040** |
| 完整训练门槛 | **未通过** |
| 历史test读取或用于选择 | 否 |

因此没有运行完整P24训练组，也没有增加第三个seed或继续调整阈值、温度和损失权重。

## 8. 工程交付

新增：

- `apps/audit_tactile_p27_support.py`；
- `apps/train_tactile_p27_support.py`；
- `apps/evaluate_tactile_p27_support.py`；
- `apps/summarize_tactile_p27.py`；
- `tests/test_tactile_p27_support.py`；
- 本报告及独立P27结果目录。

关键产物：

- `summary.json`、`support_audit.json`；
- `baseline_results.json`、`candidate_results.json`；
- `mask_diagnostics.json`、`amplitude_diagnostics.json`；
- `patch_diagnostics.json`、`training_diagnostics.json`；
- `split_integrity.json`、`integrity.json`；
- `p27_comparison.png`、`run_commands.json`；
- 两个seed的checkpoint、曲线与完整validation结果。

一个单步smoke run用于确认optimizer、mask离散化和保存合同，已单独放在`excluded_smoke/`，不计为实验候选。正式两个seed均按固定预算从头执行，无失败训练。

## 9. 最终回答

1. **Real与Sim的零值和支持差在哪里？** Real总体更密、patch间激活更均衡，且0→1/1→0变化显著更多。Epoch-zero进一步把Sim推得过稀疏。阈值分析还显示两域近零正值机制不同。
2. **soft sparsity为何没解决？** 它只匹配连续平均occupancy，无法约束精确零、激活数量、联合patch模式和时间转移。
3. **显式mask是否降低mask-only可分性？** 没有。两个seed的mask-only BA/AUC均为1.000，尽管全局zero fraction已接近Real。
4. **完整712D是否改善？** 没有，反而比P26 epoch-zero更容易区分；最佳seed的最差必需D为0.002。
5. **哪些因素仍暴露域标签？** 逐taxel联合mask、patch激活组合、出现/消失频率、多个完全可分patch，以及条件幅值的近零原子、中位数和尾部。
6. **是否超过P26基线、是否进入完整训练？** 没有。相对基线最差D下降0.040，未达到+0.05门槛，因此不值得完整训练。
7. **下一步是什么？** 停止当前非配对显式support模型。若继续研究，应先取得受控配对support数据，或证明一个source-conditioned联合mask模型能在同一小screen上降低mask-only独立probe；不能再以匹配全局激活率为依据扩大训练。

P27到此停止，未执行完整训练或历史测试复评。
