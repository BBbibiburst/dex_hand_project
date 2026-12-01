# P25：712D GAN训练链路审计与失效诊断

日期：2026-10-27  
项目根目录：`/home/zmy/dex_hand_project`  
基线HEAD：`54e7eef37c06ecf3f6f12c604b58d170cd9ebd2d`  
结果目录：`outputs/tactile_p25_gan_diagnosis_2026-10-27/`  
执行边界：只读取P23/P24数据与checkpoint；未修改真实数据、旧产物、物理、Strict或生产策略，未运行实机，未commit/push

## 1. 结论摘要

P25通过代码逐行核对、单批次反向传播、小样本过拟合、特征族/patch消融和去重评估，确认P23/P24失败的主因不是“生成器没有训练”或“评估误用了原Sim”。

主要证据：

1. 单批次中critic和generator均获得finite非零梯度并实际更新。critic更新99.998%的参数；generator第一步更新46,280个参数，L2改变量0.0430。
2. WGAN符号正确：critic最小化`D(fake)-D(real)+GP`，generator最小化`-D(fake)`；线性域对抗也以Real标签推动fake。没有阻断generator的`detach/no_grad`。
3. 域梯度确实到达generator：critic adversarial梯度L2为0.0704，线性域对抗为0.3294，均高于多数辅助项；域梯度并未被content loss数值压制。
4. 受控48+48小样本训练把低阶moment distance从0.3207降到最低0.1542，说明模型能够学习并改变输出；但独立probe由BA 0.7188/AUC 0.9414恶化到BA/AUC 1.000/1.000。即模型优化了内部代理，却制造了更容易识别的联合分布。
5. P24的stage-quantile预传输本身优于训练后的generator：完整特征validation BA由0.946升到0.999；幅值由0.693升到0.998；时间特征由0.686升到0.983；稀疏性两者仍约0.986–1.000。GAN残差整体在恶化而非改善独立域混淆。
6. 16个patch单独训练线性probe，P24生成后BA均约0.991–1.000。可分性分散在所有patch，不是单一坏patch或排列错误即可解释。
7. 未发现checkpoint错配、标签反转、重复归一化、错误逆变换或将原Sim冒充生成输出。评估实际执行`transport → normalizer → generator → real inverse`，比较Real与`Generator(Sim)`。
8. 找到两个真实工程问题：P24 Sim存在823个重复窗口及少量跨split完全相同窗口；checkpoint选择没有把epoch 0/no-residual传输纳入候选。去除跨split重复后所有probe仍BA/AUC=1.000，因此重复不是失败主因。

根因排序为：**训练目标/内部判别器与独立重训probe不对齐（高置信度）** → **Real/Sim在稀疏性、幅值、时间和patch局部结构上同时存在强差异（高置信度）** → **epoch-zero基线遗漏与首步梯度受零初始化限制（明确但次要）** → **Sim重复窗口与group provenance不充分（明确但不解释BA=1）**。当前没有证据支持先扩大模型。

## 2. 实际链路核对

### 2.1 数据与checkpoint

| 产物 | SHA-256 |
|---|---|
| P23 dataset | `9e675efed3dac17b32e2a39544d6550b1dac60d9ac58cfe3d0286faa60e60de7` |
| P23 seed 5 checkpoint | `efaccf2a647c2141a72b66c3843080131a2ca50d9878c4aba5d28cb42eaa8a34` |
| P24 dataset | `1f935fd750e7fe464cc9c05307cd60d063119c2d5c96b50c6067bcc761f039fe` |
| P24 seed 11 checkpoint | `b1e664a1849d04d32950232589236554aab2ffe18cecc17cca50ff00a0380c19` |
| P24 split | `f53186e433dd03ce2633bcce9e9ed460520ae148145c7d72a7d02b90084edb19` |

P24 seed 11 checkpoint明确记录quantile transport、pair weight 3.0、moment 0.2、identity 0.1、marginal 0.5、projection 0.2、1,472,928个generator参数，与P24报告一致。

### 2.2 数据路径

训练代码`apps/train_tactile_712d_gan.py`的实际路径为：

1. 只用train组拟合stage quantile或CORAL（约第395–418行）；
2. `log1p`后按taxel median/IQR归一化并clip到`[-8,8]`（第108–124行）；
3. generator接收`[B,4,712]`，保持16 patch和4帧时间结构（第228–280行）；
4. 物理输出用Real normalizer逆变换，`expm1`保证非负（第121–124行）；
5. 评估代码重新加载checkpoint transport、normalizer和generator，并明确比较generated=0、Real=1（`evaluate_tactile_712d_gan.py`约第31–63、172–188行）。

没有双重归一化：quantile/CORAL在物理processed空间先执行，随后只进行一次Real normalizer。验证/test复用checkpoint中的train统计。

### 2.3 对抗损失与更新

| 项目 | 审计结果 |
|---|---|
| critic目标 | `mean(D(fake))-mean(D(real))+5*GP`，最小化方向正确 |
| generator WGAN目标 | `-mean(D(fake))`，方向正确 |
| 线性域标签 | Real=1、fake=0；generator使fake趋向1，方向正确 |
| fake detach | 仅critic update使用`no_grad`，generator update重新前向，无误 |
| optimizer | G、critic、linear参数集正确，均执行zero_grad/backward/step |
| train/eval | 验证前generator切到eval，之后恢复train；模型无BN/Dropout状态歧义 |
| checkpoint | 保存验证selection最优generator；评估严格load该state |
| resume | P23/P24没有恢复训练路径，不存在错误resume状态 |

generator更新时没有冻结critic/linear参数，因此也会计算两者无用梯度，但这些梯度在下一轮对应optimizer前被清零，不改变generator梯度或模型参数；这是额外计算，不是失败原因。

## 3. 单批次梯度与参数更新

输入输出均为`[32,4,712]`，诊断在CUDA实际执行一次critic、linear和generator更新。

| 指标 | 结果 |
|---|---:|
| critic loss / gradient L2 | 4.5566 / 3.3741 |
| generator total loss / gradient L2 | 1.7620 / 0.3415 |
| generator参数改变量L2 | 0.0430 |
| critic参数改变量L2 | 0.04261 |
| finite | 通过 |

generator各损失对参数的梯度L2：

| 损失 | 加权后value | gradient L2 |
|---|---:|---:|
| critic adversarial | -0.0319 | 0.0704 |
| linear adversarial | 0.8585 | **0.3294** |
| mean+std | 0.2109 | 0.0114 |
| marginal | 0.0849 | 0.0057 |
| random projection | 0.1203 | 0.0314 |
| identity | 0 | 0 |
| rank paired | 0.5193 | 0.0327 |

域梯度与辅助梯度cosine为0.0559，接近正交而非强烈反向冲突。最大梯度来源恰好是域对抗，因此“辅助损失完全压住GAN”不成立。

第一步只有decoder的46,280个参数更新，encoder、GRU和global net为0。这来自每个decoder末层权重与bias全零初始化：初始输出严格为identity，但也阻断首步向上游传播。第二步后末层不再为零，梯度可以进入上游，因此这是短暂冷启动，不足以解释数百步后的完全失败，但未来实现应记录并处理。

## 4. 小样本过拟合能力

固定48个Real和48个Sim，32组训练、16组验证，按当前P24损失训练120步。

| Step | moment distance | residual RMS | 外部probe BA/AUC |
|---:|---:|---:|---:|
| 0 | 0.3207 | 0 | 0.7188 / 0.9414 |
| 20 | 0.2750 | 0.2839 | 1.000 / 1.000 |
| 60 | 0.1595 | 0.5041 | 1.000 / 1.000 |
| 80 | **0.1542** | 0.5445 | 1.000 / 1.000 |
| 120 | 0.2037 | 0.6072 | 1.000 / 1.000 |

生成器能够改变输出并拟合均值/方差代理，因此不存在“容量小到连训练子集都无法变化”的证据。但它没有学会使重新训练的外部probe混淆；训练20步后反而完全可分。这个结果把问题定位到**目标代理和对抗博弈失配**，而不是基础autograd或optimizer失效。

## 5. 数据处理与划分审计

### 5.1 合同正确部分

- Real/Sim分别为`[11110,4,712]`和`[6359,4,712]`，全部finite；
- 16 patch长度总和为712，拆分/拼接顺序在train/evaluate一致；
- flip作用于patch内部行列维，segment swap只交换等长32维块，且一次变换在整个4帧窗口内一致；
- 窗口在单一stage中构造，不跨CLOSE/HOLD/LIFT；
- Real session与Sim group在train/validation/test集合中均无group交叉；
- Real 11,110个窗口无完全重复或跨split重复。

### 5.2 新发现的数据问题

Sim 6,359个窗口中只有5,536个唯一窗口，共823个重复。train/validation、train/test、validation/test分别存在5、3、3种相同hash；其中最主要的是123个跨多个group的全零CLOSE窗口，另有少量相同64-taxel激活窗口。

原因是P24只按首帧qpos+object position生成group hash；不同历史episode即使产生相同触觉片段，也可能进入不同split。这属于独立性质量缺陷。P25删除与train完全相同的31个validation、17个test Sim窗口后重新评估，Logistic、MLP和kNN仍全部BA/AUC=1.000，因此它不能解释主结论，但下一版split应按source lineage、初态和轨迹hash联合分组。

## 6. 域分类依据

下表是P24 validation上的方向一致诊断probe：

| 特征族 | Quantile transport、generator前 BA/AUC | 训练generator后 BA/AUC |
|---|---:|---:|
| 完整`4×712` | 0.946 / 0.997 | **0.999 / 1.000** |
| patch幅值统计 | 0.693 / 0.831 | **0.998 / 0.997** |
| 零值/稀疏性 | 0.986 / 1.000 | **1.000 / 1.000** |
| 时间差分 | 0.686 / 0.775 | **0.983 / 0.991** |

结论非常明确：quantile预传输已经改善幅值和时间统计，训练后的GAN残差却在所有特征族上恶化。P23也呈同方向：generator前完整BA 0.847，训练后1.000。

P24生成后的16个单patch probe BA均为0.991–1.000，说明domain cue遍布五指和掌面。未知的旋转/翻转会贡献差异，但即便完全忽略空间方向，仅用幅值、稀疏和时间聚合仍近乎完全可分，因此空间排列不是唯一解释。

## 7. 最小修复与对照

明确问题是checkpoint选择从epoch 1开始，未把更好的epoch 0/no-residual候选纳入。P25新增独立工具`apps/create_tactile_p25_epoch0_checkpoint.py`，保留相同train-only quantile transport和normalizer，仅将generator恢复为严格identity残差。它不覆盖P24 checkpoint。

在去除跨split重复后的历史holdout诊断：

| 候选 | Logistic BA/AUC | MLP BA/AUC | kNN BA/AUC |
|---|---:|---:|---:|
| P24训练generator | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| epoch-zero修复 | 0.950–0.953 / 0.988–0.989 | 0.988 / 0.999 | 0.980 / 0.986 |

修复避免了generator带来的进一步恶化，但仍远未达到90%混淆目标，因此状态为`DIAGNOSED_NOT_FIXED`。它证明“训练后的残差有害”，而不是证明quantile transport已经成功。

本轮没有扩大模型或继续搜索权重，因为单批次和小样本证据不支持容量为首要原因；盲目扩容只会给内部critic与generator提供更强的相互过拟合能力。

## 8. 根因排序

### 1. 训练目标与最终验收不对齐——高置信度

- 内部域梯度存在且最大；
- 低阶moments得到改善；
- 重新训练的外部probe却由较难区分变成完全可分；
- 当前每次只更新一次critic/linear，generator可学习内部判别器盲点；
- checkpoint选择只用单个线性probe及moment/diversity代理，且遗漏epoch 0。

### 2. 多因素域差异过强——高置信度

稀疏、幅值、时间和几乎每个patch均独立携带域标签。Real最大值13.47、Sim最大值0.943，真实processed算法和单位仍未知；两域任务、物体及采样协议也未严格配对。

### 3. 数据独立性与初始化问题——确认但影响次要

Sim存在跨split重复窗口；零初始化使首步只更新decoder输出层。二者应修复，但去重评估和长期训练结果表明它们不是BA=1的充分解释。

### 4. 模型容量不足——证据不足

1.47M参数模型能产生大残差并显著改变moment；当前失败更像优化到错误目标，而不是无法表达变换。没有理由先扩大模型。

## 9. 下一步建议

下一步应先改变训练目标，不应先扩大模型：

1. 固定当前712D架构；将epoch-zero纳入checkpoint选择；
2. 使用多个持续更新或周期性从头重训的held-out probes作为验证目标，而不是单个同步线性对手；
3. 提高critic相对generator的更新预算，并记录critic泛化到validation的能力；
4. 将稀疏性、幅值和时间特征分别设置验证门槛，任何一族恶化就拒绝checkpoint；
5. 重建Sim split时合并source lineage/轨迹hash并去除跨split重复；
6. 只有新目标能在固定小样本上降低独立probe AUC，才进入完整P24训练。若仍失败，再转向受控配对或明确真实processed合同，而不是继续加参数。

## 10. 工程交付

新增：

- `apps/diagnose_tactile_p25_gan.py`；
- `apps/create_tactile_p25_epoch0_checkpoint.py`；
- `apps/summarize_tactile_p25.py`；
- `tests/test_tactile_p25_gan_diagnosis.py`；
- `single_batch_diagnostic.json`、`overfit_diagnostic.json`、`feature_attribution.json`；
- `data_contract_audit.json`、`deduplication.json`；
- `repair_epoch0/`、`deduplicated_historical_test/`；
- `p25_failure_diagnosis.png`、`summary.json`、`run_commands.json`。

首次P25诊断运行因新增脚本没有恢复临时linear probe的`requires_grad`状态而在第二次迭代停止；错误和修复记录在`failed_runs.json`。这不是P23/P24代码错误，修复后全流程从头成功重跑。

工程验证：定向pytest **7 passed**；相关Ruff **All checks passed**。旧checkpoint、dataset和split hash均保持不变。

## 11. 最终回答

1. **梯度和参数更新是否正确？** 是。critic和generator都有finite非零梯度并实际更新；WGAN和线性对抗方向正确。
2. **内部损失是否推动域混淆？** 它确实推动generator欺骗内部判别器，但没有推动对重新训练外部probe的泛化混淆；训练反而让外部识别更容易。
3. **生成器能否在小规模训练集学习？** 能改善低阶moment并产生显著残差，但不能使独立probe混淆，因此基本优化链路可用、目标效果失败。
4. **是否存在数据处理、checkpoint或评价错误？** 没有发现会解释BA=1的处理或评价错误；发现epoch-zero未参与选择和少量Sim跨split重复。去重不改变结论，epoch-zero只带来有限改善。
5. **主要问题是什么？** 首要是优化目标/判别器博弈与最终外部probe不对齐，其次是多特征族同时存在强数据差异；不是已证实的模型容量不足。
6. **最强证据是什么？** 同一quantile预传输在generator前明显更难区分，经过训练generator后幅值、稀疏、时间和完整712D全部接近BA/AUC=1；小样本训练也复现相同恶化。
7. **下一步扩大模型还是改变目标？** **先改变训练目标。** 在固定架构上通过小样本独立probe验收后，才讨论容量。

P25到此停止，未启动新一轮大规模训练。
