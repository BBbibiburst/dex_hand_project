# P26：712D触觉域混淆目标重设计与固定容量对照实验

日期：2026-10-27  
项目根目录：`/home/zmy/dex_hand_project`  
基线HEAD：`54e7eef37c06ecf3f6f12c604b58d170cd9ebd2d`  
结果目录：`outputs/tactile_p26_objective_redesign_2026-10-27/`  
执行边界：未修改真实数据、P18–P25产物、物理、Strict或生产策略；未运行实机，未commit/push

## 1. 结论摘要

P26保持P24的712D Patch-aware Generator和1,472,928个参数不变，正式比较了epoch-zero分阶段分位数传输、多判别器对抗训练和不依赖判别器的直接分布匹配。结果是：**没有一个训练目标在独立validation上稳定超过epoch-zero基线，未达到90%域混淆目标。**

- 所有候选输入输出均为`[B,4,712]`；
- A组epoch-zero基线的最差必需probe域混淆度为0.042；
- B组1:1更新使Logistic、MLP和kNN全部变为BA/AUC=1.000；
- B组5:1提高判别器预算后优于1:1，但最差必需域混淆度仍只有0.034，且弱于A组；
- C组直接分布匹配是训练候选中数值最好的方案，最差必需域混淆度为0.048，但Logistic、MLP、kNN、patch和特征族结果没有一致超过A组；
- C组验证Logistic BA为0.954–0.955、AUC约0.987，MLP BA为0.972–0.976、AUC约0.992，仍接近完全可分；
- 所有训练候选的稀疏性特征仍为BA/AUC=1.000，是最稳定的残余域标志；
- 输出均finite、非负，并保留961个不同validation窗口，没有通过全零、常数或非法值制造混淆；
- 因B、C均没有明确且可重复的改善，按预注册条件停止：未执行D组、未扩大到完整P24训练组、未查看已暴露的P24历史测试集进行选择。

当前最强证据指向：**仅用连续的soft sparsity代理不能匹配真实与仿真的离散零值支持；内部分类器即使增加更新次数，也仍可被generator利用而不能泛化到重新训练的独立probe。** 下一步应先在固定小规模screen上重新设计显式的激活支持/零掩码目标，而不是扩大生成器。

## 2. 冻结合同与数据完整性

### 2.1 模型和信号合同

| 项目 | P26设置 |
|---|---|
| 输入/输出 | `4×712 → 4×712` |
| 信号 | Real processed / Sim processed |
| Patch结构 | 16块，沿用P23/P24切分 |
| Generator参数量 | 1,472,928 |
| 基础传输 | train-only、stage-conditional quantile transport |
| 训练screen | 8个Real train groups、12个Sim train groups；每域最多512窗口 |
| Validation评估 | 每域最多500窗口；Real按session、Sim按group保留来源 |
| 标签 | Real=1，Generated Sim=0 |
| 测试使用 | 未使用历史P24 test进行选择或调参 |

训练、分位数、normalizer和probe标准化均只使用train。Validation不参与generator梯度更新。

### 2.2 重复窗口与split处理

P26重新审计P24 expanded dataset：

| Domain | 原窗口 | P26窗口 | 与train数值相同 | 保留自然全零 | 删除非零来源重复 | group交叉 |
|---|---:|---:|---:|---:|---:|---:|
| Real | 11,110 | 11,110 | 0 | 0 | 0 | 0 |
| Sim | 6,359 | 6,352 | 48 | 41 | 7 | 0 |

41个跨split全零窗口被视为自然可重复观测而保留；7个非零且与train完全相同的窗口从validation/test排除。没有按数值相同一律删除。处理后的dataset SHA-256为`a6f75e72aac719170baba8b957bb27936ad17f07f359e7b16ac8d104e24f81fa`。

P24原split SHA-256仍为`f53186e433dd03ce2633bcce9e9ed460520ae148145c7d72a7d02b90084edb19`。

## 3. A组：epoch-zero正式基线

A组使用P24 train-only分阶段quantile transport和Real normalizer，但Generator residual严格为identity，不经过训练后的残差。

| Probe | Validation BA | AUC | D_confusion | Grouped BA 95% CI范围 |
|---|---:|---:|---:|---:|
| Logistic，3 seeds | 0.948–0.954 | 0.9872–0.9879 | 0.092–0.104 | 约0.915–0.983 |
| MLP，3 seeds | 0.977–0.979 | 0.9925–0.9928 | 0.042–0.046 | 约0.954–0.994 |
| kNN | 0.914 | 0.9599 | 0.172 | 0.848–0.960 |

它没有达到目标，但明显优于P24训练后的Generator。A组特征族BA为：幅值0.706、稀疏性0.972、时间0.609。16个单patch BA范围为0.559–0.813。

输出finite且非负，最大值13.1749，zero fraction为0.9286，961/1000窗口唯一。较高的constant-taxel比例反映分位数传输和稀疏支持，不等同于整窗常数坍塌。

Checkpoint SHA-256：`385c3f6e390d0457216d37033184df778a01d527415716e842a73eb26acce08c`。

## 4. B组：增强多判别器对抗训练

B组保持Generator不变，同时使用Patch-aware WGAN critic、Logistic域头和MLP域头。Generator分别接收`-critic(fake)`以及使fake趋向Real标签的两个BCE梯度。

第一步Generator梯度L2证明三个头都实际参与反向传播：

| 更新比 | WGAN critic | Logistic | MLP |
|---|---:|---:|---:|
| 1:1 | 0.0664 | 0.3169 | 0.0375 |
| 5:1 | 0.0757 | 0.3352 | 0.0539 |

### 4.1 1:1结果

独立validation Logistic、MLP和kNN全部为BA/AUC=1.000，`D_confusion=0`。幅值BA为0.998、稀疏性1.000、时间0.810；16个patch BA为0.987–1.000。该目标比epoch-zero明显恶化。

### 4.2 5:1结果

增加判别器预算能减轻1:1的失效，但仍没有超过A组：

| Probe | Validation BA | AUC | D_confusion |
|---|---:|---:|---:|
| Logistic，3 seeds | 0.973–0.976 | 0.9979–0.9983 | 0.048–0.054 |
| MLP，3 seeds | 0.982–0.983 | 0.9981–0.9983 | 0.034–0.036 |
| kNN | 0.905 | 0.9560 | 0.190 |

幅值、稀疏性、时间BA分别为0.808、1.000、0.724；单patch BA为0.727–0.904。结果说明更强的在线判别器训练是有方向的改进，但仍不能转化为对独立重训probe的泛化混淆。

Checkpoint SHA-256：1:1为`10699b83bc638f176ad200b4fc0ddd6d53e4dd83863870ba00c81d59031529a9`；5:1为`49114411d0eae8ed610786a5e09980c514cc891868942ac8a9dd50d492d068ff`。

## 5. C组：直接分布匹配

C组完全不使用GAN判别器。固定损失包括：全局sliced Wasserstein、逐patch统计、soft sparsity、逐taxel排序分位数以及4帧时间差分/相邻帧相关性。

为避免单项数值尺度支配，先分别计算第一批对Generator的梯度L2，再以patch统计梯度为参考做有限裁剪的梯度平衡：

| 损失 | 初始gradient L2 | 实际权重 |
|---|---:|---:|
| Sliced Wasserstein | 0.1554 | 0.1363 |
| Patch statistics | 0.02118 | 1.0000 |
| Soft sparsity | 0.05813 | 0.3644 |
| Taxel quantiles | 0.01270 | 1.6683 |
| Temporal | 0.001466 | 10.0000 |

Validation结果：

| Probe | BA | AUC | D_confusion |
|---|---:|---:|---:|
| Logistic，3 seeds | 0.954–0.955 | 0.9873–0.9881 | 0.090–0.092 |
| MLP，3 seeds | 0.972–0.976 | 0.9916–0.9925 | 0.048–0.056 |
| kNN | 0.913 | 0.9591 | 0.174 |

C组是训练候选中数值最好者，但不是对A组的稳定提升：Logistic基本相同或略差；MLP最差seed的D只从0.042提高到0.048；kNN近乎相同；幅值BA从0.706恶化到0.752；稀疏性从0.972恶化到1.000；时间AUC从0.776降到0.636，但BA只从0.609变为0.618。单patch BA为0.565–0.849，也没有整体优于A组。

输出finite、非负，最大值17.287，zero fraction为0.3716，mean taxel std为0.04446，constant-taxel fraction为0.0323；不存在整窗全零或常数坍塌。

Checkpoint SHA-256：`e278d4137eed5145a59bcabf670d76287f7986befa6313d1d28826df913ecef3`。

## 6. 分阶段、特征族与patch诊断

每个候选的Logistic、三个MLP seeds和kNN均保存CLOSE/HOLD/LIFT分阶段BA、AUC、recall和混淆矩阵。由于这些结果来自同一组validation session/root，阶段窗口不是新增独立组；任何单阶段波动都不能替代总体分组判断。

必需的Logistic/MLP probes在各阶段的范围如下：

| 候选 | Stage | BA范围 | AUC范围 | D_confusion范围 |
|---|---|---:|---:|---:|
| A epoch-zero | CLOSE | 0.934–0.966 | 0.975–0.983 | 0.068–0.132 |
| A epoch-zero | HOLD | 0.990–0.995 | 0.996–1.000 | 0.010–0.020 |
| A epoch-zero | LIFT | 0.938–0.985 | 0.999–1.000 | 0.030–0.124 |
| B 1:1 | CLOSE/HOLD/LIFT | 1.000 | 1.000 | 0.000 |
| B 5:1 | CLOSE | 0.953–0.967 | 0.994–0.996 | 0.066–0.094 |
| B 5:1 | HOLD | 0.995–1.000 | 1.000 | 0.000–0.010 |
| B 5:1 | LIFT | 0.979–0.988 | 0.997–0.998 | 0.024–0.042 |
| C direct | CLOSE | 0.952–0.964 | 0.977–0.987 | 0.072–0.097 |
| C direct | HOLD | 0.990 | 0.990 | 0.020 |
| C direct | LIFT | 0.935–0.979 | 0.998–0.999 | 0.042–0.130 |

三个阶段都没有跨probe稳定接近随机。C在部分CLOSE/LIFT阈值指标上略有变化，但AUC仍远离0.5；HOLD几乎完全可分。

跨候选最稳定的结论是：

1. **稀疏性仍完全或近乎完全可分。** A组BA 0.972/AUC 0.9997；B和C均为1.000/1.000。
2. **连续幅值匹配不是唯一障碍。** C把时间AUC降低到0.636，但完整712D AUC仍约0.988。
3. **域标志分布在多个patch。** A组单patch BA最高0.813；C组最高0.849；B组更高。没有证据支持只修一个patch。
4. **soft sparsity目标没有重建离散零值支持。** C的zero fraction从A组0.929变为0.372，但Real与generated之间的稀疏结构反而被线性probe完全分开。这说明匹配连续代理不等于匹配零掩码的联合分布。

完整分阶段结果保存在各候选的`results.json`；合并后的特征族和patch结果分别位于`feature_family_diagnostics.json`和`patch_diagnostics.json`。

## 7. 停止条件与验收

| 条件 | 结果 |
|---|---|
| A组正式复现 | 完成 |
| B组1:1、5:1短程对照 | 完成 |
| C组直接分布匹配 | 完成 |
| B或C稳定超过A | **否** |
| D组混合目标 | 未执行，符合停止条件 |
| 完整P24训练组训练 | 未执行，短程screen无优势 |
| 历史P24 test用于选择 | 否 |
| Logistic和MLP均`D_confusion≥0.90` | **失败** |
| BA和AUC均接近随机 | **失败** |
| 输出合法、非整窗坍塌 | 通过 |

当前最佳训练候选C的最差必需域混淆度为0.048，距0.90尚差0.852。该0.006的数值优势相对A组0.042不足以构成跨probe、跨seed和跨特征族的一致改善。

## 8. 工程记录

新增：

- `apps/prepare_tactile_p26_dataset.py`；
- `apps/train_tactile_p26_objectives.py`；
- `apps/evaluate_tactile_p26_candidates.py`；
- `apps/summarize_tactile_p26.py`；
- `tests/test_tactile_p26_objectives.py`；
- 本报告与独立P26结果目录。

P26多判别器脚本首次运行在更新前因Logistic输出`[B,1]`与标签`[B]`不一致而停止，没有执行optimizer step。修复为显式`squeeze(-1)`后从头运行；错误记录在`failed_runs.json`。这不是P23–P25旧代码错误。

主要产物：

- `summary.json`；
- `baseline_results.json`、`candidate_results.json`；
- `training_diagnostics.json`；
- `feature_family_diagnostics.json`、`patch_diagnostics.json`；
- `split_integrity.json`；
- `p26_comparison.png`；
- `run_commands.json`；
- A/B/C各自checkpoint、训练曲线和完整validation结果。

## 9. 最终回答

1. **哪个目标最能降低独立probe的域可分性？** 在实际训练目标中，C组直接分布匹配最好；但把无训练A组也纳入比较后，epoch-zero仍是更一致的基线。B组5:1优于1:1，但仍弱于A。
2. **是否超过epoch-zero基线？** 没有稳定超过。C只在MLP最差seed上有0.006的D数值提升，Logistic、kNN、幅值、稀疏和patch结果不支持一致改善。
3. **改善是否跨probe和seed稳定？** 否。所有Logistic和MLP seeds仍远离随机，AUC均约0.987以上。
4. **哪些部分仍完全可分？** B、C的稀疏性BA/AUC均为1.000；B1多patch接近或等于1.000。C虽改善时间AUC，但完整712D仍高度可分。
5. **距0.90还有多远？** 最佳训练候选C的最差必需`D_confusion=0.048`，差0.852。
6. **下一步是什么？** 停止本轮，不扩大模型、不增加混合候选。下一次只应在相同小screen上验证显式零掩码/激活支持建模，使离散support匹配真正可微且可被独立probe检验；若仍不能超过epoch-zero，则当前非配对目标应判为不适合。

P26到此停止，未执行D组、完整训练或历史测试复评。
