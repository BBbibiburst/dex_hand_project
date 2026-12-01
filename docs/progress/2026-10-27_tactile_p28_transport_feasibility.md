# P28：712D域混淆可达性上界与非参数分布传输

日期：2026-10-27  
项目根目录：`/home/zmy/dex_hand_project`  
基线HEAD：`54e7eef37c06ecf3f6f12c604b58d170cd9ebd2d`  
结果目录：`outputs/tactile_p28_transport_feasibility_2026-10-27/`  
执行边界：未修改真实数据、P23–P27产物、物理、Strict或生产策略；未训练GAN，未运行实机，未commit/push

## 1. 结论摘要

P28使用P24原训练组内部的4折grouped cross-validation，实际复现了epoch-zero基线并执行了Real训练分布采样上界。结果是：**Real训练分布采样上界未达到90%域混淆要求，因此按预注册停止条件没有执行实验C非参数传输。**

- 交叉验证只使用P24 train groups；历史validation和test均未读取；
- Real按session分组，共47个有有效窗口的训练sessions；Sim按初始状态组分组，共77个训练groups；
- Sim审计覆盖113个全数据初始状态组、265个episode sources和249个轨迹窗口hash；没有source跨初态组，也没有相同轨迹hash跨初态组；
- A组fold-local epoch-zero的Logistic BA为0.934–0.937、AUC约0.985–0.986；MLP BA为0.971–0.975、AUC约0.994–0.995；
- B组直接从训练Real分布抽样，明显优于A组，但仍可被独立probe稳定区分；
- 最关键的session-balanced B组：Logistic BA 0.703–0.705、AUC 0.751–0.753、`D_confusion` 0.590–0.595；MLP BA 0.717–0.725、AUC 0.777–0.786、`D_confusion` 0.550–0.565；
- kNN仍为BA 0.719、AUC 0.768、`D_confusion` 0.562；
- 必需probe最差`D_confusion=0.550`，距0.90仍差0.350；AUC也远不在`[0.475,0.525]`；
- mask、幅值和patch诊断表明session balancing降低了可分性，但跨session差异仍系统存在；
- 当前评估下，训练Real样本本身不能可靠复现留出Real session，因此无法把后续C组的成功或失败唯一归因于Sim→Real映射质量。

结论边界：这不是说目标Real分布在数学上不可采样，而是说明**在当前47个训练session、现有配置/任务混合和当前分组泛化要求下，训练Real经验分布没有提供足以支持90%域混淆验收的可达上界。**

## 2. 数据与分组完整性

### 2.1 使用范围

| 项目 | 数量/规则 |
|---|---|
| 数据源 | P26去除非零跨split重复后的P24 expanded dataset |
| 使用split | 仅原P24 train |
| Real独立组 | 47个有窗口session |
| Sim独立组 | 77个train初始状态组 |
| CV | 4折，稳定hash分配 |
| Real fold组数 | 10 / 6 / 18 / 13 |
| Sim fold组数 | 20 / 19 / 13 / 25 |
| 每折每域上限 | 240个group-balanced窗口 |
| 历史validation/test | 均未读取 |

每个session/root的全部窗口只属于一个fold。窗口按group和stage限额抽取，没有随机拆分相邻窗口。

### 2.2 Sim来源审计

从`sim_unit`恢复episode来源，以初始状态group作为主分组，并对每个episode的有序窗口计算轨迹hash：

| 项目 | 结果 |
|---|---:|
| 全数据初始状态groups | 113 |
| Episode sources | 265 |
| 唯一轨迹hash | 249 |
| 同一source落入多个初态组 | 0 |
| 相同轨迹hash跨初态组 | 0 |
| Source内部窗口group一致 | 是 |

因此现有初始状态group足以把相同source和相同轨迹约束在同一折。16个重复轨迹hash只发生在同一初态组内，没有形成跨折来源泄漏。

### 2.3 Real配置组成

进入CV的47个训练sessions只覆盖两个配置版本：

| Fold | `2c295d254fdd` | `d89a69f0904e` |
|---:|---:|---:|
| 0 | 8 | 2 |
| 1 | 4 | 2 |
| 2 | 13 | 5 |
| 3 | 11 | 2 |

P24全库中的第三配置版本没有有效train窗口进入本次CV，因此本轮上界不能外推到该版本。配置版本在各折均不是单一值，但物体、采集日期、stable/slip协议和session特性仍高度相关，无法仅通过配置hash分层消除。

## 3. 实验A：fold-local epoch-zero基线

每折只使用其训练groups重新拟合：

1. 分阶段712D taxel quantile transport；
2. transported Sim的log robust normalizer；
3. Real训练组的log robust normalizer；
4. identity/no-residual输出。

聚合out-of-fold结果：

| Probe | BA | AUC | D_confusion | Grouped BA 95% CI |
|---|---:|---:|---:|---:|
| Logistic seed 11 | 0.934 | 0.985 | 0.131 | 0.901–0.960 |
| Logistic seed 12/13 | 0.937 | 0.985–0.986 | 0.127 | 约0.904–0.962 |
| MLP seed 11 | 0.975 | 0.995 | 0.051 | 0.954–0.990 |
| MLP seed 12 | 0.973 | 0.994 | 0.054 | 0.953–0.989 |
| MLP seed 13 | 0.971 | 0.994 | 0.058 | 0.948–0.990 |
| kNN | 0.913 | 0.970 | 0.174 | 0.874–0.947 |

这与P26开发validation结论一致：epoch-zero优于训练后的GAN，但完整712D仍高度可分。数值不完全相同是因为P28改为P24 train内部4折、每折重新拟合统计量并限制每组贡献，而不是复用P26固定development validation。

四折mask-only BA/AUC均为1.000/1.000；条件幅值BA为0.821–0.888；单patch BA总体范围为0.488–0.861。域标志仍以联合mask和幅值为主。

## 4. 实验B：Real训练分布采样上界

### 4.1 防止虚假上界

每个外折的Real训练sessions再稳定划分为：

- donor sessions：只用于产生“生成域”样本；
- probe-positive sessions：只作为probe训练中的Real标签；
- held-out sessions：只用于外折评估。

因此没有把同一个Real窗口同时放到Generated和Real标签中。输出是Real训练样本的直接采样，明确只作为诊断上界，不是Sim→Real映射。

比较两个预注册版本：

1. pooled：按stage从donor窗口池抽样，窗口多的session贡献更大；
2. session-balanced：先均衡轮换donor session，再在相同stage内抽样。

### 4.2 Pooled结果

| Probe | BA范围 | AUC范围 | D_confusion范围 |
|---|---:|---:|---:|
| Logistic，3 seeds | 0.734–0.736 | 0.776–0.780 | 0.528–0.532 |
| MLP，3 seeds | 0.740–0.747 | 0.817–0.821 | 0.507–0.520 |
| kNN | 0.780 | 0.824 | 0.440 |

Pooled抽样明显优于A，但session不均衡仍提供较强域线索。

### 4.3 Session-balanced关键上界

| Probe | BA | AUC | D_confusion | Grouped BA 95% CI |
|---|---:|---:|---:|---:|
| Logistic seed 11 | 0.703 | 0.751 | 0.595 | 0.642–0.754 |
| Logistic seed 12 | 0.704 | 0.753 | 0.592 | 0.644–0.755 |
| Logistic seed 13 | 0.705 | 0.753 | 0.590 | 0.646–0.757 |
| MLP seed 11 | 0.725 | 0.786 | 0.550 | 0.669–0.780 |
| MLP seed 12 | 0.717 | 0.777 | 0.565 | 0.664–0.772 |
| MLP seed 13 | 0.718 | 0.782 | 0.564 | 0.663–0.773 |
| kNN | 0.719 | 0.768 | 0.562 | 0.667–0.767 |

所有必需probe都没有达到BA/AUC随机区间。Grouped CI也没有落入等效范围。最差必需D为0.550，距离0.90尚差0.350。

CLOSE、HOLD、LIFT均未稳定通过：Logistic各阶段D约0.53–0.68，MLP约0.50–0.60。结果不是由单一阶段造成。

## 5. 上界可分性的来源

### 5.1 Mask与幅值

Session-balanced四折诊断范围：

| 特征 | BA范围 | AUC范围 |
|---|---:|---:|
| Mask-only | 0.707–0.795 | 0.778–0.912 |
| 非零幅值统计 | 0.572–0.663 | 0.650–0.711 |

直接抽取真实训练窗口后，mask和幅值可分性都明显低于A组，但仍能识别donor sessions与留出sessions。训练Real数据没有覆盖留出session的完整联合支持与幅值分布。

### 5.2 Patch

Session-balanced单patch BA总体范围为0.425–0.727，中位数约0.572。部分patch已经接近随机，另一些仍明显携带session身份。相比A组0.488–0.861有所改善，但不足以使完整712D联合分布混淆。

### 5.3 配置与任务混杂

两种配置在每折均存在，但比例不同；同时session名称显示stable/slip、物体、日期和采集批次并未正交设计。Probe可以利用配置共同特征、对象/动作协议、processed版本和session基线。当前数据不能把这些效应从“目标Real域”中分离。

## 6. 实验C决策

实验B的预注册门槛要求所有Logistic/MLP seed同时满足：

- BA位于`[0.45,0.55]`；
- AUC位于`[0.475,0.525]`；
- `D_confusion>=0.90`。

Session-balanced上界没有满足任何必需probe的完整条件。因此：

- 没有执行712D最优传输或熵正则传输；
- 没有拟合任何C组代价权重或正则参数；
- 没有启动GAN训练；
- 没有查看历史validation/test来选择方法。

在上界失败后继续优化C，只会把“跨session目标漂移”和“映射误差”混在一起，无法回答非参数传输是否真正有效。

## 7. 最终判断

| 问题 | 结论 |
|---|---|
| 现有Real训练分布能否达到90%上界？ | **不能** |
| Session balancing是否有帮助？ | 有，D从约0.51提高到约0.55–0.59，但不足 |
| A组是否复现既有结论？ | 是，仍高度可分 |
| 是否执行C组非参数传输？ | 否，符合停止条件 |
| 是否可声称目标不可达？ | 不能作数学绝对结论；只能说当前分组协议和数据下未证实可达 |
| 下一步 | 先按采集配置、任务/物体协议和session基线重新定义条件目标，再复跑B上界 |

下一项最有信息量的工作不是训练更强映射，而是建立**条件化Real上界**：在每个配置版本、对象/动作协议和采集批次内分别做donor→held-session测试。只有至少一个预先定义的条件子域能够通过上界，才值得在该条件内实施非参数Sim→Real传输。

## 8. 工程交付

新增：

- `apps/run_tactile_p28_feasibility.py`；
- `apps/summarize_tactile_p28.py`；
- `tests/test_tactile_p28_feasibility.py`；
- 本报告与P28独立结果目录。

主要产物：

- `summary.json`；
- `split_integrity.json`；
- `baseline_results.json`；
- `upper_bound_results.json`；
- `transport_results.json`；
- `patch_diagnostics.json`；
- `feature_family_diagnostics.json`；
- `cv_results.json`；
- `p28_comparison.png`；
- `run_commands.json`、`integrity.json`。

P28到此停止。实验C和GAN均未启动，历史validation/test未读取。
