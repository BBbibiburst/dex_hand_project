# P32-A：五任务历史成功轨迹模板可复用性审计

日期：2026-11-03  
项目根目录：`/home/zmy/dex_hand_project`  
基线 HEAD：`54e7eef37c06ecf3f6f12c604b58d170cd9ebd2d`  
结果目录：`outputs/five_task_p32_a_template_audit_2026-11-03/`  
执行性质：只读审计；未修改任务代码、物理参数、Strict阈值或P31数据，未运行MuJoCo、Strict replay、扰动扩增或批量生产，未commit/push

## 1. 结论

五个任务都有历史成功轨迹，但目前不能直接一起进入扰动扩增。

| 任务 | 分级 | 结论 |
|---|---|---|
| Lift | **A** | 找到两条成功、可重初始化、带真实712D触觉且有历史Strict通过记录的模板 |
| PickPlace | **B** | 历史轨迹成功，P31当前入口9/9成功；源轨迹没有触觉，需要重新执行采集 |
| Stack | **C** | 历史轨迹成功，P31当前入口9/9成功；但触觉为`[T,0]`，第二物体完整状态没有进入统一源合同 |
| Push | **A** | 历史轨迹成功、带真实712D触觉；P31中Tomato与Tape共6/6成功 |
| NutAssembly | **C** | 历史轨迹带712D并标记成功，但P31按当前入口重执行0/9，不能直接作为扩增模板 |

因此，P32-A的状态是：**可以进入P32-B的单条触觉合同验证，但不能直接进入五任务批量扰动扩增。**

这里的A/B/C只描述模板完整性与当前可执行性，不等同于统一Strict结果。当前只有Lift有明确的历史`strict_success=true`证据；其他四个任务只有各自的任务成功判据，还没有统一Strict replay合同。

## 2. 审计范围和证据口径

本轮实际读取了：

- P31的pilot计划、对象注册表、失败分析、在线结果与生产代码；
- 五任务历史`summary.json`、候选`manifest.json`及`episode.npz`；
- 当前`DemonstrationEpisode`合同、五任务执行入口和触觉启用路径；
- Lift历史Strict验证结果。

没有在本轮重新推进仿真。报告中的“历史Strict通过”来自已有产物；“当前可执行”来自P31已经完成的在线执行；没有证据的项目明确记为未验证。

源轨迹的状态合同不是统一39D。Lift、PickPlace、Push和Nut的`qpos/qvel`为26D/25D，Stack为33D/31D；五任务动作均为13D。39D state只在P31导出阶段由环境可观测状态构造。

历史`DemonstrationEpisode`在`env.step(action)`后同时记录state和action，因此同一行不是pre-action配对。P31导出使用`observation[t-1] ↔ action[t]`修正因果关系；P32后续新数据仍应沿用这一处理，不能直接把源NPZ同一行当成监督对。

## 3. 推荐模板清单

完整文件哈希、shape和字段证据见`template_inventory.json`。以下列出建议使用的10条候选。

### 3.1 Lift

| 模板 | 物体 | 帧数 | 触觉 | 成功/Strict | 用途 |
|---|---|---:|---|---|---|
| `lift_strict_sugar_p00` | YCB Sugar Box | 447 | `[447,712]` | success；历史Strict通过 | P32-B首选、后续扩增首选 |
| `lift_strict_tuna_p01` | YCB Tuna Fish Can | 447 | `[447,712]` | success；历史Strict通过 | 第二种几何模板 |

Sugar模板保存了候选抓取、物体初态、执行配置、源manifest、扰动量和完整触觉；Strict结果为`FINAL_VERIFIED`，尾段接触与抓持比例均为1.0。Tuna模板同样通过历史Strict，但历史3×5实验中Tuna只有1条通过，因此扰动范围应从现有`±5 mm`量级开始，不应直接放大。

P31的Lift 0/9不是Lift任务没有成功模板，而是P31选择了另一批Top100源，并用新seed重新求解时全部在pregrasp IK阶段失败。P32-B应优先从这两条已验证且有触觉的Lift模板开始。

### 3.2 PickPlace

| 模板 | 物体 | 帧数 | 触觉 | 成功证据 | 用途 |
|---|---|---:|---|---|---|
| `pick_place_tomato` | Tomato Soup Can | 650 | 缺失 | 历史success；P31 PickPlace 9/9 | P32-B重新执行并采触觉 |
| `pick_place_ring` | Stacking Ring | 641 | 缺失 | 历史success；P31 PickPlace 9/9 | P32-B重新执行并采触觉 |

两条模板都记录了物体初态、抓取姿态、放置目标和transfer config，能够通过现有入口重新执行。阻塞项是源`execution_config.enable_tactile_sensors=false`，而P31的PickPlace分支沿用该配置，因此环境没有生成712D触觉。

修复位置已经明确：P32-B需要在PickPlace新执行中显式启用触觉，并让`source/grasping/task_transfer.py`创建的环境按同一712D合同记录。不能从Push/Nut轨迹复制触觉，也不能事后补零。

### 3.3 Stack

| 模板 | 上层物体 | 帧数 | 触觉 | 成功证据 | 当前问题 |
|---|---|---:|---|---|---|
| `stack_ring` | Stacking Ring | 376 | `[376,0]` | 历史success；P31 Stack 9/9 | 第二物体完整状态和712D缺失 |
| `stack_sink` | Dollhouse Sink | 380 | `[380,0]` | 历史success；P31 Stack 9/9 | 同上 |

Stack的task config保存了支撑物中心、高度和尺寸，因此现有factory可以重新创建任务；但源NPZ只把上层物体作为`object_position/quaternion`记录，第二物体没有作为逐帧对象状态进入统一合同。这不满足P32要求的“双物体初态、目标和可复现状态”完整性，所以本轮正式分为C，而不是仅按“能跑”分为B。

此外，历史Stack候选矩阵曾触发当前正交性检查。P31通过绕开不必要的旧candidate加载完成兼容执行，但这不是统一Strict证明。P32-B需要新执行一条：同时保存两物体状态、真实712D触觉和当前任务验证结果，之后才能把Stack升级为A/B并进入扰动。

### 3.4 Push

| 模板 | 物体 | 帧数 | 触觉 | 成功证据 | 用途 |
|---|---|---:|---|---|---|
| `push_tomato` | Tomato Soup Can | 1421 | `[1421,712]` | 历史success；P31当前重执行成功 | 扩增首选 |
| `push_tape` | Purple Tape | 1429 | `[1429,712]` | 历史success；P31当前重执行成功 | 第二种几何模板 |

两条模板记录了固定物体初态、推送方向、接触高度、目标位置、四指接触统计和712D patch metadata。P31中Tomato与Tape的6次执行全部成功；Ring的3次执行全部失败，因此本轮没有把Ring列入首批Push模板。

Push仍缺统一Strict replay结果。后续正式样本应在原任务成功判据之外生成统一验收记录，但不需要先修改现有成功阈值。

### 3.5 NutAssembly

| 模板 | 条件 | 帧数 | 触觉 | 历史结果 | 当前结果 |
|---|---|---:|---|---|---|
| `nut_variant_000` | procedural variant 000 | 755 | `[755,712]` | success | P31重执行0/3 |
| `nut_variant_001` | procedural variant 001 | 745 | `[745,712]` | success | P31重执行0/3 |

历史模板包含Bolt轨迹、Nut固定位置、variant参数、transfer config和712D触觉。但P31使用当前入口、触觉开启且不修改成功判据重新执行时，variant 000–002共0/9，失败原因都是Bolt没有稳定插入固定Nut。

因此这两条只能作为诊断模板，不能直接进入扰动扩增。P32-B必须先在**零扰动、原历史条件**下恢复至少一条当前成功Episode；如果原条件都不能复现，继续增加位置或角度扰动只会掩盖版本漂移或状态合同问题。

程序化100个variant共用同一资产族Hash，不能按100个独立物体计算。

## 4. 初态、目标与可扰动字段

| 任务 | 已保存的关键字段 | 建议首轮扰动 | 主要风险 |
|---|---|---|---|
| Lift | 物体初始pose、候选手位姿、pregrasp、执行配置 | XY、Yaw、抓取位置、接近方向 | IK可达域窄；Tuna历史通过率低 |
| PickPlace | 物体初始pose、抓取lineage、放置目标、transfer config | 初态、抓取姿态、放置目标 | 新执行必须打开触觉；不能随机逐元素配对 |
| Stack | 支撑中心/高度、上层目标、transfer config | 两物体位置、堆叠姿态 | 第二物体状态未进入统一合同；旧candidate兼容性 |
| Push | 固定初态、目标、方向、接触高度、四指触觉判据 | 初态、推动方向、接触位置 | Ring条件当前失败；方向/高度联动 |
| NutAssembly | variant、Bolt初态、Nut位置、插入参数 | Bolt位置、Yaw、对齐偏差 | 当前零扰动复现失败，暂不允许扩增 |

后续扰动必须改变任务初始条件后重新求解并完整物理执行，不能直接修改历史NPZ中的坐标。

## 5. 712D触觉缺口

| 任务 | 当前选定模板 | P32-B动作 |
|---|---|---|
| Lift | 已有真实712D | 用Strict模板重新执行，验证P31统一导出仍为712D |
| PickPlace | 无tactile键 | 新执行显式启用传感器并保存`float32 [T,712]` |
| Stack | `tactile=[T,0]` | 新执行启用传感器，并同时补齐第二物体状态 |
| Push | 已有真实712D | 保持现有传感器配置，复核patch metadata和时序 |
| NutAssembly | 已有真实712D | 先恢复当前成功，再验证触觉与对象状态同步 |

统一验收不能只看shape。每条新Episode至少要检查：finite、非全零、712D、与state/action同长度、严格单调时间戳、patch metadata一致、每帧来自本次执行。

## 6. Strict与成功证明的边界

- Lift：两条推荐模板都有历史`strict_success=true`，是当前证据最完整的任务。
- PickPlace、Stack、Push、NutAssembly：代码中有任务专用成功判据和`task_verify`，但没有与Lift相同的统一Strict replay产物。
- P31提供的是当前执行证据：PickPlace 9/9、Stack 9/9、Push 6/9、NutAssembly 0/9；它不能自动替代统一Strict。
- 本轮没有重新运行Strict，因此不能声称这些模板在2026-11-03环境中再次通过。

## 7. 第一批Pilot建议

### 立即进入P32-B的模板

1. Lift：`lift_strict_sugar_p00`、`lift_strict_tuna_p01`；
2. PickPlace：`pick_place_tomato`、`pick_place_ring`；
3. Push：`push_tomato`、`push_tape`。

目标不是扩增，而是每个任务先重新执行一条，确认统一Episode中确实出现新采集的`[T,712] float32`触觉。

### 修复后再进入的模板

1. Stack：`stack_ring`、`stack_sink`；先补齐第二物体状态和712D；
2. NutAssembly：`nut_variant_000`、`nut_variant_001`；先在零扰动条件恢复当前成功。

只有五任务各有至少一条当前执行成功、712D完整、对象状态完整的Episode后，才进入P32-C约50条扰动候选。当前不应直接启动这50条。

## 8. 最终回答

1. **五任务是否都有历史成功模板？** 有，但完整性不同。
2. **哪些模板已有真实712D？** 选定的Lift、Push、Nut模板有；PickPlace没有；Stack是`[T,0]`。
3. **哪些有明确Strict证明？** 只有两条Lift推荐模板有历史Strict通过记录。
4. **哪些能够按当前入口重新执行？** P31证明PickPlace和Stack稳定执行，Push的Tomato/Tape稳定执行；Nut当前重执行失败；Lift应改用本轮找到的Strict模板重新验证。
5. **能否立即开始五任务扰动扩增？** 不能。先完成P32-B单条五任务712D验证，并修复Stack状态合同和Nut当前复现。
6. **首批模板是什么？** Lift Sugar/Tuna、PickPlace Tomato/Ring、Push Tomato/Tape；Stack Ring/Sink和Nut 000/001作为修复后的候选池。

P32-A到此停止。未启动P32-B、P32-C或正式数据生产。
