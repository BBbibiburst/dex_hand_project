# P32-B：同步记录与成功模板恢复进展

日期：2026-11-03。结果目录：`outputs/five_task_p32_b_2026-11-03/`。

## 当前结果

| 开发用例 | 任务成功 | 控制步 | 物理秒 | 712D实际触觉非零比例 | 对象状态 | 在线RGB |
|---|---|---:|---:|---:|---|---|
| lift_sugar_rgb_00 | 是 | 447 | 22.35 | 0.08405 | 操作物 | 447帧，解码/PTS/尺寸通过 |
| pick_tomato_rgb_00 | 是 | 638 | 31.90 | 0.15296 | 操作物+目标site | 638帧，解码及PTS通过 |
| stack_ring_rgb_01 | 是 | 376 | 18.80 | 0.18263 | cubeA+cubeB | 376帧，解码通过，另行复核PTS通过 |
| push_tomato_rgb_00 | 是 | 605 | 30.25 | 0.00495 | 操作物 | 605帧，解码/PTS/尺寸通过 |
| nut_original_handle_00 | 否 | 941 | 47.05 | 0.05559 | Bolt+固定Nut | 未运行 |
| nut_handle_lower_00 | 否 | 941 | 47.05 | 0.05229 | Bolt+固定Nut | 未运行 |
| nut_retain_lower_rgb_00 | **是** | 599 | 29.95 | 0.12718 | Bolt+固定Nut | 599帧，解码/PTS/尺寸通过 |

以上用例用于代码验证，可能重复历史任务条件，不累计为正式唯一数据小时。五任务当前已有成功执行、712D和在线RGB记录；其余四任务的独立回放、任务响应与综合验收尚未完成，没有进入扰动批量扩增。

新生成`lift_sugar_rgb_00`另外执行现有`strict_replay_manifest(use_cache=False)`，未改FINAL设置，结果为`FINAL_VERIFIED`：final lift 0.06089m，尾部接触/抓持比例1.0，机器人桌面接触0。完整结果保存在`lift_sugar_strict.json`。该Strict工具只针对Lift，不能用它证明其他四任务已通过统一Strict。

## 已实现代码

- `source/data/production_recorder.py`：动作执行前采集39D状态、实际712D传感器读数、任务对象pose和时间戳；保存动作执行后的任务结果及实际位置控制命令。
- `source/data/production_video.py`：原生1920×1080@20Hz，x264 CRF23 medium，8帧有界阻塞队列；编码失败和超时向主线程传播；完整解码并检查帧数、PTS、分辨率。
- `apps/run_p32_online_contract.py`：单模板有界执行，独立输出，保存源记录、结果、传感器metadata与哈希。每次通过外层`timeout 120/180`限制墙钟。
- `apps/summarize_p32_b.py`：从实际NPZ和视频重新核验，保留失败用例，生成summary。

实验入口用进程内临时适配连接既有任务执行器，必须作为单任务子进程调用。它还不是最终长期生产入口，不应直接在同一Python进程用多线程并发。

## 数据合同

新记录合同为`five-task-online-v2`。`state`是执行前39D位置/速度/命令；`position_action`是实际施加的arm7+hand6位置命令；`ik_action`保留原13D笛卡尔IK指令。两种13D动作语义不同，不能混用。

开发源文件仍保留旧字段以兼容任务工具；新入口另外导出`modalities.npz`，其中`action`采用位置命令、`tactile`采用执行前传感器值。该导出在本轮开发中加入，较早用例尚无此文件，不能声称所有早期用例已具备最终schema。

视频帧取自对应动作执行前的同一MuJoCo状态，仅将任务记录器接受的帧送入编码器。规划器内部试探步骤的画面不写入正式时间序列。视频PTS使用相对时间`frame_index/20`，模态timestamp保留实际仿真时间，二者通过首帧时间偏移对应。末步物理时长由`next_timestamp[-1]`计算，避免少算最后一个控制间隔。

所有任务对象从实际MuJoCo body读取。PickPlace的放置目标是模型site，Nut的固定Nut是模型body；后续正式metadata还需将目标坐标系与实体物体身份明确分类。新记录增加`pre_qpos/pre_qvel`供后续严格回放验证。

## 修复与失败记录

1. PickPlace旧默认会把历史Lift数组直接复制到输出。P32独立入口关闭该复用分支，保留重新执行的前缀和新采触觉；未改P31入口。
2. PickPlace前缀通过`step_physics`执行低层命令，第一版适配器仅覆盖`step`而失败。已补齐两条路径，失败产物`pick_tomato_00/result.json`保留。
3. 首次在线RGB尝试因临时的无状态传感器限制而停止，保留`stack_ring_rgb_00/result.json`。实际默认传感器有滤波状态，现改为同一时间/原始读数只处理一次的缓存，避免额外观测推进处理器。
4. 修正适配器的`elapsed_steps`转发，避免低层重执行把计数写到外层适配器而未更新实际环境。
5. Nut旧v21成功产物与当前v42/human-scale-v2几何不兼容，`tools/grasping/batch_nut_transfer.py`已有明确说明。P31又将已经变换的Nut candidate作为handle输入。P32改用原始成功Lift handle，保持当前任务代码、几何和判据，但941步执行后仍未稳定插入。不能仅靠修正模板来源宣布恢复成功。

### Nut抓持失效对照

`nut_stage_diagnosis.json`表明原始handle执行在HOLD阶段仍有五指接触，但LIFT结束接触为0、Bolt倾斜约95°。失败已发生在插入前。

对照一只将抓取目标降低15mm，使HOLD末端倾角由约16°下降到5.2°，但自适应夹持器随后把四指和拇指命令均降低约0.002m，LIFT仍丢失接触。对照二保留相同低抓取目标，同时保留HOLD的抓持命令，不调用自适应夹持选择，任务成功。LIFT全程保持物体接触，最终水平误差约1.75mm、倾角约0.007°，最后100个验证帧有83个原任务成功标记。

这一单条件对照支持先修正夹持策略，而不是改变装配几何或成功阈值。当前`--nut-grasp-offset-z -0.015 --nut-grip-policy retain`只是独立P32执行器参数；尚未证明多个初态或seed稳定，也未改P31入口。

## 实际执行命令

Python环境为`/home/zmy/miniconda3/envs/mujoco/bin/python`，设置`MUJOCO_GL=egl PYTHONPATH=.`。

```sh
timeout 180 /home/zmy/miniconda3/envs/mujoco/bin/python apps/run_p32_online_contract.py --task stack --manifest outputs/stack_task_valid_v24/gso_STACKING_RING/best_trajectory/manifest.json --seed 0 --rgb --output outputs/five_task_p32_b_2026-11-03/stack_ring_rgb_01
timeout 120 /home/zmy/miniconda3/envs/mujoco/bin/python apps/run_p32_online_contract.py --task lift --manifest outputs/dp_2026-10-11/verified_lift_strict_smoke_v2/ycb_004_sugar_box/p00/manifest.json --seed 7011 --output outputs/five_task_p32_b_2026-11-03/lift_sugar_00
timeout 180 /home/zmy/miniconda3/envs/mujoco/bin/python apps/run_p32_online_contract.py --task pick_place --manifest outputs/pick_place_top100_final/ycb_005_tomato_soup_can/best_trajectory/manifest.json --seed 0 --rgb --output outputs/five_task_p32_b_2026-11-03/pick_tomato_rgb_00
timeout 120 /home/zmy/miniconda3/envs/mujoco/bin/python apps/run_p32_online_contract.py --task nut_assembly --manifest outputs/nut_assembly_top100_final/variant_000/best_trajectory/manifest.json --handle-manifest outputs/dex_hand_top100_v2/grasp/ycb_005_tomato_soup_can/seed_0000/manifest.json --seed 0 --output outputs/five_task_p32_b_2026-11-03/nut_original_handle_00
timeout 120 /home/zmy/miniconda3/envs/mujoco/bin/python apps/run_p32_online_contract.py --task push --manifest outputs/push_top100_v30/ycb_005_tomato_soup_can/best_trajectory/manifest.json --seed 0 --output outputs/five_task_p32_b_2026-11-03/push_tomato_00
```

输出路径已存在时入口拒绝覆盖。以上命令记录已执行用例，不可原样覆盖重跑；必要重测应使用新目录。

## 验证与剩余工作

记录与视频定向测试8 passed。加入队列与配置测试后共20 passed，相关Ruff通过。测试覆盖pre-action采集、传感器处理缓存、20Hz连续性、非法触觉/pose/finite拒绝、真实编码解码/PTS，以及编码进程被杀后的失败传播。

## 持久任务队列开发

新增`source/data/production_queue.py`，使用SQLite事务、WAL和FULL同步。已实现不可变任务定义、互斥领取、租约与心跳、过期恢复、有限重试和隔离、VALIDATING门槛、lineage/content双Hash去重、成功/失败小时分账，以及五任务小时数与独立资产数共同完成判定。

故障测试使用临时测试数据库：验证并发领取不重复、两个worker同时登记相同轨迹只计一次、旧租约worker无法提交、重开数据库不丢已登记计数。模拟1000小时的单资产测试明确不能通过100资产门槛；这些人工测试值不属于真实生产数据。

`configs/five_task_production.json`默认五任务各200小时、至少100独立资产，失败轨迹不计目标小时，最多2worker并保留20%磁盘。开发CLI `apps/five_task_production.py`支持plan/dry-run/status/report，当前dry-run返回没有生产队列、production_ready=false，不执行仿真。

队列模块尚未与仿真子进程、Episode文件事务及启动时文件对账整合，不能据模块测试宣称长期恢复闭环已完成。

本轮`/mnt/f`实际仍落在约1TB的WSL根分区，因此开发测试存放项目目录。未启动F盘正式生产；长期入口仍需卷身份校验。

剩余工作包括其余四任务独立回放与任务响应验收、Nut跨条件稳定性、schema原子写入和正式登记、扰动采样器、持久调度与文件恢复整合、百物体兼容覆盖、用户CLI与运行手册。长期目标保持进行中。
