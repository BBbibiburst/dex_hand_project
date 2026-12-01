# 五类任务源码审计

项目 /home/zmy/dex_hand_project，HEAD 27e6a13fef85b190900300c0c648341fa5609ac8。本机Python 3.10.20，/home/zmy/miniconda3/envs/mujoco/bin/python，MuJoCo 3.10.0。环境包见ENVIRONMENT.json，未提交文件见WORKTREE_STATUS.txt。

## 统一调用链

注册：source/envs/core/registry.py:38–40（make_task）加载builtins；五个任务分别有场景对象、reset和成功判据。环境工厂：source/envs/manipulation/factory.py:12–21（make_manipulation_env）→rl_env.make_env/RobotGymEnv。模型装配：source/robots/builder.py:132–212（build_robot_spec）；机械臂描述source/robots/arms/rm75b.py:10–28，手部source/robots/hands/dex_hand.py:16–35，分别加载assets/robots/rm75b/rm75b.xml与assets/grippers/dex_hand/dex_hand.xml。配置默认configs/robot_profiles/rm75b_dex_hand.json，具体执行器以各函数显式覆盖的ik、任务初态、步数和触觉选项为准。

在线入口：apps/run_p32_online_contract.py:42–237（run）→环境/记录器包装→apps.produce_five_task_dataset._execute_task→对应execute_*→make_*_env→env.reset→分段IK/手部命令→env.step/evaluate→episode.save与modalities。该入口名称保留历史编号，但当前执行实现取当前工作区，不是旧二进制。没有通用按钮式任务选择界面；命令行--task负责选择。

## 抓取抬升

环境从物体目录解析一个网格，默认UniformTablePlacementSampler按参考桌中心(0.55,0,0.5)采样。通用区域x[-0.06,0.02]、y[-0.05,0.05]，姿态由采样器决定。在线入口读取reference.metadata初态并用FixedTablePlacementSampler覆盖。execute_grasp顺序为settle、transit、pregrasp、approach、close、hold、lift、verify。默认目标抬升0.065m，环境门槛0.04m，两者不同。

任务实现：source/envs/manipulation/lift.py:16–53（LiftTask）。具体判据及操作命令见配套两个报告。
## 抓取搬放

BinsArena使用桌面颜色site标源/目标区，非实体围墙。默认目标(0.46,0.20)。execute_pick_place_transfer接收成功Lift的候选及初态，分段运输、下降、释放和撤退。在线入口强制reuse_verified_lift_terminal_state=False，并对部分历史PPO轨迹清空source_episode以重新求解；其他保存源轨迹分支仍需按task_transfer.py:346–447判断是状态恢复还是逐控制执行。完整行为不能只看环境默认。

任务实现：source/envs/manipulation/pick_place.py:25–99（PickPlaceTask）。具体判据及操作命令见配套两个报告。
## 堆叠

支持两个目录物体，或被堆叠网格+标准支撑；后者为固定于世界的盒体，默认高0.07m、中心(0.46,0.18)、半宽0.05m。execute_stack_transfer从Lift末段恢复机器人和上物体qpos/qvel/ctrl，再执行堆放后缀。当前继承的已抬起初态应在验收测试准备中公开，完整桌面抓取需要最小执行连接工具。

任务实现：source/envs/manipulation/stack.py:27–252（StackTask）。具体判据及操作命令见配套两个报告。
## 推动

PushTask可随机目标或固定物体位置、姿态、目标。execute_push_transfer按源manifest初态固定物体，并由distance与direction_degrees计算目标；默认0.12m和270度，实际历史配置可覆盖。利用手部几何计算四指姿态，直指推物、拇指避开平面，位置伺服推进及触觉/接触检查。源码：push_transfer.py:281–345、389–536。

任务实现：source/envs/manipulation/push.py:26–192（PushTask）。具体判据及操作命令见配套两个报告。
## 插销装配

同一类有两个任务语义：无variant为自由螺母套固定柱，设置variant_index为固定孔座与自由插销。验收候选命令明确走后者。FreeBoltSpec有自由关节，FixedNutArena以静态几何建孔座。孔座中心(0.50,0.08)，高0.05m，导向高0.022m、扩大0.007m。当前100变体由10截面×10尺寸族构成：孔外接半径17–21mm，名义径向差2.5/2.75mm，三/五/六/七边形额外2mm。多边形真实法向间隙=名义径向差×cos(pi/n)，不能把clearance字段直接当所有面的法向间隙。execute_nut_transfer将源把手抓取转成插销构型，初始位置(0.54,-0.04,0.5+bottom_offset+0.002)、单位四元数。持握插入结束，不释放、不旋拧螺纹。宽间隙旧版100成功记录不能认证当前小间隙版本。

任务实现：source/envs/manipulation/nut_assembly.py:25–188（NutAssemblyTask）。具体判据及操作命令见配套两个报告。

## 当前源码与历史版本

当前执行器版本：Lift由ExecutionConfig组织；搬放pick-place-transfer-v3，堆叠stack-transfer-v24，推动four-finger-tactile-push-v32，装配guided-mating-shaft-transfer-v42-human-scale。旧批量可能缓存、更宽间隙、旧碰撞模型。版本信息来自各执行器常量，历史来自HISTORICAL_BATCH_RECOUNT.json。当前注册表只证明A，构造器存在是B的静态依据，当前物理初始化和执行尚待现场预演；历史成功是E，正式验收F仍需统一判据与当场证据。

## 关键源码摘录

### source/envs/manipulation/factory.py:12–51

```python
  12 def make_manipulation_env(
  13     task_name: str,
  14     *,
  15     task_config: Mapping[str, Any] | None = None,
  16     **env_kwargs: Any,
  17 ):
  18     """Create an environment for a registered manipulation task."""
  19     task = make_task(task_name, **dict(task_config or {}))
  20     env_kwargs.setdefault("add_default_scene", False)
  21     return make_env(task=task, **env_kwargs)
  22 
  23 
  24 def make_lift_env(
  25     *,
  26     task_config: Mapping[str, Any] | None = None,
  27     **env_kwargs: Any,
  28 ):
  29     """Create the built-in lift environment."""
  30     return make_manipulation_env("lift", task_config=task_config, **env_kwargs)
  31 
  32 
  33 def make_stack_env(
  34     *,
  35     task_config: Mapping[str, Any] | None = None,
  36     **env_kwargs: Any,
  37 ):
  38     """Create the built-in stack environment."""
  39     return make_manipulation_env("stack", task_config=task_config, **env_kwargs)
  40 
  41 
  42 def make_pick_place_env(*, task_config=None, **env_kwargs):
  43     return make_manipulation_env("pick_place", task_config=task_config, **env_kwargs)
  44 
  45 
  46 def make_nut_assembly_env(*, task_config=None, **env_kwargs):
  47     return make_manipulation_env("nut_assembly", task_config=task_config, **env_kwargs)
  48 
  49 
  50 def make_push_env(*, task_config=None, **env_kwargs):
  51     return make_manipulation_env("push", task_config=task_config, **env_kwargs)
```

### apps/run_p32_online_contract.py:240–256

```python
 240 def main():
 241     parser = argparse.ArgumentParser(description=__doc__)
 242     parser.add_argument("--task", choices=("lift", "pick_place", "stack", "push", "nut_assembly"), required=True)
 243     parser.add_argument("--manifest", type=Path, required=True)
 244     parser.add_argument("--seed", type=int, required=True)
 245     parser.add_argument("--output", type=Path, required=True)
 246     parser.add_argument("--rgb", action="store_true", help="Capture native 1080p20 during execution")
 247     parser.add_argument("--handle-manifest", type=Path)
 248     parser.add_argument("--nut-grasp-offset-z", type=float, default=0.)
 249     parser.add_argument("--nut-grip-policy", choices=("adaptive", "retain"), default="adaptive")
 250     parser.add_argument("--conditions", type=Path, help="JSON task-specific initial/goal perturbation")
 251     parser.add_argument('--lift-source-manifest', type=Path)
 252     args = parser.parse_args()
 253     print(json.dumps(run(args.task, args.manifest, args.seed, args.output, args.rgb,
 254                          args.handle_manifest, args.nut_grasp_offset_z, args.nut_grip_policy,
 255                          json.loads(args.conditions.read_text()) if args.conditions else None,
 256                          args.lift_source_manifest), indent=2))
```

### source/grasping/stack_transfer.py:273–296

```python
 273 def _restore_lift_terminal_into_stack(
 274     env, source: DemonstrationEpisode, *, frame_rank: int = 0
 275 ) -> int:
 276     """Restore a stable lifted frame while preserving the Stack support state."""
 277 
 278     bindings = env.task._require_bindings()
 279     cube_a = bindings.objects["cubeA"]
 280     frame = _best_lift_transfer_frame(source, frame_rank)
 281     source_qpos = np.asarray(source.arrays["qpos"][frame], dtype=np.float64)
 282     source_qvel = np.asarray(source.arrays["qvel"][frame], dtype=np.float64)
 283     source_ctrl = np.asarray(source.arrays["ctrl"][frame], dtype=np.float64)
 284     robot_nq = int(cube_a.qpos_adr)
 285     robot_nv = int(cube_a.qvel_adr)
 286     if source_qpos.shape != (robot_nq + 7,) or source_qvel.shape != (robot_nv + 6,):
 287         raise ValueError("Lift source is incompatible with the Stack robot layout.")
 288     if source_ctrl.shape != env.data.ctrl.shape:
 289         raise ValueError("Lift source has an incompatible actuator layout.")
 290     env.data.qpos[:robot_nq] = source_qpos[:robot_nq]
 291     env.data.qvel[:robot_nv] = source_qvel[:robot_nv]
 292     env.data.qpos[cube_a.qpos_adr : cube_a.qpos_adr + 7] = source_qpos[-7:]
 293     env.data.qvel[cube_a.qvel_adr : cube_a.qvel_adr + 6] = source_qvel[-6:]
 294     env.data.ctrl[:] = source_ctrl
 295     mujoco.mj_forward(env.model, env.data)
 296     return frame
```

### source/grasping/nut_transfer.py:435–472

```python
 435         # NutAssembly is a held-tool task: the underactuated hand must keep
 436         # grasping the bolt while it is seated.  Releasing and withdrawing is
 437         # a different task and can pull a correctly inserted bolt back out.
 438         current_ee = env.data.site_xpos[arm.site_id].astype(np.float64).copy()
 439         if not ended:
 440             ended, errors["seat_verify"] = _servo_grasped_object(
 441                 env,
 442                 recorder,
 443                 stage="task_verify",
 444                 desired_object_position=desired_insert,
 445                 quaternion=grasp_quaternion,
 446                 hand=grip_hand,
 447                 total_steps=transfer.verify_steps,
 448                 corrections=max(transfer.servo_corrections, 6),
 449                 tolerance=0.003,
 450                 object_name="assembly_bolt",
 451             )
 452             current_ee = env.data.site_xpos[arm.site_id].astype(np.float64).copy()
 453         if not ended:
 454             _, _, ended = _run_pose_segment(
 455                 env,
 456                 recorder,
 457                 stage="task_verify",
 458                 target_position=current_ee,
 459                 target_quaternion=grasp_quaternion,
 460                 start_hand=grip_hand,
 461                 target_hand=grip_hand,
 462                 steps=transfer.verify_steps,
 463                 smooth=True,
 464             )
 465         arrays = recorder.arrays()
 466         verify = arrays["task_success"][arrays["stage"] == STAGE_CODES["task_verify"]]
 467         # ``NutAssemblyTask`` only becomes true after 20 consecutive frames
 468         # satisfy insertion, alignment and low-velocity constraints.  The
 469         # final true sample therefore already proves the required dwell; an
 470         # additional 80%-of-window threshold would count the task's own
 471         # warm-up frames twice and reject valid stable insertions.
 472         success = bool(len(verify) and verify[-1])
```

### source/envs/rl_env.py:180–224

```python
 180     def reset(
 181         self,
 182         *,
 183         seed: Optional[int] = None,
 184         options: Optional[dict] = None,
 185     ) -> Tuple[Observation, Dict[str, Any]]:
 186         super().reset(seed=seed)
 187         self.elapsed_steps = 0
 188         self.data.qpos[:] = self._initial_qpos
 189         self.data.qvel[:] = self._initial_qvel
 190         self.data.ctrl[:] = 0.0
 191         self._reset_simulation_stats()
 192 
 193         info: Dict[str, Any] = {}
 194         info.update(
 195             self.controller.reset(self.model, self.data, rng=self.np_random, options=options)
 196         )
 197         info.update(
 198             self.tactile_sensor.reset(self.model, self.data, rng=self.np_random, options=options)
 199         )
 200         info.update(self.task.reset(self.model, self.data, rng=self.np_random, options=options))
 201 
 202         mujoco.mj_forward(self.model, self.data)
 203         if self.render_mode == "human":
 204             self.render()
 205         return self._get_observation(), info
 206 
 207     def step(self, action: Any) -> Tuple[Observation, float, bool, bool, Dict[str, Any]]:
 208         info: Dict[str, Any] = {}
 209         info.update(self.controller.apply_action(self.model, self.data, action))
 210         self.step_physics(self.physics_steps_per_control, control_updates=1)
 211 
 212         self.elapsed_steps += 1
 213         obs = self._get_observation()
 214         task_result = self.task.evaluate(obs, np.asarray(action), self.model, self.data)
 215         reward = task_result.reward
 216         terminated = task_result.terminated
 217         truncated = self.elapsed_steps >= self.config.episode_length
 218 
 219         info.update(task_result.info)
 220         info["task_success"] = task_result.success
 221         info.update(self._get_info(obs))
 222         if self.render_mode == "human":
 223             self.render()
 224         return obs, float(reward), bool(terminated), bool(truncated), info
```

## 搬放候选的实际前缀分支补充

本指南Tomato候选的源manifest（outputs/dex_hand_top100_v2/grasp/ycb_005_tomato_soup_can/seed_0000/seed_0002/manifest.json）没有metadata.ppo_source_manifest。因此run_p32_online_contract.py:125–139不会因PPO来源清空source_episode；execute_pick_place_transfer走task_transfer.py:346–414的源控制执行路径。该路径可能先恢复源settle末帧（受replay_lift_from_reset控制），随后按原ctrl逐步推进物理，并重新evaluate目标任务。它不同于直接逐帧覆盖qpos的viewer，也不同于全程重新求解抓取。验收前应固定并公开transfer_config.replay_lift_from_reset及其初始化合同。

本次终端默认PATH中没有python命令；以上指南明确先激活mujoco环境。实际静态审计和帮助命令使用ENVIRONMENT.json中记录的绝对Python路径。
