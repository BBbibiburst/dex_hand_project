# 五类任务成功判据及源码依据

环境成功、执行器最终成功、数据合同通过和正式验收通过分别登记。所有位置与接触判据采用MuJoCo内部真值。

|任务|函数及源码|环境核心条件|执行器最终条件|
|---|---|---|---|
|抓取抬升|LiftTask.check_success，source/envs/manipulation/lift.py:51–53|物体质心高度严格大于桌面高度+该物体bottom_offset+0.04m。无接触、速度、持续时间约束。|execute_grasp，executor.py:701–706：verify非空、末帧成功且成功帧比例≥0.8。可选reject_unopposed_hold会提前拒收无拇指对向接触；不是环境Lift必选条件。|
|抓取搬放|PickPlaceTask._in_target/check_success，source/envs/manipulation/pick_place.py:63–82|目标中心默认(0.46,0.20)，abs(dx)<0.1476m、abs(dy)<0.082m，table_top_z<z<table_top_z+0.18m；末端距物体>0.05m（或无末端绑定）。无速度与连续稳定检查。|execute_pick_place_transfer，task_transfer.py:742–745：task_verify非空、末帧真、成功比例≥0.8。释放以末端距离代理，不能据此断言全部手指脱离接触。|
|堆叠|StackTask.check_success/_stable_platform_contact，source/envs/manipulation/stack.py:196–237|上物体不接触机器人；位于支撑范围；质心z≥support_top+0.004m；两物体接触、不接触桌面；线速≤0.04m/s、角速≤0.5rad/s；连续25次evaluate。标准固定支撑范围每轴半宽减0.004m，其他支撑用水平半径。|execute_stack_transfer，stack_transfer.py:564–572：运输期间无支撑接触；verify非空、末帧真且均值≥0.8。初始状态从已有Lift末段恢复（273–296、349–356），不是从桌面新抓取。|
|推动|PushTask.check_success，source/envs/manipulation/push.py:144–154|XY距离≤success_radius默认0.055m；z≤table_top_z+bottom_offset+0.025m；XY线速≤0.08m/s；连续5次evaluate。未另设最小净位移门槛。|execute_push_transfer，push_transfer.py:549–579：末帧成功、末最多20个verify样本全成功，四指接触帧≥3、拇指接触为0、手桌接触为0；四指接触与触觉≥1e-6同时满足的帧≥3（默认配置）。|
|插销装配|NutAssemblyTask.check_success，source/envs/manipulation/nut_assembly.py:117–171|程序化variant：shaft_tip=z-bottom_offset；depth=socket_top-shaft_tip≥0.038m；tip≥table_top_z+0.002m；肩部底高度在[socket_top−0.007,socket_top+guide_height]；rotation[2,2]≥cos8°；横向≤max(0.0015,variant.clearance+0.0004)m；线速≤0.03m/s、角速≤0.4rad/s；连续20次evaluate。|execute_nut_transfer，nut_transfer.py:435–472：持握插入并持握核验，verify非空且末帧真；无释放撤手要求。未指定variant时为方/圆螺母套柱另一分支，横距<0.018m、z<table+0.10m、末端距>0.05m，不使用上述深度判据。|

环境调用：source/envs/manipulation/base.py:201–208 evaluate每次调用check_success并返回task_success；terminate_on_success默认False（29–55）。source/envs/rl_env.py:207–224每个控制步evaluate一次，elapsed_steps达到config.episode_length给truncated。连续计数以evaluate调用为单位，20Hz且仅每步调用一次时，25/5/20次分别对应1.25/0.25/1秒。额外调用evaluate会改变计数，不能把GUI刷新当成功采样。

失败分类：环境没有统一永久失败布尔；未满足条件时task_success=False。达到回合上限是truncated；策略提前结束、IK残差、接触不足和末段不成功由执行器failure_reason说明。result.json中的contract_passed只证明记录合同，success才是执行器任务结果。即使进程退出0，success仍可能False（apps/run_p32_online_contract.py:203–237）。

## lift判据原文

```python
  51     def check_success(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
  52         object_z = self._body_pos(model, data, "object")[2]
  53         return bool(object_z > self.table_top_z + self.objects[0].bottom_offset + 0.04)
```

## pick_place判据原文

```python
  63     def _target_center(self, _name: str = "object") -> np.ndarray:
  64         arena: BinsArena = self.arena  # type: ignore[assignment]
  65         return np.asarray((*arena.target_center, arena.table_top_z))
  66 
  67     def _in_target(self, pos: np.ndarray) -> bool:
  68         arena: BinsArena = self.arena  # type: ignore[assignment]
  69         center = self._target_center()
  70         return bool(
  71             abs(pos[0] - center[0]) < arena.bin_half_size[0] * 0.82
  72             and abs(pos[1] - center[1]) < arena.bin_half_size[1] * 0.82
  73             and arena.table_top_z < pos[2] < arena.table_top_z + 0.18
  74         )
  75 
  76     def check_success(self, model, data) -> bool:
  77         bindings = self._require_bindings()
  78         ee = None if bindings.ee_site_id is None else data.site_xpos[bindings.ee_site_id]
  79         pos = self._body_pos(model, data, "object")
  80         released = ee is None or np.linalg.norm(ee - pos) > 0.05
  81         self.object_in_target = self._in_target(pos) and released
  82         return self.object_in_target
```

## stack判据原文

```python
 196     def check_success(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
 197         candidate = not self._is_robot_touching_object(
 198             model, data, "cubeA"
 199         ) and self._stable_platform_contact(model, data)
 200         self._stack_stable_count = self._stack_stable_count + 1 if candidate else 0
 201         return self._stack_stable_count >= self.stable_steps
 202 
 203     def _stable_platform_contact(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
 204         """Recognise a physically stable placement in any object orientation."""
 205 
 206         cube_a_pos = self._body_pos(model, data, "cubeA")
 207         cube_b_pos = self._body_pos(model, data, "cubeB")
 208         support_top = cube_b_pos[2] + self.objects[1].bottom_offset
 209         if self.object_ids[1] == "standard_support":
 210             half_x, half_y, _ = self.objects[1].half_size
 211             inside_surface = (
 212                 abs(float(cube_a_pos[0] - cube_b_pos[0])) <= half_x - 0.004
 213                 and abs(float(cube_a_pos[1] - cube_b_pos[1])) <= half_y - 0.004
 214             )
 215         else:
 216             inside_surface = bool(
 217                 np.linalg.norm(cube_a_pos[:2] - cube_b_pos[:2]) <= self.objects[1].horizontal_radius
 218             )
 219         binding = self._require_bindings().objects["cubeA"]
 220         velocity = data.qvel[binding.qvel_adr : binding.qvel_adr + 6]
 221         slow = bool(np.linalg.norm(velocity[:3]) <= 0.04 and np.linalg.norm(velocity[3:]) <= 0.5)
 222         table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, self.arena.table_geom_name)
 223         touches_table = False
 224         if table_id >= 0:
 225             object_geoms = binding.geom_ids
 226             for index in range(data.ncon):
 227                 pair = {int(data.contact[index].geom1), int(data.contact[index].geom2)}
 228                 if table_id in pair and pair.intersection(object_geoms):
 229                     touches_table = True
 230                     break
 231         return bool(
 232             inside_surface
 233             and cube_a_pos[2] >= support_top + 0.004
 234             and self._objects_touching(data, "cubeA", "cubeB")
 235             and not touches_table
 236             and slow
 237         )
```

## push判据原文

```python
 144     def check_success(self, model, data) -> bool:
 145         binding = self._require_bindings().objects["object"]
 146         position = self._body_pos(model, data, "object")
 147         distance = float(np.linalg.norm(position[:2] - self.target_pos[:2]))
 148         planar_speed = float(np.linalg.norm(data.qvel[binding.qvel_adr : binding.qvel_adr + 2]))
 149         maximum_z = self.table_top_z + self.objects[0].bottom_offset + 0.025
 150         candidate = (
 151             distance <= self.success_radius and position[2] <= maximum_z and planar_speed <= 0.08
 152         )
 153         self._stable_count = self._stable_count + 1 if candidate else 0
 154         return self._stable_count >= self.stable_steps
```

## nut_assembly判据原文

```python
 117     def check_success(self, model, data):
 118         if self.variant is not None:
 119             binding = self._require_bindings().objects["assembly_bolt"]
 120             position = self._body_pos(model, data, "assembly_bolt")
 121             target = self._peg_center("assembly_bolt")
 122             rotation = data.xmat[binding.body_id].reshape(3, 3)
 123             vertical = float(rotation[2, 2]) >= float(np.cos(np.deg2rad(8.0)))
 124             horizontal = float(np.linalg.norm(position[:2] - target[:2]))
 125             shaft_tip = float(position[2] - self.objects[0].bottom_offset)
 126             arena: FixedNutArena = self.arena  # type: ignore[assignment]
 127             socket_top = self.table_top_z + 2.0 * arena.wall_half_height
 128             shoulder_bottom = float(
 129                 position[2]
 130                 + self.objects[0].shoulder_center_z
 131                 - self.objects[0].shoulder_half_height
 132             )
 133             insertion_depth = socket_top - shaft_tip
 134             inserted = bool(
 135                 insertion_depth >= 0.038
 136                 # Keep a real gap above the table while allowing the shoulder
 137                 # to settle naturally a little farther down the countersink.
 138                 and shaft_tip >= self.table_top_z + 0.002
 139                 # The shoulder remains within the physical countersink. Its
 140                 # resting height depends on polygon phase/contact, so use the
 141                 # actual guide top instead of an artificial narrow band around
 142                 # the lower socket lip. The independent 38 mm shaft-depth
 143                 # requirement still proves genuine insertion.
 144                 and socket_top - 0.007 <= shoulder_bottom <= socket_top + arena.guide_height
 145             )
 146             velocity = data.qvel[binding.qvel_adr : binding.qvel_adr + 6]
 147             slow = np.linalg.norm(velocity[:3]) <= 0.03 and np.linalg.norm(velocity[3:]) <= 0.4
 148             candidate = bool(
 149                 # Allow 0.4 mm for contact-solver and polygon-mesh tolerance
 150                 # around the declared radial clearance. The shaft must still
 151                 # physically pass through the straight lower socket.
 152                 horizontal <= max(0.0015, self.variant.clearance + 0.0004)
 153                 and vertical
 154                 and inserted
 155                 and slow
 156             )
 157             self._stable_count = self._stable_count + 1 if candidate else 0
 158             self.objects_on_pegs[0] = self._stable_count >= self.stable_steps
 159             return bool(self.objects_on_pegs[0])
 160         bindings = self._require_bindings()
 161         ee = None if bindings.ee_site_id is None else data.site_xpos[bindings.ee_site_id]
 162         for i, obj in enumerate(self.objects):
 163             pos = self._body_pos(model, data, obj.name)
 164             peg = self._peg_center(obj.name)
 165             released = ee is None or np.linalg.norm(ee - pos) > 0.05
 166             tolerance = 0.012 if self.variant is not None else 0.018
 167             maximum_z = self.table_top_z + (0.035 if self.variant is not None else 0.10)
 168             self.objects_on_pegs[i] = (
 169                 np.linalg.norm(pos[:2] - peg[:2]) < tolerance and pos[2] < maximum_z and released
 170             )
 171         return bool(np.all(self.objects_on_pegs))
```
