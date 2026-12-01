# 五类任务启动与验收操作草案

本轮为源码与历史产物审计。帮助命令已执行并保存，未执行物理推进、重放、视频渲染或新任务。以下命令的参数和依赖已静态核对，当前HEAD上的运行成功待现场预演确认。

```bash
cd /home/zmy/dex_hand_project
source /home/zmy/miniconda3/etc/profile.d/conda.sh
conda activate mujoco
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
python -c 'import sys,mujoco; print(sys.executable); print(sys.version); print(mujoco.__version__)'
python -m apps.run_p32_online_contract --help
```

无窗口在线执行使用EGL，依赖可用的OpenGL/EGL驱动。`--rgb`启用执行期间的agentview视频，源码帮助说明1080p20；编码需ffmpeg（source/data/production_video.py），实际捕获设置以result.video为准。没有`--render-mode human`参数，不能给统一入口加该参数。测试前确认磁盘空间、EGL和ffmpeg；具体硬件性能及现场图形驱动待人工确认。

每次命令只处理一个任务、一个固定seed；没有通用执行次数开关。重复测试须创建新输出目录并事先确定重复次数。输出目录必须不存在（run第45行），用mktemp生成父目录，再在其下使用新的run子目录。录制日志保存在父目录，不会预先占用run。脚本没有墙钟超时选项，可在现场记录超时后中止，不能把超时当成功。部分源码包含探针和自适应控制，单次执行墙钟开销待预演测量。

## 抓取抬升

测试目的：观察现有仿真系统能否完成抓取抬升，依据本任务真实环境与执行器判据记录结果。选用已有成功档案的物体与seed，当前配置与历史版本差异见审计报告。

```bash
TEST_DIR="$(mktemp -d /tmp/dex-accept-lift.XXXXXX)"
python -m apps.run_p32_online_contract --task lift \
  --manifest outputs/dp_2026-10-11/verified_lift_strict_smoke_v2/ycb_004_sugar_box/p00/manifest.json \
  --seed 7011 --rgb \
  --output "$TEST_DIR/run" >"$TEST_DIR/console.log" 2>&1
printf '测试目录 %s\n' "$TEST_DIR"
```

步骤1：核对依赖清单SINGLE_CASE_INVENTORY.json中的本任务路径全部存在，并核对SOURCE_SHA256.json中的SHA256。步骤2：执行上方命令，等待进程结束。步骤3：打开console.log排查异常，再查看run/result.json的success、failure_reason、contract_passed以及video。步骤4：播放run/agentview.mp4，保存初态、接触、目标操作和核验末段截图，截图附帧号；复制整个TEST_DIR作为新测试证据。步骤5：检查run/source_episode/manifest.json及episode.npz，按FIVE_TASK_SUCCESS_CRITERIA.md记录环境和执行器结果，不能仅凭视频或退出码填写通过。

```bash
python - "$TEST_DIR/run/result.json" <<'CHECK'
import json,sys
r=json.load(open(sys.argv[1]))
for k in ("task","seed","success","failure_reason","contract_passed","error","video"):
    print(k, r.get(k))
CHECK
```
预期现象：接近、闭合、保持、物体离桌和末段核验。保存闭合、抬升及核验截图。

判定：物体质心高度严格大于桌面高度+该物体bottom_offset+0.04m。无接触、速度、持续时间约束。 执行器要求：execute_grasp，executor.py:701–706：verify非空、末帧成功且成功帧比例≥0.8。可选reject_unopposed_hold会提前拒收无拇指对向接触；不是环境Lift必选条件。

失败：exception、contract_passed=False、success=False或正式大纲额外要求未达到，分别登记。依赖或版本无法确认时填“待人工确认”。

所需来源：

- outputs/dp_2026-10-11/verified_lift_strict_smoke_v2/ycb_004_sugar_box/p00/manifest.json，存在=True
- outputs/dp_2026-10-11/verified_lift_strict_smoke_v2/ycb_004_sugar_box/p00/episode.npz，存在=True

## 抓取搬放

测试目的：观察现有仿真系统能否完成抓取搬放，依据本任务真实环境与执行器判据记录结果。选用已有成功档案的物体与seed，当前配置与历史版本差异见审计报告。

```bash
TEST_DIR="$(mktemp -d /tmp/dex-accept-pick_place.XXXXXX)"
python -m apps.run_p32_online_contract --task pick_place \
  --manifest outputs/pick_place_top100_final/ycb_005_tomato_soup_can/best_trajectory/manifest.json \
  --seed 0 --rgb \
  --output "$TEST_DIR/run" >"$TEST_DIR/console.log" 2>&1
printf '测试目录 %s\n' "$TEST_DIR"
```

步骤1：核对依赖清单SINGLE_CASE_INVENTORY.json中的本任务路径全部存在，并核对SOURCE_SHA256.json中的SHA256。步骤2：执行上方命令，等待进程结束。步骤3：打开console.log排查异常，再查看run/result.json的success、failure_reason、contract_passed以及video。步骤4：播放run/agentview.mp4，保存初态、接触、目标操作和核验末段截图，截图附帧号；复制整个TEST_DIR作为新测试证据。步骤5：检查run/source_episode/manifest.json及episode.npz，按FIVE_TASK_SUCCESS_CRITERIA.md记录环境和执行器结果，不能仅凭视频或退出码填写通过。

```bash
python - "$TEST_DIR/run/result.json" <<'CHECK'
import json,sys
r=json.load(open(sys.argv[1]))
for k in ("task","seed","success","failure_reason","contract_passed","error","video"):
    print(k, r.get(k))
CHECK
```
预期现象：从源区域抓取、清空障碍高度、运输、下降、释放及撤退。保存源区、运输、释放及末段截图。

判定：目标中心默认(0.46,0.20)，|dx|<0.1476m、|dy|<0.082m，table_top_z<z<table_top_z+0.18m；末端距物体>0.05m（或无末端绑定）。无速度与连续稳定检查。 执行器要求：execute_pick_place_transfer，task_transfer.py:742–745：task_verify非空、末帧真、成功比例≥0.8。释放以末端距离代理，不能据此断言全部手指脱离接触。

失败：exception、contract_passed=False、success=False或正式大纲额外要求未达到，分别登记。依赖或版本无法确认时填“待人工确认”。

所需来源：

- outputs/pick_place_top100_final/ycb_005_tomato_soup_can/best_trajectory/manifest.json，存在=True
- outputs/pick_place_top100_final/ycb_005_tomato_soup_can/best_trajectory/episode.npz，存在=True
- outputs/pick_place_top100_final/ycb_005_tomato_soup_can/summary.json，存在=True
- outputs/dex_hand_top100_v2/grasp/ycb_005_tomato_soup_can/seed_0000/seed_0002/manifest.json，存在=True
- outputs/dex_hand_top100_v2/grasp/ycb_005_tomato_soup_can/seed_0000/seed_0002/episode.npz，存在=True

## 堆叠

测试目的：观察现有仿真系统能否完成堆叠，依据本任务真实环境与执行器判据记录结果。选用已有成功档案的物体与seed，当前配置与历史版本差异见审计报告。

```bash
TEST_DIR="$(mktemp -d /tmp/dex-accept-stack.XXXXXX)"
python -m apps.run_p32_online_contract --task stack \
  --manifest outputs/stack_task_valid_v24/gso_STACKING_RING/best_trajectory/manifest.json \
  --seed 0 --rgb \
  --output "$TEST_DIR/run" >"$TEST_DIR/console.log" 2>&1
printf '测试目录 %s\n' "$TEST_DIR"
```

步骤1：核对依赖清单SINGLE_CASE_INVENTORY.json中的本任务路径全部存在，并核对SOURCE_SHA256.json中的SHA256。步骤2：执行上方命令，等待进程结束。步骤3：打开console.log排查异常，再查看run/result.json的success、failure_reason、contract_passed以及video。步骤4：播放run/agentview.mp4，保存初态、接触、目标操作和核验末段截图，截图附帧号；复制整个TEST_DIR作为新测试证据。步骤5：检查run/source_episode/manifest.json及episode.npz，按FIVE_TASK_SUCCESS_CRITERIA.md记录环境和执行器结果，不能仅凭视频或退出码填写通过。

```bash
python - "$TEST_DIR/run/result.json" <<'CHECK'
import json,sys
r=json.load(open(sys.argv[1]))
for k in ("task","seed","success","failure_reason","contract_passed","error","video"):
    print(k, r.get(k))
CHECK
```
预期现象：从归档的已抬起状态开始，运输到支撑上、下降、释放和稳定核验。保存恢复初态、悬空运输、释放和最终支撑接触。该入口不能展示本次从桌面抓起的全过程。

判定：上物体不接触机器人；位于支撑范围；质心z≥support_top+0.004m；两物体接触、不接触桌面；线速≤0.04m/s、角速≤0.5rad/s；连续25次evaluate。标准固定支撑范围每轴半宽减0.004m，其他支撑用水平半径。 执行器要求：execute_stack_transfer，stack_transfer.py:564–572：运输期间无支撑接触；verify非空、末帧真且均值≥0.8。初始状态从已有Lift末段恢复（273–296、349–356），不是从桌面新抓取。

失败：exception、contract_passed=False、success=False或正式大纲额外要求未达到，分别登记。依赖或版本无法确认时填“待人工确认”。

所需来源：

- outputs/stack_task_valid_v24/gso_STACKING_RING/best_trajectory/manifest.json，存在=True
- outputs/stack_task_valid_v24/gso_STACKING_RING/best_trajectory/episode.npz，存在=True
- outputs/stack_task_valid_v24/gso_STACKING_RING/summary.json，存在=True
- outputs/dex_hand_top100_v2/grasp/gso_STACKING_RING/seed_0000/seed_0004/manifest.json，存在=True
- outputs/dex_hand_top100_v2/grasp/gso_STACKING_RING/seed_0000/seed_0004/episode.npz，存在=True

## 推动

测试目的：观察现有仿真系统能否完成推动，依据本任务真实环境与执行器判据记录结果。选用已有成功档案的物体与seed，当前配置与历史版本差异见审计报告。

```bash
TEST_DIR="$(mktemp -d /tmp/dex-accept-push.XXXXXX)"
python -m apps.run_p32_online_contract --task push \
  --manifest outputs/push_top100_v30/ycb_005_tomato_soup_can/best_trajectory/manifest.json \
  --seed 0 --rgb \
  --output "$TEST_DIR/run" >"$TEST_DIR/console.log" 2>&1
printf '测试目录 %s\n' "$TEST_DIR"
```

步骤1：核对依赖清单SINGLE_CASE_INVENTORY.json中的本任务路径全部存在，并核对SOURCE_SHA256.json中的SHA256。步骤2：执行上方命令，等待进程结束。步骤3：打开console.log排查异常，再查看run/result.json的success、failure_reason、contract_passed以及video。步骤4：播放run/agentview.mp4，保存初态、接触、目标操作和核验末段截图，截图附帧号；复制整个TEST_DIR作为新测试证据。步骤5：检查run/source_episode/manifest.json及episode.npz，按FIVE_TASK_SUCCESS_CRITERIA.md记录环境和执行器结果，不能仅凭视频或退出码填写通过。

```bash
python - "$TEST_DIR/run/result.json" <<'CHECK'
import json,sys
r=json.load(open(sys.argv[1]))
for k in ("task","seed","success","failure_reason","contract_passed","error","video"):
    print(k, r.get(k))
CHECK
```
预期现象：四指建立接触，沿目标方向推动并撤退，物体在目标附近停止。保存接触、目标位置及稳定末段；检查无拇指接触和无手桌接触的执行器记录。

判定：XY距离≤success_radius默认0.055m；z≤table_top_z+bottom_offset+0.025m；XY线速≤0.08m/s；连续5次evaluate。未另设最小净位移门槛。 执行器要求：execute_push_transfer，push_transfer.py:549–579：末帧成功、末最多20个verify样本全成功，四指接触帧≥3、拇指接触为0、手桌接触为0；四指接触与触觉≥1e-6同时满足的帧≥3（默认配置）。

失败：exception、contract_passed=False、success=False或正式大纲额外要求未达到，分别登记。依赖或版本无法确认时填“待人工确认”。

所需来源：

- outputs/push_top100_v30/ycb_005_tomato_soup_can/best_trajectory/manifest.json，存在=True
- outputs/push_top100_v30/ycb_005_tomato_soup_can/best_trajectory/episode.npz，存在=True
- outputs/push_top100_v30/ycb_005_tomato_soup_can/summary.json，存在=True
- outputs/dex_hand_top100_v2/grasp/ycb_005_tomato_soup_can/seed_0000/seed_0002/manifest.json，存在=True
- outputs/dex_hand_top100_v2/grasp/ycb_005_tomato_soup_can/seed_0000/seed_0002/episode.npz，存在=True

## 插销装配

测试目的：观察现有仿真系统能否完成插销装配，依据本任务真实环境与执行器判据记录结果。选用已有成功档案的物体与seed，当前配置与历史版本差异见审计报告。

```bash
TEST_DIR="$(mktemp -d /tmp/dex-accept-nut_assembly.XXXXXX)"
python -m apps.run_p32_online_contract --task nut_assembly \
  --manifest outputs/nut_assembly_top100_final/variant_000/best_trajectory/manifest.json \
  --seed 0 --rgb --handle-manifest outputs/dex_hand_top100_v2/grasp/ycb_005_tomato_soup_can/seed_0000/manifest.json --nut-grasp-offset-z -0.015 --nut-grip-policy retain \
  --output "$TEST_DIR/run" >"$TEST_DIR/console.log" 2>&1
printf '测试目录 %s\n' "$TEST_DIR"
```

步骤1：核对依赖清单SINGLE_CASE_INVENTORY.json中的本任务路径全部存在，并核对SOURCE_SHA256.json中的SHA256。步骤2：执行上方命令，等待进程结束。步骤3：打开console.log排查异常，再查看run/result.json的success、failure_reason、contract_passed以及video。步骤4：播放run/agentview.mp4，保存初态、接触、目标操作和核验末段截图，截图附帧号；复制整个TEST_DIR作为新测试证据。步骤5：检查run/source_episode/manifest.json及episode.npz，按FIVE_TASK_SUCCESS_CRITERIA.md记录环境和执行器结果，不能仅凭视频或退出码填写通过。

```bash
python - "$TEST_DIR/run/result.json" <<'CHECK'
import json,sys
r=json.load(open(sys.argv[1]))
for k in ("task","seed","success","failure_reason","contract_passed","error","video"):
    print(k, r.get(k))
CHECK
```
预期现象：程序化插销初始在桌面，抓住上部把手、抬起、运输、对准孔座和下降，随后继续持握。保存孔座与插销全景、插入前、插入后及核验截图。当前程序不演示释放后稳定。

判定：程序化variant：shaft_tip=z-bottom_offset；depth=socket_top-shaft_tip≥0.038m；tip≥table_top_z+0.002m；肩部底高度在[socket_top−0.007,socket_top+guide_height]；rotation[2,2]≥cos8°；横向≤max(0.0015,variant.clearance+0.0004)m；线速≤0.03m/s、角速≤0.4rad/s；连续20次evaluate。 执行器要求：execute_nut_transfer，nut_transfer.py:435–472：持握插入并持握核验，verify非空且末帧真；无释放撤手要求。未指定variant时为方/圆螺母套柱另一分支，横距<0.018m、z<table+0.10m、末端距>0.05m，不使用上述深度判据。

失败：exception、contract_passed=False、success=False或正式大纲额外要求未达到，分别登记。依赖或版本无法确认时填“待人工确认”。

所需来源：

- outputs/nut_assembly_top100_final/variant_000/best_trajectory/manifest.json，存在=True
- outputs/nut_assembly_top100_final/variant_000/best_trajectory/episode.npz，存在=True
- outputs/dex_hand_top100_v2/grasp/ycb_005_tomato_soup_can/seed_0000/manifest.json，存在=True
- outputs/dex_hand_top100_v2/grasp/ycb_005_tomato_soup_can/seed_0000/episode.npz，存在=True

## 查看旧轨迹的窗口入口

```bash
# 在具有桌面显示的终端执行；不要保留无窗口的EGL设置来代替窗口配置
unset MUJOCO_GL
python -m tools.view_task_episode --task lift \
  --manifest outputs/five_task_p32_b_2026-11-03/lift_sugar_rgb_00/source_episode/manifest.json \
  --speed 1 --no-loop
```

对应其他任务修改--task和本报告列出的source_episode/manifest.json。tools/view_task_episode.py:50–55逐帧赋值qpos并mj_forward；该入口是状态轨迹展示。--no-loop在末帧等待关闭窗口。它使用当前工厂重建环境（record_task_demo.py:19–37），关闭触觉传感；与旧模型维度或几何不匹配时可能失败。历史MP4可直接播放，完整任务重新执行应使用前述在线入口。另有tools.record_task_demo导出旧状态视频，帮助见video_help.txt，不能把导出动作写成新任务测试。
