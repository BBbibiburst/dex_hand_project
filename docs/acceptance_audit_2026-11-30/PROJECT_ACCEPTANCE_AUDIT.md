# 项目验收资料只读审计

日期2026-11-30，项目/home/zmy/dex_hand_project，HEAD 27e6a13fef85b190900300c0c648341fa5609ac8。本轮仅读取记录并生成本目录报告。既有未提交改动见git_status.txt。

## A. 仿真系统架构与准确配置

本机实际导入MuJoCo 3.10.0。历史运行版本须按保存的environment和模型另核。RM75B七自由度；灵巧手十二关节、六固定腱驱动。13维控制，39维状态为13维执行器坐标、速度和上一位置命令。16 Patch、712通道，五指各两个4×8和一个7×8，掌7×16。方向由皮肤网格法向与切向构造，随刚体变换。原生touch累计感知区域有效接触法向力，再经死区、饱和、非线性、邻域扩散、滤波、归一化。processed响应作为无量纲数值使用。典型控制20Hz、物理1000Hz，须以各批次模型为准。

## B. 五类任务

source/envs/manipulation/builtins.py显式导入lift、pick_place、stack、push、nut_assembly。Insert、Reorient未见内置注册。历史五任务证据见下附第三章报告。NutAssembly程序化分支使用自由插销与固定孔座，当前check_success检查深度≥38mm、8度内竖直、横向距离、速度和持续稳定。旧百变体含约14–18mm宽间隙，不能回填现行判据；是否满足验收插销装配公差与释放条件待正式表5-3确认。

## C. 采集流程与数据格式

production_recorder.py:150–219在控制前保存env.data.time、state、sensor_tactile、object_state、pre_qpos/pre_qvel及完整积分状态，控制后写next_timestamp和实际position_action、applied_ctrl64。触觉为712D，状态39D，位置命令13D。IK目标与实际控制命令分开。时间来自仿真时钟；validate检查连续20Hz。RGB按独立采样调度记录。NPZ、JSON manifest、modalities及LeRobot导出分别承载数组、来源和转换字段。完整样本字段见SAMPLE_FIELDS.json。零触觉不单独判无效。

## D. 有效时长

当前未挂载/media/ftcl/外置存储1/dex_hand_dataset_batch2。全库原始条数、重复数、无效区间数、有效连续区间和去重有效秒数均待确认；1000小时=3600000秒，差值待确认。历史看板累计值不能当本轮全库认证。只读样本统计已保存。后续应按唯一Episode合并合法连续时间区间，重叠无效区间求并集后扣除，排除缺口并依据来源去重。scripts/collection.sh及production_acceptance.py为现有统计入口，未启动服务。

## E. 域一致性技术路线

GMM在Patch偏移统计空间建模，引导物理探针构造伪配对。Real与Sim独立VAE输出4×64潜变量，两层GRU Translator映射后由Real Decoder读出4×712。VAE采用自回归Mask及条件Gamma混合，BCE、正值NLL与KL；Translator采用Huber+0.1 Decoder NLL。Real 5153/780窗、Natural 4049/905窗、Paired 1200/240窗。详细结构、训练和版本关系见附录原审计。当前正式专项包为releases/tactile_c27_D090_v1；后续共享场及对抗优化另有P44–P51路线，没有证据支持统一最终物理迁移模型通过。

## F. 冻结协议

11实例为Logistic、kNN各1，MLP、GRU、Transformer各3种子。Real=1，Sim=0，固定原Scaler、log1p及0.5阈值。原联合要求BA[.45,.55]、AUC[.475,.525]、D≥.90逐实例全通过。D与BA数学等价。专项包D11/11，原联合2/11。逐实例表见DOMAIN_PER_INSTANCE.csv。项目是否正式采用D专项须提供表5-5确认；若按90%实例联合通过，至少10/11，当前亦未达到。

## G. 报告1第四章4.1事实段落

系统以MuJoCo组织机器人模型、控制、触觉、任务和记录接口，为五类操作提供可重复执行条件。机械臂与六驱动灵巧手共同接收13维控制，曲面阵列输出712维处理后触觉，数据通过统一状态转移接口保存。实机单位和通道空间对应仍需标定。

## H. 报告2第三章3.3事实段落

采集系统用执行前观测和执行后反馈组织样本，保存时间、状态、触觉及实际命令。JSON来源清单与Hash关联NPZ和规范数据包，质量检查覆盖数值、时序、动作语义、重复及版本。指定修复样本的成功不自动认证全部历史数据。

## I. 报告1第六章资料

采用E、F及下附架构、训练、伪配对与协议报告。共享场单步输出的49.77%属于指定SWD相对下降。C27专项D达标与原联合结果分别报告。物理对应和实机收益待验证。

## J. 三项测试证据映射

任务支持：核对注册、check_success、历史manifest/result与agentview视频，见outputs/five_task_p32_b_2026-11-03及nut_assembly_top100_final。时长：需接入服务器原盘及控制数据库后逐记录统计，当前待确认。域一致性：专项包results/full_BA_AUC_D.csv、acceptance_scope.json、training/train.log与模型权重。表5-3、表5-5及第三项正式测试名称未提供，当前步骤映射为草案；未产生新运行截图或测试。轻量测试命令须先依据具体apps脚本--help选择，未启动环境。

## K. 待确认

正式验收大纲与申请书、全库数据访问、装配精度和释放判据、域验收采用口径、历史版本对应、独立Root与物理通道标定。

## 模块配置对照

|模块|代码|配置与作用|
|---|---|---|
|控制|source/control/arm.py|SVD阻尼IK、限幅平滑或位置命令|
|触觉|source/sensors/tactile/dex_hand.py|16区域712维|
|处理|source/sensors/tactile/signal_processing.py|deadzone后饱和、非线性、时空处理|
|任务|source/envs/manipulation/builtins.py|五任务注册|
|记录|source/data/production_recorder.py|执行前后时标及状态|
|质量|source/data/production_acceptance.py|产物验收|
|profile|configs/robot_profiles/rm75b_dex_hand.json|20Hz、simple_box及信号参数|

## 实际配置

{
  "arm_name": "rm75b",
  "hand_name": "dex_hand",
  "base_name": "rethink_minimal_mount",
  "control_mode": "position",
  "control_dt": 0.05,
  "episode_length": 500,
  "add_default_scene": true,
  "include_hand_action": true,
  "normalized_position": false,
  "enable_tactile_sensors": true,
  "tactile_backend": "simple_box",
  "tactile_options": {
    "taxel_half_depth": 0.004,
    "taxel_overlap": 1.25,
    "taxel_min_half_size": 0.0005,
    "image_force_max": 1.0,
    "signal_processor": {
      "deadzone": 0.002,
      "saturation": 1.0,
      "nonlinear_exponent": 0.7,
      "lowpass_alpha": 0.45,
      "crosstalk": 0.12,
      "gaussian_sigma": 0.0,
      "noise_std": 0.0,
      "normalize": true
    }
  },
  "hand_prefix": null,
  "ee_site_name": null,
  "stats_interval": 0.5,
  "hand_attach_rot_xyz_deg": null,
  "attach_point_name": null,
  "base_mount_site_name": null,
  "add_preview_scene": true
}


## 逐实例结果

|实例|BA|AUC|D|BA/AUC/D/联合|
|---|---|---|---|---|
|mlp_11|0.498540869811588|0.6001636209094773|0.997081739623176|[True, False, True, False]|
|mlp_12|0.4987179487179487|0.6301572460688483|0.9974358974358974|[True, False, True, False]|
|mlp_13|0.4997343816404589|0.6172382773763989|0.999468763280918|[True, False, True, False]|
|gru_11|0.4987179487179487|0.5719152854511971|0.9974358974358974|[True, False, True, False]|
|gru_12|0.511977617226236|0.4879579260518487|0.976044765547528|[True, True, True, True]|
|gru_13|0.5114251310383907|0.5481144638050716|0.9771497379232186|[True, False, True, False]|
|transformer_11|0.4979883836237427|0.3579395098455872|0.9959767672474856|[True, False, True, False]|
|transformer_12|0.499468763280918|0.3072411106389007|0.998937526561836|[True, False, True, False]|
|transformer_13|0.5036017849553761|0.6435982433772489|0.9927964300892478|[True, False, True, False]|
|logistic|0.5014803796571753|0.6730620484487888|0.9970392406856494|[True, False, True, False]|
|knn|0.5063642158946027|0.5099929168437456|0.9872715682107946|[True, True, True, True]|

## 附录 CH04_DATASET_INVENTORY.md

来源 docs/writing_audit/ch04_material_audit_v1_2026-11-20/CH04_DATASET_INVENTORY.md。以下保留原审计版本及证据等级，本轮未重新执行模型或物理测试。

# 已有数据集清单与实际统计

下列统计只覆盖明确列出的目录和字段。直接读取Parquet/NPZ、重算数值与Hash的证据为L2；历史语义错误、执行/回放成绩及视频PTS报告单独为L1。没有重新采集、物理重放或全量解码。

## 完整读取的三组LeRobot数值数据

|目录|info Episode/Frame|实际Episode/Frame|state/action/tactile|触觉非零比例|划分|
|---|---|---|---|---|---|
|outputs/dp_2026-10-11/lerobot_5|5/1550|5/1550|39/13/712|12.729703%|{'train': '0:5'}|
|outputs/dp_p1_2026-10-11/lerobot_formal30|30/14310|30/14310|39/13/712|9.402879%|{'train': '0:30'}|
|outputs/dp_p2_2026-10-11/lerobot_single_sugar_fixed|1/340|1/340|39/13/712|11.097158%|{'train': '0:1'}|

每行数据集内state/action/tactile均finite，触觉非负。时间增量最小/最大、重复时间数量、frame_index连续性及每Episode数值摘要保存在dataset_checks.json，不以浮点timestamp与0.05绝对相等代替合理容差判断。RGB只核对特征声明/列存在，不读取全库图像内容；完整图像覆盖率UNKNOWN。

三个目录实际meta/tasks.parquet中的标签都是lift:物体名，不将task_index数量称为物理任务种类。独立Root、跨数据源物理初态关系与有效组划分UNKNOWN。旧5和旧30是历史合同问题版本；P2修复版是指定Sugar源的340帧导出，不是新增独立物体或轨迹来源。三组不能简单相加为36个独立Root。

## 修复版与源数值一致性（重新计算）

|项|实际最大绝对差|统计范围|
|---|---|---|
|action_vs_source_ctrl_max_abs|0.0|340行，指定13D或712D字段|
|state_command_vs_previous_ctrl_max_abs|0.0|340行，指定13D或712D字段|
|tactile_vs_previous_source_row_max_abs|0.0|340行，指定13D或712D字段|

源manifest：`outputs/dp_p1_2026-10-11/verified_formal_recovery_3x10/ycb_004_sugar_box/p00/candidate_00/manifest.json`。源477行，尾部起点137，动作对应源ctrl[137:]，状态命令及触觉对应前一行。只是指定映射检查，不证明RGB像素或物理重新执行完全一致。

## 十一条原始NPZ检查

|来源|案例|帧数|触觉正值率|前状态命令最大差|qpos连续性|modalities映射|
|---|---|---|---|---|---|---|
|online_v2_development|lift_sugar_rgb_00|447|8.40497%|0|True|一致|
|online_v2_development|pick_tomato_rgb_00|638|15.29644%|0.100000024|True|MISSING/未具备|
|online_v2_development|stack_ring_rgb_01|376|18.26328%|0|UNKNOWN：缺pre_qpos|MISSING/未具备|
|online_v2_development|push_tomato_rgb_00|605|0.49540%|0|True|一致|
|online_v2_development|nut_retain_lower_rgb_00|599|12.71759%|0|True|一致|
|packaged_v4_development|lift_sugar_ac9b12bc48cbf5775e50|447|8.11119%|0|True|一致|
|packaged_v4_development|nut_000_3106428ada24fdc54dce|648|12.22799%|0|True|一致|
|packaged_v4_development|pick_tomato_10e460303770c865bf7e|638|15.33453%|0|True|一致|
|packaged_v4_development|push_tomato_84651ac09b7a0bc393d3|613|0.50269%|0|True|一致|
|packaged_v4_development|stack_ring_e0f34add79e08848e5b1|381|20.64275%|0|True|一致|
|v4_sink_precision_case|attempt_001|380|14.78600%|0|True|一致|

全部11条读取的数值字段finite，触觉非负；timestamp为20Hz合同，next_timestamp时长最大误差见JSON。以上“连续”只比较保存的qpos/qvel数组，不是本轮MuJoCo重放。触觉tactile与sensor_tactile均保留，不能互换统计。

旧PickPlace有373行（按相邻转移比较）超过1e-6命令连续性容差，最大约0.100000024；原文件保持不动。旧Stack缺pre_qpos/pre_qvel，物理连续性不可核验。二者modalities.npz缺失，不能描述为全部旧记录已完成统一导出。

五个v4已导出目录包的来源标记为开发准入：2727帧、4个登记asset_hash、5个lineage、5个登记content值；不是5个认证独立Root，也不是正式生产。登记的全部文件Hash匹配，视频文件存在5/5、源传感器字段存在5/5；文件存在和既有验证Hash不足以认证所有RGB时间对齐，本轮未解码。

## v4状态/精度对照

P38 comparison.json记录相同380帧Sink执行源在旧float32路径下最大qpos偏差1.628897且回放失败；完整积分状态+float64控制路径下偏差0且回放通过。比较原件已读取，数值为L1历史回放记录。本轮读到了380帧v4源，确认辅助数组存在、finite及dtype；未重放，不升级到L3。两个改动同时存在，不能做单因素因果归因。

## 重复、泄漏和规模边界

对三组LeRobot逐Episode的state/action/tactile完全相同数值摘要比较，未发现完全相同的全Episode摘要。这个检查不含RGB，也不排除截断子序列、轻微差异、同模板或同源重复。P2指定源与P1来源关联明确，不作为新独立Root；本轮没有获得完整跨版本Root lineage或组划分，因此全局泄漏结论UNKNOWN。

P44开发五任务与P32旧五任务有来源/初态关联，不累计为十个独立物理条件；P38摘要12条开发记录未经本轮全部读取，不作为当前全库规模。所有选定数据集仅按所列范围报告，不推出项目总Episode/Frame或完成小时。

服务器批次2目录及其数据库在本轮未访问，最新规模、容量和有效小时UNKNOWN。重复读取扩容索引只反映训练采样量，不能累计新增物理仿真时长。

## 实机触觉与迁移冻结子集（只登记已有合同）

补充来源：outputs/tactile_p44_integrated_iterative_adversarial_2026-11-18/data_contract.csv。该已有合同声明Real Train 5153窗口/32 Session、Validation 780窗口/4 Session；Natural Train 4049窗口/50 Root、Validation 905窗口/10 Root。这是L1冻结合同，不是本轮重新读取Real原始数组后的规模认证，不计入上方Episode/Frame库存或新增物理小时。

合同明确Real保留历史不等间隔帧，Natural来源为20Hz连续仿真；物理通道对应为UNKNOWN/index-space only。Real触觉窗口不是具有机器人动作、RGB和Sim同步物理配对的多模态Episode。迁移子集的开发暴露角色及具体分组应由第五、六章材料说明，不把Validation重新称新盲测。Real原始驱动/处理标定及完整多模态覆盖本轮UNKNOWN；本章按来源分开组织，不强行补齐。

## 附录 CH04_MATERIAL_AUDIT.md

来源 docs/writing_audit/ch04_material_audit_v1_2026-11-20/CH04_MATERIAL_AUDIT.md。以下保留原审计版本及证据等级，本轮未重新执行模型或物理测试。

# 第四章整章材料审计

日期：2026-11-20；阶段2，未写正式正文、未编译、未修改生产程序/历史数据/划分/参考文献/前章。没有连接SQLite或访问服务器，没有重新执行轨迹、生成数据或训练。

## 就绪结论

**有条件具备撰写7000–8000 TeXcount正文的材料条件，建议进入阶段3。** 本章应定位为“版本化数据合同、语义/时序修复与有限数据质量验证”，不能定位为服务器全量数据集已完成验收。按本轮任务六节可组织约7200–7700统计量（规划判断，非已有正文计数）；4.1、4.2、4.4材料最充分，4.3有单样本精确转换证据，4.5能形成真实版本对照但缺全局Root及服务器最新规模。

无需新增实验即可写出初稿；若要声称正式1000小时/100资产验收或训练集无泄漏，现有材料不足，需另行读取对应正式数据库、文件与冻结分组，不应为了本章升级证据而自动补采或重建。

L0为定位，L1为报告/历史声明，L2为指定代码、原件、数组、Hash核对，L3为新执行验证。本轮没有L3。重新计算旧数组不等于重新执行机器人任务；历史回放报告的成功也不是本轮新增验证。

## 实际数据流程

旧路径：任务生成器在动作执行后记录qpos/qvel/ctrl/action/tactile → 候选与Strict记录 → LeRobot导出。动作是IK位姿还是低层位置命令，需要按版本核对。修复路径：从源ctrl选择可执行动作，使用前一条post-action源观测构成对应pre-action输入，或在重新执行导出时先读观测再执行控制。五任务在线路径通过OnlineEnvironment和记录适配器，在物理执行前采集状态与传感器、执行后补上实际控制和next_timestamp，只提交任务记录器接受的步骤，排除规划探测步骤。

打包路径将源state/position_action/sensor_tactile映射到modalities中的state/action/tactile，保留源manifest、完整模型及独立回放记录，核验文件Hash与合同后再登记队列。视频按显式采样配置与控制行索引关联，不要求所有版本RGB均与控制同频。

## 4.1 多模态数据表示

- 39D state来自受控执行器的actuator_length(13)、actuator_velocity(13)与上一位置命令ctrl(13)，不是39个关节位置，也不是包含物体真值的完整qpos。arm角度/角速度与hand腱长度/速度具有不同单位，不能全部标rad。
- position_action为arm7+hand6低层位置目标；ik_action的前7维为xyz+四元数、后6维为手部命令。两个13D不能互换，数字维数相同不证明语义相同。
- qpos/qvel是完整仿真状态，随自由物体数变化，含仿真特权信息；不能直接叫实机可观测state。末端目标可在IK动作中出现，但所查主数据合同没有证明所有版本都保存了实际测量末端位姿，不能把目标当观测。
- object_state为[T,N,7]，位置+四元数；N可能包含动态对象、固定Nut或target_region site，不应把所有条目都称独立运动物体。
- sensor_tactile为float32[T,712] processed观测，无已认证Pa单位；legacy tactile与其实际不同。RGB为独立MP4或LeRobot image/video特征，保存结构和内容验证分开。
- Episode是执行记录，Frame是序列行，seed是随机初始化参数，Root必须由来源与物理初态规则定义；不能由文件名、seed、job_id或lineage_hash数量直接推导独立Root。

可形成合同表和NPZ—Manifest—modalities—LeRobot关系图。机器人和触觉生成原理只引用第二章，任务/Strict定义只引用第三章。

## 4.2 采集时序与关联

production_recorder._before读取仿真时钟、pre-state、触觉和对象状态；step/step_physics推进后_after记录next_timestamp及实际position_action/float64控制。prepare_recorded_control供低层代码在覆盖控制缓冲区之前捕获状态，不能将当前版本的处理回填旧数据。传感器缓存以time和raw bytes为键，避免额外读观测再次推进IIR或抽新噪声。

当前validate_online_arrays检查state39、两种action13、sensor_tactile712的shape和float32；对象姿态、finite、非负、0.05s步进、next_timestamp时长及可选命令/物理连续性。require_causal开关决定是否实际审查连续性；返回的schema名称本身不能替代manifest版本和实际通过条件。缺少字段时不能填零制造通过。

控制/状态/触觉的20Hz与RGB采样分开。capture默认1920×1080/20Hz，speed配置可以使用640×360/5Hz，代码还支持控制频率整除的其他RGB频率。必须以实际online_contract及rgb_control_indices为依据，不能把默认参数写成服务器全部数据的实测值。

本轮发现旧PickPlace命令关联不满足当前检查，旧Stack缺pre_qpos/pre_qvel；详见问题清单。所选v4五任务样本均通过实际数组上的命令与qpos/qvel连续性比较，但这只是保存数据的局部一致性，不是完整物理重放。

## 4.3 转换与统一存储

collect_generated_lerobot的recorded_pre_action_indices按源ctrl尾部长度定位回放控制，验证其与目标controls一致，再返回start-1开始的前一观测行索引。重新执行导出分支在env.step之前写入状态/图像与即将施加的control；非重新执行分支恢复源前一行状态并使用对应触觉。两者都不能被描述为单纯把原action列复制出去。

P31 write_causal_source只负责把观测[:-1]与action[1:]配对、丢掉首动作并保存偏移元数据；其源校验主要是shape/finite，不自动把IK动作转换成关节动作。因此时序移位与动作语义修正是独立问题，“调用了causal函数”不够证明可训练。

当前five-task打包映射是position_action→action、sensor_tactile→tactile，并保存精确积分/控制辅助数组。LeRobot是另一导出形式，不能把v4 NPZ包自动称为已转换为LeRobot。现有三个LeRobot数据集都可读且维度合法，但两个早期版本仍受历史合同错误影响。

单物体修复版340行与源477行中后340条ctrl逐项比对，动作最大绝对差为0；state末13维与前一行ctrl、触觉与前一行源tactile的最大差也为0。这是指定数值字段转换的L2证明，不是全部state、RGB像素或所有导出目录已认证。

## 4.4 审计、清洗与恢复

可写成分层准入而不是删除失败数据：执行结果/Strict层、数据结构层、时序关联层、来源与版本层、训练角色层。一个Episode可以任务成功但关联错误，也可以是合法失败轨迹而不适合当成功专家标签。

production_queue使用状态机、lease token、事务及lineage/content唯一约束；register要求处于VALIDATING且verification.passed为True。重复源或语义内容进入DUPLICATE，重试超限进入QUARANTINED；只说明代码机制，不把模拟故障测试计为真实采集。部分成功/合法失败是否计入小时取决于冻结配置，不混为成功示教。

production_artifacts核对路径、文件Hash、源与规范数组逐项一致、模型/回放记录与源manifest绑定、job payload及formal admission。lineage绑定task/asset/source文件；content hash对时钟减首时间并舍入，排除integration_state/control_exact辅助字段，加入解码RGB摘要，避免只改绝对时钟或多存辅助字段产生“新数据”。Hash唯一不证明物理初态独立或无近似重复。

视频写入有有界队列、超时和失败传播，verify_video解码检查帧数、PTS、尺寸及解码摘要。该函数会运行已有视频解码，不是本轮已执行的全部工作；本轮仅核验所选文件Hash和历史验证记录，不声称重解码了所有视频。队列/文件恢复机制存在也不证明外盘故障后全量无损。

v4新增float64完整积分状态及控制，保存模型用于重放；已有Sink同条件对照支持旧精度状态合同不足，但未分离完整状态与控制精度各自贡献。它是数据可复现性证据，不能重复第三章抓取成功率或当作新增多样性。

## 4.5 数据统计与验证范围

本轮直接读取三个完整选定LeRobot目录的全部数值Parquet行，以及11条指定源NPZ（五条旧P32、五条v4五任务、一个v4 Sink对照），核对其中v4五包的登记文件Hash。数据集清单中的统计是本轮重算，不是服务器全库规模。

LeRobot的1550/14310/340行与info声明一致，分别有5/30/1个episode_index；state39/action13/tactile712均finite。task_index在这三组中分别映射2/3/1个“lift:物体”标签，均属Lift，不是2/3/1种操作任务。splits均仅声明train；没有认证的新验证/测试分组。数值全Episode摘要在这三组之间未发现完全重复，但不同长度、不同导出版本和同一源重用不受此结论排除。

五个v4包含2727个控制行，覆盖五任务，存在4个不同登记asset_hash、5个lineage及5个登记content值。Root数仍UNKNOWN。所有登记文件的SHA256匹配、缺失数0；动作/触觉/状态与源映射逐项一致。视频文件存在5/5不等于本轮认证了每帧RGB；admission明确为development_verified_not_formal_production，不是正式1000小时生产验收。

旧P32五条记录有2665行，不能与v4五条直接相加为独立新数据。统计与风险详见CH04_DATASET_INVENTORY.md和dataset_checks.json。历史P38 summary的“12条/315.55秒”不在本轮按全量重新验收范围，保持L1，不替换成当前全项目数量。

扩容读取索引也要单列：docs/fast_collection.md明确历史源复用和重复读取，索引时长不计新增物理小时。服务器当前可访问数据库、累计有效小时、全量Root及训练/验证泄漏均UNKNOWN，不能沿用旧看板推测当前状态。

## 4.6 小结范围

可总结合同定义、动作语义与时序修复、分层质量审计及有限原件验证，承接第五章对冻结触觉子集的使用。不能由格式合法、Hash匹配或任务成功单项推出“全部训练可用”。

## 最终决策

可以在不补做实验的情况下形成一版完整初稿；正式写作保留章节预算，4.5用版本对照、字段一致性和已发现风险解释，不扩写未经读取的服务器规模。需要缩减的是全局独立性/无泄漏/同步覆盖结论，而非靠工程描述填充。建议进入阶段3，等待用户与ChatGPT审核，不自行开始正文。

## 多源边界补充：Real独立触觉记录

已登记P44冻结触觉合同的Real/Natural Train与Validation角色（详情见库存补充节），未打开Real原始数组或Test/Holdout。其规模保持L1合同声明，不能与本轮实际读取的NPZ/LeRobot库存相加。Real窗口为历史不等间隔触觉，既不是完整动作示教，也不与Sim形成已认证同步物理配对。本章说明这些数据来源和使用范围，第五章再讨论伪配对与跨域表示。

## 附录 CH05_MATERIAL_AUDIT.md

来源 docs/writing_audit/ch05_material_audit_v1_2026-11-20/CH05_MATERIAL_AUDIT.md。以下保留原审计版本及证据等级，本轮未重新执行模型或物理测试。

# 第五章材料盘点与写作就绪性评估

日期：2026-11-20。任务：CH05。**最终决策：可以直接进入正文写作。** 本句是就绪性判断，不是正文写作授权；本轮结束后等待用户与ChatGPT审核。

## 十项结论

1. **已有材料足以形成完整、可信的第五章初稿**。证据主线为“观测差异→无同步配对的监督缺口→Real统计GMM引导实际球形探针→独立双域VAE→GRU Translator→完整712D输出→冻结评价及失败归因”。不能把“链路实现”写成“迁移目标完成”。
2. **不需要新增实验才能写可信初稿**。现存代码、有效配对数组、45轮训练日志、冻结权重、逐实例CSV和后续失败诊断足够支持限定结论。缺少物理真值等事项可直接作为局限，不以本任务新增研究补齐。
3. **5.3、5.4、5.5材料最充分**；5.6有完整指标与失败证据但最易混用版本。5.1的历史差异数据充分，受任务构成/采样合同影响；5.2缺少认证共同物理语义，恰是问题定义的限制，不需虚构条件补足。
4. **不能说统计GMM潜力已充分挖掘**。责任度确实已用于统计分解，而分阶段先验、分量信息、保留的候选多解尚未作为Translator概率监督利用。这里只确认可用信息与实施缺口；没有证据证明软监督必然更好。C25否决独立潜坐标间直接OT，不能否决统计GMM探针构造。
5. **Dual-VAE完成各域独立表示和域内重建；Translator完成有界伪配对上的候选跨域映射**。二者不提供天然公共潜坐标，不保证Natural支持覆盖，也没有物理配对真值。C13仅修Real幅值条件路径，C27仍使用原C3双VAE，不可合并成同一升级模型。
6. **初始跨域重建未通过原冻结C0联合验收**。本轮由已有Validation CSV复核：原C3映射（C11-F复现）联合1/11，C27联合2/11；两者D均11/11。C3最终报告的1/11来自另一历史开发Test角色，不能以它替代Validation。C23的6/11、C24的2/11都是Real自重建读出诊断。
7. **应正文保留**：C3主链、C4覆盖/监督歧义、C13/C23目标侧读出限制、C24时序改善与质量退化并存、C27专项与联合口径区别。C5/C6用于解释配对限制；C7–C9压缩为物理读出归因，不能另写一条已成功迁移路线；C10/R1、C25/C26及P28宜短述或汇入限制表。
8. **建议8000–9000 TeXcount，中心8500**。按本轮七节预算非平均分配，见结构报告。不是本轮已写字数，也不靠罗列全部实验凑篇幅。
9. **第五章到初始潜映射及其局限为止**。P44共享向量场、P45梯度路径、P46–P48质量评价、P49/P50对抗及退化、P51可信度NO-GO留第六章。K为Euler积分步数，不是对抗训练轮数。P52/P53未执行。
10. **核心证据缺口仍存在，但不阻断诚实写作**：Real硬件映射与同步配对、统一共同条件、Natural的正确Real目标、独立新盲验、真实任务收益均未获认证；因此不能写“实现物理精确迁移”“全部11联合通过”“对机器人成功率有提升”。

## 本轮实际复核范围

只读代码、已有Train/Validation配对数组及字典、CSV、注册表和模型Hash。未加载Test/Holdout样本或预测文件，不访问服务器，不运行模型推理、训练或物理仿真。历史报告中的Test汇总只用于辨认结果角色，不用来挑模型/配置，不另行复算Test。

直接读取paired_train/validation各sim与real数组，确认1200/240个完整4×712窗口、finite、非负及各自数值唯一；字典480行、16 Patch、160种登记放置后初态指纹。来源CSV重计：Train1200源/566Trial/30Session，Validation240源/106Trial/4Session；两组机器人reset各仅一种，19种放置状态和17种拓扑跨组复用。**1440数值窗口不等于1440独立Root。**

核对原C0全部11实例、Scaler及C3三个转换权重实际SHA256与冻结登记相符；C27验收包的Real/Sim VAE和GRU权重亦与对应源一致。逐实例重算既有CSV中BA、D与联合判据，并由混淆矩阵核对BA；没有重新推理或拟合AUC。数字选择器、Seed、数据角色、分母及允许表述见claim_cards.csv。

## 写作时保持的三条区分

统计GMM的索引空间不是VAE潜空间；独立Encoder latent维数相同不是共同语义坐标；被冻分类器判为Real不是分布质量与输入结构同时通过。全局稀疏率接近Real也不意味着Taxel激活位置一致。

审计全过程与代码起止行、参数来源、Hash见附属JSON。L1报告记载、L2直接复核和UNKNOWN分别保留；本轮不产生L3证据。


## 路径简称（各表中的相对文件名以此为根）

- **C3**：`outputs/tactile_p43_c3_dictionary_inverse_c0_2026-11-16/`。
- **C4**：`outputs/tactile_p43_c4_root_cause_audit_2026-11-16/`。
- **C13**：`outputs/tactile_p43_c13_amplitude_context_repair_2026-11-18/`。
- **C23**：`outputs/tactile_c23_real_reconstruction_c0_2026-11-18/`。
- **C24**：`outputs/tactile_c24_temporal_amplitude_repair_2026-11-18/`。
- **C25**：`outputs/tactile_c25_latent_gmm_ot_feasibility_2026-11-18/`。
- **C26**：`outputs/tactile_c26_shared_frozen_encoder_2026-11-18/`。
- **C27**：`outputs/tactile_c27_c3_route_improvement_2026-11-18/`。
- **P39**：`outputs/tactile_p39_domain_decomposition_2026-11-15/`。
- **GMM**：`outputs/tactile_gmm_dual_vae_2026-11-16/`。

证据：L0仅定位；L1历史报告/配置声明；L2本轮直接核对源代码、指定Train/Validation数组、CSV及Hash；不执行L3。全部实际读取文件及SHA256见`audited_sources.json`；函数起止行见`source_code_index.json`。

## 双域表示和Translator的实际训练合同

C3/models.py的Encoder接收[B,4,712]，拼接精确正值Mask与log1p(x)/encoder_scale形成每帧1424维，经Linear1424→128、GELU、LayerNorm和GRU128，分别输出4×64的mean、logvar（后者限[-8,4]）。训练以mu+exp(logvar/2)·epsilon重参数，推理取posterior mean。两个域模型分别创建、分别拟合尺度和训练，不共享参数。

Decoder按帧自回归：前帧Mask的32维嵌入（首帧BOS）与当前64维latent一起进入GRUCell96→128；Mask头输出712logits，推理以logit≥0作MAP。Amplitude以128维隐状态与当前Mask的32维嵌入为条件，为每Taxel输出两个Gamma分量的混合logits/shape/rate；推理取混合均值乘Mask。当前C3已经是Mask自回归机制，不能照搬更早阶段“每帧独立Bernoulli”诊断。

VAE损失为Mask BCE与正值Gamma-mixture NLL（每窗按正值数归一化）加0.001 KL。NLL包含positive_scale的Jacobian，似然数值可为负，不能用其符号判断训练失败。训练NLL使用目标Mask上下文，部署自由运行使用预测Mask，C13专门修复其中的幅值条件差异；Teacher Forcing损失不能当自由输出质量。

|模块|Seed|实际Epoch/最佳Epoch|Steps|参数量|训练来源|
|---|---:|---|---:|---:|---|
|C3 real_vae|4301|45/30|3645|1094232|5153 RealTrain|
|C3 sim_vae|4302|45/30|5715|1094232|4049 NaturalTrain+1200 PairedTrain|
|C3 translator|4303|45/30|855|181824|1200 PairedTrain→对应Real目标|

Real每Epoch81step；Sim每batch32Natural+32Paired、每Epoch127step；Translator batch64、每Epoch19step。Sim混合采样重复遍历Paired并补足Natural批，完整覆盖不等于每个样本恰好访问一次；原高级索引计数纠正不改变训练权重或模型。C3三个模块均45轮、按额外ep≥30限制只允许后期checkpoint，均选30；Real历史最低Validation NLL出现在第4轮，早期权重未保存，不能回溯声称其分类成绩会更好。

Translator是两层GRU64→128加Linear128→64，181824参数。两个VAE全部冻结后，以Paired Sim的Sim Encoder posterior mean监督到对应Real Encoder的mean，L=Huber(T(z_s),z_r)+0.1·NLL(D_r(T(z_s)),x_r)。冻结Decoder不等于切断对输入latent的梯度；只有Translator更新。部署链是Natural processed→Sim Encoder mean→GRU→Real Decoder→4×712；不使用Real窗口、GMM、探针、域标签或Sim Decoder生成最终输出。

**独立潜坐标并不使配对监督Translator在数学上无效**：它恰是在学习两套坐标之间的函数。被C25阻断的是未证明公共坐标就直接对两套latent算欧氏/W2并做OT，不是Huber监督本身。映射可靠性仍依赖伪配对是否携带可辨识信息。

C4/translator_paired_error.csv显示Paired Train/Validation Huber约0.25565/0.32592，优于均值参考，说明学到了一定配对关系；Natural没有正确Real目标，不能给其latent RMSE。C4的近输入—远Real目标现象支持监督歧义风险，不是网络完全没训练的证据，也不是更大网络必然有效的证据。

C13不重建新架构，只训练decoder.current及decoder.amplitude共594512参数；Seed4313，实际18轮、最佳3轮、1458step，Real5153/780。Encoder、Mask、循环骨干及Sim VAE/Translator仍冻结。C23仅对这一版本已有Real重建输出做冻结C0读出。C24延续同一最小参数集合加保留帧增量损失，未得到无损改进。

C4的Sim positive_scale=1e−7来自NaturalTrain+PairedTrain正值中位数8.78499e−9触发下限；Encoder实际采用log1p(x)/0.04088746，不能把似然缩放当Encoder输入直接放大。NaturalTrain与PairedTrain正值中位相差约七数量级，存在数值条件风险，但没有受控证据证明它是唯一或主要根因。完整量纲、Jacobian和极端值记录见C4/scale_formula_audit.json、amplitude_scale_audit.csv。

补核：已直接以CPU、weights_only=True读取三个C3与C13 checkpoint元数据及张量形状，C3所存Epoch均30；C13仅6个current/amplitude张量改变。未构造或运行模型，见checkpoint_metadata.json。

## 附录 CH05_C0_PROTOCOL_AND_METRIC_AUDIT.md

来源 docs/writing_audit/ch05_material_audit_v1_2026-11-20/CH05_C0_PROTOCOL_AND_METRIC_AUDIT.md。以下保留原审计版本及证据等级，本轮未重新执行模型或物理测试。

# 冻结C0协议与指标复核

## 1. PRIMARY与SECONDARY

PRIMARY是C3在**原Real Train5153窗/32Session及Natural Train4049窗/50Root**上训练后冻结的11个C0：Logistic、kNN；MLP/GRU/Transformer各Seed11/12/13。冻结前数据共9202训练窗；当前开发Validation为780Real/4Session、905Natural/10Root。所有C0用同一pooled Train的log1p均值/标准差（std下限0.05），坐标为4×712，不重排通道，不按域重拟合。

C3/code/c0.py第15–16行给出标签与Scaler，c0/training_registration.json登记架构、epoch与Hash；c0/frozen.json列11实例和权重、kNN参照及ScalerHash。本轮逐文件Hash核对通过。常规深度预算20–100Epoch、patience15、AdamW lr1e-3/wd1e-3；原CPU续训路径记录保留，不能假定所有模型都在同一设备完成。

Real=1、Sim=0，概率p为Real分数，判定p≥0.5。common.metrics来自P37/code/common.py第23–27行：BA=(RecallReal+RecallSim)/2；AUC用正类Real的平均秩统计，平分数使用average rank；D=1−2|BA−0.5|。原门槛BA∈[.45,.55]、AUC∈[.475,.525]、D≥.9。BA门槛与D门槛数学等价，不是两份独立证据。AUC<.5不能改为1−AUC参加正式验收。

点估计为窗口级的类平衡BA及窗口分数AUC，并非Session/Root等权宏指标；训练时分组平衡Loss不能代替评价端的组平均。Bootstrap才按既定Session/Root分组重采样。

混淆矩阵行为实际0/1、列为预测0/1：[[Sim判Sim,Sim判Real],[Real判Sim,Real判Real]]。C23/C24中负类实际是重建Real，名称是读出诊断标签，不能将其重新命名为Natural。

SECONDARY是在Real与迁移Sim上重新拟合的Probe。P37/P39的表示分解与C14的freshly_trained结果属于这种问题，不能替代PRIMARY。特别核对C14/probe_metrics.csv，frozen_C0为False；C13原冻结结果另在`outputs/tactile_c13_frozen_c0_validation_2026-11-18/metrics.csv`，已与C23历史对照逐值交叉核对。

## 2. 结果角色与可比性

|结果|负类来源/分母|联合通过|可支持结论|
|---|---|---:|---|
|C0原始Validation|905 Natural原始 vs780 Real|0/11|原域分类能力强，不是转换成绩|
|C3原GRU在C11-F复现|同905 Natural迁移 vs780 Real|1/11|初始转换未完成联合验收|
|C13修幅值后Natural|同905 Natural迁移 vs780 Real|1/11|此幅值修复没有带来全联合通过|
|C23|780重建Real vs同780原Real|6/11|目标侧读出能力改善但仍不完整；非迁移6/11|
|C24|同780重建Real vs同780原Real|2/11|目标侧最小时序修复不足，不能当Natural下降|
|C27|同905 Natural迁移 vs780 Real|2/11；D11/11|D专项达标，原联合未达标|

C3原final_evaluation及报告中的“1/11、765个迁移窗口”等属于历史开发Test角色（Real628/3Session、Natural765/10Root），不是上表Validation。本轮不读这些Test数组、预测文件或重新计算其成绩。只从历史报告辨认其角色和已公开结论；不能因通过数巧合相同而混为同一试验。

C11-F是原C3冻结链路的Validation复现；本轮仅核验已有标量CSV，不新运行模型。C27仍用原C3 Real/Sim VAE，未换成C13修复版。C27验收包三个模型与源权重Hash匹配，scope文件明确AUC不纳入专项、原联合2/11、非新盲测。

## 3. 全部实例实际Validation结果

以下由原CSV读取并重算D及联合判定；BA同时用保存混淆矩阵复核，未重新拟合概率或AUC。每条原路径/Selector/Seed/分母见claim_cards.csv；完整混淆矩阵见validation_metric_recheck.csv。

### C13_Natural_Validation

来源：`outputs/tactile_c13_frozen_c0_validation_2026-11-18/metrics.csv`。筛选Validation。

|实例|BA|AUC|D|联合通过|
|---|---:|---:|---:|---|
|mlp_11|0.497436|0.571536|0.994872|否|
|mlp_12|0.498718|0.589597|0.997436|否|
|mlp_13|0.498077|0.601097|0.996154|否|
|gru_11|0.498718|0.187208|0.997436|否|
|gru_12|0.498718|0.191583|0.997436|否|
|gru_13|0.498718|0.308620|0.997436|否|
|transformer_11|0.497436|0.266441|0.994872|否|
|transformer_12|0.496154|0.236963|0.992308|否|
|transformer_13|0.498077|0.675462|0.996154|否|
|logistic|0.498718|0.658306|0.997436|否|
|knn|0.498629|0.497752|0.997259|是|

### C0_Original_Validation

来源：`outputs/tactile_p43_c3_dictionary_inverse_c0_2026-11-16/c0/metrics.csv`。筛选Validation。

|实例|BA|AUC|D|联合通过|
|---|---:|---:|---:|---|
|mlp_11|0.986939|0.989295|0.026123|否|
|mlp_12|0.988221|0.988649|0.023559|否|
|mlp_13|0.987027|0.988466|0.025946|否|
|gru_11|0.985458|0.995523|0.029083|否|
|gru_12|0.985458|0.990963|0.029083|否|
|gru_13|0.986011|0.992613|0.027978|否|
|transformer_11|0.986939|0.996029|0.026123|否|
|transformer_12|0.986762|0.986218|0.026477|否|
|transformer_13|0.988685|0.981678|0.022631|否|
|logistic|0.982696|0.994087|0.034608|否|
|knn|0.994210|0.998078|0.011581|否|

### C3_Natural_Validation_C11F

来源：`outputs/tactile_p43_c11_latent_support_audit_2026-11-17/probe_metrics.csv`。筛选Validation且group=F。

|实例|BA|AUC|D|联合通过|
|---|---:|---:|---:|---|
|mlp_11|0.497436|0.591571|0.994872|否|
|mlp_12|0.498718|0.598765|0.997436|否|
|mlp_13|0.498077|0.610894|0.996154|否|
|gru_11|0.498718|0.239559|0.997436|否|
|gru_12|0.498718|0.237257|0.997436|否|
|gru_13|0.498718|0.383622|0.997436|否|
|transformer_11|0.497436|0.282288|0.994872|否|
|transformer_12|0.496154|0.217189|0.992308|否|
|transformer_13|0.498077|0.698591|0.996154|否|
|logistic|0.498718|0.682604|0.997436|否|
|knn|0.501944|0.500536|0.996111|是|

### C23_Real_reconstruction

来源：`outputs/tactile_c23_real_reconstruction_c0_2026-11-18/metrics.csv`。筛选Validation。

|实例|BA|AUC|D|联合通过|
|---|---:|---:|---:|---|
|mlp_11|0.498077|0.508804|0.996154|是|
|mlp_12|0.498718|0.493263|0.997436|是|
|mlp_13|0.498718|0.495975|0.997436|是|
|gru_11|0.498718|0.467295|0.997436|否|
|gru_12|0.500641|0.446688|0.998718|否|
|gru_13|0.500000|0.482736|1.000000|是|
|transformer_11|0.497436|0.466189|0.994872|否|
|transformer_12|0.497436|0.433461|0.994872|否|
|transformer_13|0.501282|0.344831|0.997436|否|
|logistic|0.499359|0.491561|0.998718|是|
|knn|0.499359|0.494876|0.998718|是|

### C24_Real_reconstruction

来源：`outputs/tactile_c24_temporal_amplitude_repair_2026-11-18/metrics.csv`。筛选Validation。

|实例|BA|AUC|D|联合通过|
|---|---:|---:|---:|---|
|mlp_11|0.500641|0.541169|0.998718|否|
|mlp_12|0.500000|0.536326|1.000000|否|
|mlp_13|0.500641|0.535856|0.998718|否|
|gru_11|0.500000|0.322286|1.000000|否|
|gru_12|0.507051|0.334713|0.985897|否|
|gru_13|0.506410|0.339905|0.987179|否|
|transformer_11|0.498077|0.370702|0.996154|否|
|transformer_12|0.500641|0.330611|0.998718|否|
|transformer_13|0.503205|0.509030|0.993590|是|
|logistic|0.501923|0.558041|0.996154|否|
|knn|0.503205|0.501338|0.993590|是|

### C27_Natural_Validation

来源：`outputs/tactile_c27_c3_route_improvement_2026-11-18/metrics.csv`。筛选Validation。

|实例|BA|AUC|D|联合通过|
|---|---:|---:|---:|---|
|mlp_11|0.498541|0.600164|0.997082|否|
|mlp_12|0.498718|0.630157|0.997436|否|
|mlp_13|0.499734|0.617238|0.999469|否|
|gru_11|0.498718|0.571915|0.997436|否|
|gru_12|0.511978|0.487958|0.976045|是|
|gru_13|0.511425|0.548114|0.977150|否|
|transformer_11|0.497988|0.357940|0.995977|否|
|transformer_12|0.499469|0.307241|0.998938|否|
|transformer_13|0.503602|0.643598|0.992796|否|
|logistic|0.501480|0.673062|0.997039|否|
|knn|0.506364|0.509993|0.987272|是|

## 4. Bootstrap和解释边界

旧C0开发指标与分组Bootstrap不构成全新盲测；C3的既有Test结果也已公开。C23/C24原与重建对应同一4个Session，Bootstrap必须同源成对重采样，不能当8个独立Session；仅4组的推断能力有限。本轮未新运行Bootstrap。

D高时若两域大多被判Real，BA会靠近0.5，但AUC仍可保留显著排序差异；这不是阈值需要被放宽的理由。高D、输出finite、输出数值不同和Patch总量接近均不足以单独证明完整迁移。P28 Real-only grouped-CV反映Session漂移，不是当前冻结C0的理论可达上界。


## 路径简称（各表中的相对文件名以此为根）

- **C3**：`outputs/tactile_p43_c3_dictionary_inverse_c0_2026-11-16/`。
- **C4**：`outputs/tactile_p43_c4_root_cause_audit_2026-11-16/`。
- **C13**：`outputs/tactile_p43_c13_amplitude_context_repair_2026-11-18/`。
- **C23**：`outputs/tactile_c23_real_reconstruction_c0_2026-11-18/`。
- **C24**：`outputs/tactile_c24_temporal_amplitude_repair_2026-11-18/`。
- **C25**：`outputs/tactile_c25_latent_gmm_ot_feasibility_2026-11-18/`。
- **C26**：`outputs/tactile_c26_shared_frozen_encoder_2026-11-18/`。
- **C27**：`outputs/tactile_c27_c3_route_improvement_2026-11-18/`。
- **P39**：`outputs/tactile_p39_domain_decomposition_2026-11-15/`。
- **GMM**：`outputs/tactile_gmm_dual_vae_2026-11-16/`。

证据：L0仅定位；L1历史报告/配置声明；L2本轮直接核对源代码、指定Train/Validation数组、CSV及Hash；不执行L3。全部实际读取文件及SHA256见`audited_sources.json`；函数起止行见`source_code_index.json`。

## 5. 目标读出和替代路线的限定机制结果

C24/Real_C13_C24_structure.csv在同780 Real窗上：C13配对L_temporal=0.0028149674，C24=0.0016136414，按1−C24/C13计算约42.68%降低；MSE从0.026319602升至0.027157449（约+3.18%）。Mask逐位不变的登记与IoU0.51171548一致，但不能仅由IoU相等反推逐位相同。平均绝对帧变化0.0055292053→0.0025255096，Real为0.00063119946，约8.76×→4.00×；P95和P99下降伴样本差异收缩，联合通过6→2。C24/stage0.json确认四帧按原保留完整帧顺序、未跨Trial/Stage，Real并非均匀20Hz；这是索引增量一致性，不是物理速度误差。

C25/coordinate_gate.json、decision.json：两个独立4×64表示不能直接共坐标比较，cross-native距离与OT门槛未通过。文件gmm_model_selection.csv、ot_plan_audit.csv存在不代表已实际拟合/求解；状态为NOT_EVALUATED。其限制不否定C3受监督Translator的坐标映射。

C26/decision.json、C0_complete.json：共享C13 Encoder建立共同数值坐标，不提供共同物理语义；输出输入保持条件失败后停止，C0新推理0次、joint_pass_count=null，不写0/11。

C10-R1/decision.json与paired_metrics.csv：Seed11，PairedVal1200/240中的240验证窗，GRU latent MSE0.7525827、decoded MSE0.08118970、IoU0.4966360；v-prediction八个单样本误差均值为1.1580479、0.05348208、0.4879714。latent误差更大、解码MSE变小而IoU略低，预注册的三项共同改善门槛未通过；不选择best-of-K。八样本平均输出仅诊断，不代表单次MAP生成。原epsilon实验爆炸与v采样稳定性改善分开解释；该固定配置停止，不泛化为所有扩散模型无效。本轮不加载任何Natural Test，R1历史亦无Natural/C0评价。

C7–C9的连续场、Taxel积分与处理诊断只解释空间可分辨性，不是新Translator成绩。C9已有29多接触执行、330 Patch帧归因至25命令配置/16放置状态/1reset，Root独立性UNKNOWN；连续支持与最终processed的四连通指标不同，不把多帧当独立样本。具体采用哪张图须另核实其物理量单位和来源，不混入原C3触觉分布主表。

## 附录 CH05_GMM_PSEUDOPAIR_AUDIT.md

来源 docs/writing_audit/ch05_material_audit_v1_2026-11-20/CH05_GMM_PSEUDOPAIR_AUDIT.md。以下保留原审计版本及证据等级，本轮未重新执行模型或物理测试。

# GMM统计伪配对专项审计

## 1. 三种不同对象

- 早期GMMRenderer：GMM目录code/gmm.py::GMMRenderer将索引空间核直接重分配到Sim Patch，尽量保留Patch代理总响应。它属于数学响应重建分支，不能用来解释C3的物理探针数据来源。
- **C3统计伪配对**：Real窗口→统计分量→字典检索→探针控制→实际MuJoCo接触→原生touch及信号处理→保存Sim窗口。本章主链采用此分支。不是直接把高斯数值写入712D。
- **C25潜空间GMM-OT**：在独立Real/Sim Encoder输出间定义跨坐标代价的前提审计，前提未通过，未做跨域W2/OT/GMM稳定性验证。该NO-GO不等同于统计GMM无效。

## 2. 冻结GMM原始拟合与来源

实际拟合源为GMM/code/fit_gmm.py、gmm.py，不应仅凭早期P41阶段名称替代其实现。读取P37/train.npz中的Real、Stage、Session；每Patch正值P5定内部拟合阈值，未用Real Validation拟合。该阈值用于先验抽样，不是后验调C0的Mask阈值。

Patch坐标由行列固定映到[-.5,.5]二维网格。每Session最多48个有效帧，每帧按正响应概率采样16个Taxel并减去该帧响应质心；合并至最多2048点、对Session池轮转抽样。拟合的是**质心相对的响应扩散偏移分布**，不是物理接触力/压力坐标，也不是完整712维联合概率。

自写EM拟合二维完整协方差GMM，K候选1/2/3，最多60迭代；初始化协方差加0.0025 I，更新加0.0004 I。BIC=-2 logL+(6K−1)log n。ALL/CLOSE/HOLD/LIFT各自拟合，样本不足回退同Patch ALL；按Session三折核总变差均值>0.25且K>1时回退K1。实际参数选中K如下，来自gmm_bic.csv：ALL为1个K2和15个K3；CLOSE、HOLD各2个K2及14个K3；LIFT为4个K2及12个K3。无K1最终选择。核稳定性是抽样索引先验的稳定性，不是硬件物理标定。

GMM原参数→集成P43副本→C3/gmm_parameters.npz的实际SHA256相同。C3直接取stage索引0即ALL，因此分阶段拟合虽存在，未用于该探针逆构造路径。

## 3. 字典、责任度、检索及物理链路

C3/code/dictionary.py：16Patch×5局部位置×3深度(0.25/0.5/1mm)×2姿态指令=480条件，球半径4mm，固定取32帧记录的第12–15帧。dictionary_manifest.csv重计只有160种放置后首帧状态指纹；姿态指令为0或0.0006，不能把条件数称独立Root。

C3/code/expand.py（pilot为inverse.py）逐Patch以四帧平均响应w_j评估冻结GMM责任度：r_jk∝π_k N(q_j;μ_k,Σ_k)，m_k=Σ_j w_j r_jk，中心为Σ_j w_j r_jk q_j /m_k。注意拟合阶段使用质心相对偏移、该逆构造在固定网格直接评估责任度；这是现行统计启发式，尚无证据认证为物理逆模型。

各Patch分量合并后按m_k从大到小只留最多5个。字典检索只用posture0、0.25mm且有非零响应的基元，按生成响应质心与目标分量中心的欧氏距离选最近位置。不是在所有姿态/位置/深度上进行无约束全局搜索。

深度初值np.interp(m_k, dictionaryPatchMass, depths)。四帧Patch总响应除以其均值形成depth_factors，并限于[0,2]作为物理指令因子。最多三次实际候选：检索、深度反馈、深度加一个site邻近修正；反馈倍率由(Real总响应/Sim总响应)^(1/0.7)并限[0.5,2]，基础命令限[0.1,1]mm。所有这些约束来自旧实现，不在本轮更改。

inverse_physics.py/physics.py::run、reset经mocap目标与自由球weld驱动实际刚体碰撞；sensor.read取得native/processed并保存Episode。source/sensors/tactile/dex_hand.py::augment_spec→_add_touch_sensor→bind→read_raw读mjData.sensordata，再经signal_processing.process。native法向标量与processed无量纲量不同；没有Flex硅胶形变、真实压力场或真实Taxel剪切分量。

## 4. 匹配准入并非完整触觉对应

matching.py::inherited_metrics逐帧计算16Patch总响应归一化比例的Cosine，再平均四帧；在Real总响应主Patch上计算Sim质心与“Real质心+冻结GMM混合均值”锚点距离（双方活跃帧均值）；计算Sim协方差到冻结GMM混合协方差的平均Frobenius误差。

通过门槛固定为Cosine≥0.8、质心距离≤0.2、协方差误差≤0.1且非零；结构代价为1−Cosine+距离+协方差误差，最多候选中取其最小且过门槛者。早期平均窗口评分另行封存，不作为正式配对准入。

这些只限制部分统计摘要，既不认证逐Taxel物理对应，也不保证完整Real latent可由Sim确定恢复。一个目标最终只留一个最佳窗口，seen及seen_real避免有效数值重复。1200/240是有效统计伪配对窗口数，不是1200/240物理主体。

## 5. 覆盖与饱和的直接证据

C4/paired_source_inventory.csv重计Train/Validation各机器人reset只有1种；19个放置后状态、17种拓扑跨组重叠，但Real源/Trial/Session和完整Real/Sim数值Hash无直接交叉。没有据此证明全局无泄漏，也不能称验证是全新物理初态泛化。

C4/inverse_control_saturation.csv重计Train基础命令到1mm为5968/6000=99.4667%，Validation为1197/1200=99.75%。这不是所有完整配置完全一样：四帧profile仍可不同，命令深度也不等于实际变形。processed两域数值未先建立共同量纲，直接插值易触及边界。

同一Sim Encoder下，排同Root后NaturalVal→NaturalTrain原始距离中位4.48091，NaturalVal→PairedTrain为14.73386；PairedVal→PairedTrain仅0.02163，允许同Root时0.007826。参考Train标准化/白化及Cosine也应与域内参照并报（见distance_summary.csv），不把绝对距离或密度比写成百分比覆盖率。

C5在可标定范围将基础命令饱和降为0，但完整固定目标Train有效32/48→19/48、Val10/12→8/12；20个位置缺乏对应标定曲线，不能把差距全归深度。C6实际仅1个Train目标形成可执行多球位置修正，29个沿用S0；S2与Validation空间候选未执行。因此不能说空间优化已被充分试验并证明不可能。

## 6. GMM能力使用清单

|状态|可核实内容|证据与边界|
|---|---|---|
|已用|混合权重、二维均值、完整协方差、软责任度、分量响应质量、分量中心、混合矩和统计匹配门槛|fit_gmm.py/gmm.py、expand.py、matching.py；不是纯粹完全无GMM的硬最近邻|
|已有信息但未进入现行监督|已拟合的分阶段参数（C3只取ALL）；目标完整分量及其质量；失败/备选物理候选及匹配得分|inverse_gmm_*.json、候选Manifest和代码；可以证明有这些记录，未证明利用它们的收益|
|已计算但被压缩|软责任度先用于分量质量，再top5、硬字典位置和单一最佳输出；完整逐Taxel责任矩阵未作为Translator输入或损失权重保存使用|expand.py及pipeline_cpu.py：训练只读paired sim/real，不读分量权重/条件ID|
|未来设想，未验证|质量加权/多解概率监督、条件多模态对应、更密空间与加载字典、随机传输|不新增训练任务、不声称已实现；C25不能为这些提供正面验证|

**判断：统计GMM尚未被穷尽，但扩大其利用并不能绕过字典支持、加载可辨识性、Real Decoder泛化及共同物理条件缺口。** 本轮不实现任何新算法。


## 路径简称（各表中的相对文件名以此为根）

- **C3**：`outputs/tactile_p43_c3_dictionary_inverse_c0_2026-11-16/`。
- **C4**：`outputs/tactile_p43_c4_root_cause_audit_2026-11-16/`。
- **C13**：`outputs/tactile_p43_c13_amplitude_context_repair_2026-11-18/`。
- **C23**：`outputs/tactile_c23_real_reconstruction_c0_2026-11-18/`。
- **C24**：`outputs/tactile_c24_temporal_amplitude_repair_2026-11-18/`。
- **C25**：`outputs/tactile_c25_latent_gmm_ot_feasibility_2026-11-18/`。
- **C26**：`outputs/tactile_c26_shared_frozen_encoder_2026-11-18/`。
- **C27**：`outputs/tactile_c27_c3_route_improvement_2026-11-18/`。
- **P39**：`outputs/tactile_p39_domain_decomposition_2026-11-15/`。
- **GMM**：`outputs/tactile_gmm_dual_vae_2026-11-16/`。

证据：L0仅定位；L1历史报告/配置声明；L2本轮直接核对源代码、指定Train/Validation数组、CSV及Hash；不执行L3。全部实际读取文件及SHA256见`audited_sources.json`；函数起止行见`source_code_index.json`。

## 附录 CH05_54_MODEL_ARCHITECTURE.md

来源 docs/writing_audit/ch05_54_material_audit_v1_2026-11-21/CH05_54_MODEL_ARCHITECTURE.md。以下保留原审计版本及证据等级，本轮未重新执行模型或物理测试。

# Dual-VAE结构与完整数据流

代码根C3：`outputs/tactile_p43_c3_dictionary_inverse_c0_2026-11-16/code/`。L2依据为models.py、pipeline_cpu.py、inference.py及实际Checkpoint张量键/形状；未构造模型或运行forward。本轮静态读取见checkpoint_metadata.json、code_locations.json。

## 1. 双域对象与数据角色

pipeline_cpu.py第27–28、53行分别调用train_vae，分别实例化DomainVAE、创建AdamW及优化器状态。两个对象没有共享Encoder、Decoder、尺度buffer或联合训练损失。构造类相同，参数独立；每个模型1,094,232参数，其中Encoder298,240、Decoder795,992。两个Encoder都给出4×64的mean/logvar，不等于同一语义坐标。

Real VAE仅用Real Train。Sim VAE用Natural Sim Train与5.3构建的Paired Sim Train，二者进入**同一个Sim Encoder/Decoder**。Sim VAE自重建目标仍是对应Sim输入，不把对应Real窗口混作Sim自重建标签。Paired的Real目标只在后续Translator阶段提供跨域监督。

```mermaid
flowchart TB
  subgraph R[Real VAE：独立参数]
    R0[Real Train 5153窗] --> RI[Mask + log1p响应 / Real尺度]
    RI --> ER[Real Encoder]
    ER --> RM[mu_r与logvar_r：各4×64]
    RM --> RZ[训练重参数化 z_r]
    RZ --> DR[Real Decoder：目标Mask上下文]
    DR --> RL[Real自身BCE + 正值NLL + KL]
  end
  subgraph S[Sim VAE：独立参数]
    NS[Natural Sim Train 4049窗] --> SI[Mask + log1p响应 / Sim尺度]
    PS[Paired Sim Train 1200窗] --> SI
    SI --> ES[Sim Encoder]
    ES --> SM[mu_s与logvar_s：各4×64]
    SM --> SZ[训练重参数化 z_s]
    SZ --> DS[Sim Decoder：目标Mask上下文]
    DS --> SL[Sim自身BCE + 正值NLL + KL]
  end
```

两个训练分支间没有MMD、CORAL、GRL或共享Stage Head。两域标签、Session/Root和阶段名不作为该Encoder输入。不能混用早期4×32联合VAE、P40共享Encoder或其辅助头解释C3。

## 2. Encoder逐层合同（models.py第7–12行）

|步骤|输入→输出|实际操作|
|---|---|---|
|原输入|[B,4,712]|非负processed响应；4个保留帧索引|
|激活结构|[B,4,712]|M=1[X>0]，不是人为调阈值后的Mask|
|幅值输入|[B,4,712]|log1p(X)/s_enc；s_enc是域内Train拟合的单一标量，不减均值|
|拼接|[B,4,1424]|Mask在前、幅值在后|
|Linear|1424→128|对各帧特征作用|
|GELU、LayerNorm|[B,4,128]|LayerNorm(128)；它与输入Scale是不同机制|
|GRU|128→128|单层、单向；Checkpoint只有l0，无reverse权重；输出全部4帧，不只取末隐状态|
|Mean头|128→64|每帧mu，[B,4,64]|
|Logvar头|128→64|每帧logvar，再clamp至[-8,4]|
|训练采样|[B,4,64]|z=mu+exp(logvar/2)·epsilon，epsilon为randn_like(mu)|

Encoder没有传入跨窗hidden state；每个4帧窗口独立开始，不构成对整个Episode的持续记忆。GRU的时间输入是帧序号，不含真实时间间隔；不能由结构本身证明已对齐Real不等间隔采样与Sim 20Hz。

**latent维度**：64是每帧维数，4×64是每窗表示；把距离诊断中的展平256维写成模型256维单帧latent是不准确的。

```mermaid
flowchart LR
  X[4×712 processed] --> M[精确正值Mask]
  X --> A[log1p / s_enc]
  M --> C[拼接4×1424]
  A --> C
  C --> L[Linear1424→128]
  L --> G[GELU]
  G --> N[LayerNorm128]
  N --> R[GRU128→128]
  R --> MU[Mean64]
  R --> LV[Logvar64 + clamp]
  MU --> Z[训练采样 / 显式取mean]
  LV --> Z
```

## 3. Decoder逐层合同（models.py第13–28行）

每个窗口h初始化为零[B,128]。BOS为可学习32维参数（初始化零），不是外部阶段标签。t=0用BOS；t>0对上一帧Mask施加Linear712→32及GELU。该32维上下文与当帧z_t的64维拼接，经GRUCell(input96,hidden128)递推。

|模块|形状/参数|作用|
|---|---|---|
|previous|Linear712→32 + GELU|上一帧Mask上下文|
|BOS|可学习32维|每窗首帧上下文|
|cell|GRUCell96→128|时序递推|
|mask|Linear128→712|每Taxel一个Mask logit|
|current|Linear712→32 + GELU|当帧完整Mask上下文|
|amplitude|Linear160→128、GELU、Linear128→4272|128维h拼当帧32维Mask，输出712×6|
|Gamma参数|reshape[B,712,6]后split(2)|各2个mix logits、shape、rate|
|参数合法化|mix softmax；shape/rate softplus+float dtype eps|两分量均为正值Gamma分布|
|读出|hard Mask × s_pos Σω·shape/rate|MAP激活+幅值混合均值；不是Gamma抽样|

```mermaid
flowchart TB
  Z[z_t 64维] --> JOIN[拼接96维]
  PREV[BOS或前一帧Mask嵌入32维] --> JOIN
  JOIN --> CELL[GRUCell + h前态]
  CELL --> H[h_t 128维]
  H --> LOGIT[Mask logits712]
  LOGIT --> MP[训练用真实Mask / 部署用MAP Mask]
  MP --> CM[当前Mask嵌入32维]
  H --> AMP[拼接160维 + Amplitude MLP]
  CM --> AMP
  AMP --> LAW[2分量权重、shape、rate]
  LAW --> MEAN[乘positive_scale的混合均值]
  LOGIT --> HARD[logit大于等于0]
  HARD --> OUT[Mask×均值：当帧712D]
  MEAN --> OUT
  MP --> NEXT[送下一帧previous分支]
```

图中“训练用真实Mask”表示C3 NLL的上下文，不是训练没有预测Mask：Mask logits仍按BCE训练；run(z,target)内部还形成hard读出作有效性检查，但这不是其重建NLL的上下文来源。

### Mask的依赖边界

Mask在**时间上自回归**，上一帧整幅Mask影响下一帧h；不是早期逐帧独立Bernoulli。给定h_t时，当前帧712个logit的似然仍按Taxel因子化Bernoulli/BCE，没有Taxel内逐点自回归或明确空间邻接图。共享latent/隐状态可带来边际依赖，不应写成已实现完整物理空间联合分布模型。

### Amplitude与Mask的条件关系

Amplitude条件不仅有h_t，还包含当前完整712维Mask的嵌入，因此不是对每个Taxel独立做全局分位数匹配。两分量Gamma允许正值响应形状更灵活，但分量数2不保证分布必有两个峰，更不表示两种已认证接触模式。

推理hard=(logit>=0)，等价于sigmoid概率>=0.5。输出只在预测Mask为1处为正，没有人为再截断正值幅度；run检查finite/非负，异常时抛错。logvar截断和shape/rate数值下限是参数约束，不能误称为输出幅值截断。

## 4. 训练、验证损失与部署不是同一调用

- 训练：pipeline_cpu.py第39行model(x,sample=True)，随机latent；Decoder.nll显式传target，前帧与当帧条件Mask都是真值。
- 每Epoch监控Train/Validation：第21–26行model(x,sample=False)，latent取mu，但仍调用teacher-forced NLL。
- 自由重建/部署：posterior_mean或Encoder输出mu，再deterministic_decode(z)，run(z,target=None)使用预测前帧/当前Mask，输出四帧混合均值。
- **model.eval()本身不会自动使forward取mean**：DomainVAE.forward默认sample=True，实际取mean由显式sample=False或posterior_mean接口保证。

因此，teacher-forced验证Loss不等于自由运行重建误差；同域重建也不证明跨域映射。C13与C24具体变化见版本报告，不能回填到原C3架构中。

## 附录 CH05_54_LOSS_AND_TRAINING.md

来源 docs/writing_audit/ch05_54_material_audit_v1_2026-11-21/CH05_54_LOSS_AND_TRAINING.md。以下保留原审计版本及证据等级，本轮未重新执行模型或物理测试。

# 实际损失函数、尺度与训练合同

本报告公式仅定义代码已实现的量。C3根：`outputs/tactile_p43_c3_dictionary_inverse_c0_2026-11-16/`，模型为code/models.py，训练为code/pipeline_cpu.py。数学归纳为L2代码核验，不是新增实验；数据字段见verified_facts.json及checkpoint_metadata.json。

## 1. 两个域各自的概率表示

对d∈{Real,Sim}、X∈R非负^(4×712)，令M_tj=1[X_tj>0]。Encoder输入为拼接[M,log(1+X)/s_enc,d]，两个域使用相同形式、各自参数与尺度，输出mu_d、ell_d∈R^(4×64)，ell限[-8,4]。

$$
 Z_d=\mu_d(X)+\exp\!\left(\frac12\ell_d(X)\right)\odot\epsilon,
 \qquad\epsilon\sim\mathcal N(0,I).
$$

这是给定窗口后的对角Gaussian后验重参数化（models.py第32–33行）。训练采样，确定性监控与读出用mu；没有以相同噪声或潜变量坐标绑定两域。

## 2. Mask时间条件与正值幅值

令h_-1=0，b_0=BOS，t>0时b_t=previous(M_ctx,t−1)，则

$$
 h_t=\operatorname{GRUCell}([z_t,b_t],h_{t-1}),\qquad
 P(M_t\mid z_{\le t},M_{<t})=
 \prod_{j=1}^{712}\operatorname{Bern}(M_{tj};\sigma(l_{tj}(h_t))).
$$

这表达时间自回归及给定隐状态的帧内因子化似然，不暗示逐Taxel空间自回归。C3训练nll时M_ctx是真实Mask，当帧Amplitude条件也是真实M_t；自由读出改为逐帧预测的hard Mask。

Amplitude头以[h_t,current(M_ctx,t)]生成每Taxel两组(eta_k,a_k,b_k)。omega=softmax(eta)，a,b=softplus(raw)+dtype eps，b是**rate**而非scale。以s=s_pos为Decoder正值单位尺度：

$$
 f_X(x\mid h_t,M_{{\rm ctx},t})=
 \frac1s\sum_{k=1}^2\omega_{tjk}
 \frac{b_{tjk}^{a_{tjk}}}{\Gamma(a_{tjk})}
 \left(\frac xs\right)^{a_{tjk}-1}
 \exp\!\left(-b_{tjk}\frac xs\right),\quad x>0.
$$

models.py第28行的实现是先用float64计算Gamma log density及logsumexp，再**减log(s)**，即正确的密度Jacobian。并非仅把目标除以s后忘记恢复概率密度单位。inactive位置先以1替代target再取log，最终由真实active Mask剔除，避免log0；这不是把真实零值改写为训练正值。

确定性自由输出（第22、26行）：

$$
 \widehat X_{tj}=\mathbf1[l_{tj}\ge0]\,
 s\sum_{k=1}^2\omega_{tjk}\frac{a_{tjk}}{b_{tjk}}.
$$

没有从Gamma或Mask分布随机抽样部署输出，也未设置输出幅值上限；混合均值与一次随机样本的语义不同。

## 3. 各损失的归约必须与代码一致

以下针对单窗n，T=4、J=712、D=64，N_+=Σ_tj M_tj：

$$
 L_{{\rm mask},n}=\frac1{TJ}\sum_{t,j}
 \operatorname{BCEWithLogits}(l_{tj},M_{tj}),
$$
$$
 L_{{\rm amp},n}=-\frac{\sum_{t,j}M_{tj}\log f_X(X_{tj})}{\max(N_+,1)},
$$
$$
 L_{{\rm KL},n}=\frac1{2TD}\sum_{t,d}
 \left[\mu_{td}^2+\exp(\ell_{td})-1-\ell_{td}\right],
$$
$$
 L=\frac1B\sum_{n=1}^B
 \left(L_{{\rm mask},n}+L_{{\rm amp},n}+0.001 L_{{\rm KL},n}\right).
$$

依据：models.py第28行BCE取mean((1,2))，正值NLL除每窗active数（最低1），第33行KL同样取mean((1,2))，pipeline_cpu.py第39行再对batch求平均。

**不能把KL写成未除4×64的标准逐维求和再直接沿用0.001**，否则有效权重相差256倍。这个损失也是按Mask全元素均值、正值数均值、latent元素均值组合的加权训练准则，不应无说明地称为严格未加权的窗口总ELBO。

NLL是连续密度负对数，密度可大于1，故NLL为负可以正常；不能将负NLL当作概率非法或训练失败。全零窗amp项为0，Mask项仍有效。正值按窗归一化，再均衡各窗，并非按整个batch全部正值统一平均。

## 4. 两域的尺度合同

pipeline_cpu.py第19–20、28行：

$$
 s_{{\rm enc},d}=\max(\operatorname{std}(\log(1+X_{{\rm fit},d})),10^{-3}),\qquad
 s_{{\rm pos},d}=\max(\operatorname{median}\{x\in X_{{\rm fit},d}:x>0\},10^{-7}).
$$

中位数仅对训练池中严格正值计算。若无正值，代码返回正值尺度1。std为所有训练元素的总体标准差；输入仅除std，不减均值、不按特征独立standardize。

|项目|Real VAE|Sim VAE|
|---|---:|---:|
|拟合池|5153 RealTrain窗|4049 NaturalTrain+1200 PairedTrain窗|
|encoder_scale（元数据）|0.14118273556232452|0.04088745638728142|
|positive_scale（元数据）|0.005002501420676708|1e−7|
|下限作用|正值中位数未触底|合并正值中位数8.784991401e−9触发1e−7下限|
|Validation参与拟合|否|否|

模型内部buffer为float32，元数据1e−7在buffer中为相应float32表示，精确值见checkpoint_metadata.json。两种尺度都不是C0的pooled log1p均值/逐特征标准差，不能混用；也不是Real、Sim共享的物理单位。

C4/amplitude_scale_audit.csv：NaturalTrain正值中位3.78344682e−11，PairedTrain为3.91502661e−4。正值数分别1,836,833和173,351。尺度拟合按汇合元素，而训练batch两类窗口1:1，权重口径不同。共享同一Sim尺度不意味着幅值已对齐；1e−7是Gamma目标单位尺度，不是Encoder直接放大器。下限大于未截底中位数，会减小相对该中位数的除法倍率，但动态范围仍大，不据此判定主因或擅改尺度。

## 5. C3实际训练与Checkpoint选择

|模块|Seed|窗口池|Batch/每Epoch Step|实际Epoch|Best Epoch|全部训练Step|所存Checkpoint Step|
|---|---:|---|---|---:|---:|---:|---:|
|Real VAE|4301|5153 Real|64/81|45|30|3645|2430|
|Sim VAE|4302|4049 Natural+1200 Paired|32+32/127|45|30|5715|3810|

两者参数量各1,094,232，AdamW lr0.001、wd0.0001，梯度范数上限5；实际CPU，2线程。Real训练全部参数；Sim另一次独立训练全部参数，不是Real权重继续训练。模型训练设备来源为model_device_registration.json和pipeline_cpu.py第11行，不混用C0设备切换记录。

每Epoch Real5153访问一次，45轮231885次；直接读取已有coverage计数，所有窗口各45次。Sim每Epoch两类各4064次、总8128次；45轮每类各182880次。Natural实际有15个补齐采样/轮，Paired重复循环以填满127个batch。修正后的coverage_exact.npz计数中Natural每窗45–49次，Paired每窗141–161次。均不是新增窗口或Root。

旧coverage计数因高级索引重复加法少计Natural2次、Paired21次，coverage_counter_audit.json保留旧值和更正。训练本身未改；本轮只读取已有更正文件，未重放采样或训练。

Validation角色：Real780窗/4Session；Natural905窗/10Root；Paired240窗，来自4个Real Session目标；Train的Real为32Session、755Trial，Natural50Root，Paired不能按1200视为独立Root（来源审计30个Real Session，机器人reset复用）。

Real选取Validation NLL+0.001KL最小；Sim选取NaturalVal与PairedVal这两项的各半均值。每Epoch的Train/Val日志均用posterior mean和Teacher Forcing重新计算，不是随机采样训练batch Loss的直接均值。

pipeline_cpu.py第45–50行额外要求epoch≥30才可存最优，patience15、最大100。两者最终最佳30且实际45；Real所有轮中更早的第4轮selection_loss更低，Sim为第26轮。不能把“训练至少30轮”当成必须剔除早期Checkpoint的验收要求；不能在本轮重选。早期权重未保存时，换它的自由重建/域评价为UNKNOWN。

Sim每Epochpaired mask/amp/KL分项未在history中完整保存，虽然selection计算使用了paired KL；不能从paired_NLL一列补造所有分项曲线。完整列名和所存第30/45轮记录见verified_facts.json。

## 6. C13/C24不是继续优化上述全VAE损失

C13仅对真实目标正值优化Gamma-mixture NLL，使用冻结mu、自由运行h及预测Mask缓存，不再更新Encoder、循环骨干、Mask或KL，也没有新增重参数化头；条件修复的训练对象是current和amplitude。

C24在同一正值NLL上增加L_temp=mean_(3×712)|diff log1p(Xhat)−diff log1p(X)|，仅继续更新这两组参数。其lambda=269.8845743604945由RealTrain初始0.1·mean|每窗NLL|/初始L_temp固定获得，不由C0或Validation调权重。**Checkpoint仍按Validation正值NLL选择，不按含时序项总损失选择**；固定18轮，最佳2轮，终点另存，不根据C0重选。

具体版本、参数和结果边界见CH05_54_VERSION_COMPARISON.md。C24增量是顺序保留帧差，不是按秒的物理时间导数。

## 附录 CH03_MATERIAL_AUDIT.md

来源 docs/writing_audit/ch03_material_audit_v1_2026-11-20/CH03_MATERIAL_AUDIT.md。以下保留原审计版本及证据等级，本轮未重新执行模型或物理测试。

# 第三章材料盘点与写作就绪性审计

日期：2026-11-20；阶段2，仅读取已有实现和产物，没有正文写作、代码修改、训练、物理重放或服务器任务。

## 决策摘要

**建议立即进入第三章正文写作，采用限定证据范围的初稿。** 预计现有材料可支撑约8000–8600 TeXcount的章节（篇幅规划判断，不是已写字数或自动统计结果）。3.2、3.4、3.5最充分；3.3完整碰撞/全路点预检查证据较弱，3.6缺少公平算法对照及指定14/127批次原件。完成一版合格初稿不需要新增实验；不把算法优越性或全物体Strict通过作为本章论点。

本轮阶段3尚未授权，当前交付不是正式正文。第二章实际已冻结为初稿，见thesis/releases/ch02_2026-11-20；任务书中“最后小修”属于状态描述差异，不影响本轮只读工作。

## 证据等级与主线

L0为仅定位；L1为报告/配置/汇总中的声明；L2为指定函数、原始文件或结果记录的直接核对；L3为重新运行验证。本轮未进行L3。对summary逐行重计可标L2文件统计，但其中的物理成功仍是历史声明，不升级为本轮重放。

研究主线是：对象几何和六驱动候选 → 几何优化与物理反馈细化 → 机械臂可达排序和局部腕姿态扩展 → 分段连续执行 → 独立Strict质量检查 → 任务专属示教后缀。各环节解决不同约束，不是同一指标逐级重复，也不是所有五任务共用一个完全相同的规划器。

## 3.1 任务定义与总体流程

GraspCandidate在source/grasping/contracts.py记录object_id、物体相对手部平移/旋转、六维actuator_fractions、接触点/法向/距离及指标。构造检查旋转正交、右手系、驱动fraction属于[0,1]；它是候选合同，不是执行成功证书。

executor.py::candidate_world_pose将物体相对候选转换为世界目标，并补偿手部安装旋转。execute_grasp构建Lift执行链，记录DemonstrationEpisode。Lift支撑搬移/堆叠的抓持前缀；Push主要生成接触推动而不要求先抓稳抬升；Nut采用抓持Bolt及固定Nut的任务专属逻辑，不应写成五任务均是同一Lift轨迹的直接复制。

可写候选、机器人目标、低层控制和任务结果四层定义。机械臂机构/触觉原理引用第二章，不重写；序列如何产生属于第三章，序列如何关联、去重、转换存储属于第四章。

## 3.2 多来源候选生成

|来源|实际职责与输入输出|项目地位|证据边界|
|---|---|---|---|
|GraspQP指标适配|物体点/法向、六驱动surrogate及种子；优化手平移、6D旋转参数、fraction logits，输出候选|进入graspqp_evolve入口，batch缺少源尝试时调用|复用官方GraspSpanMetricFactory；不称本人原创GraspQP或完整第三方系统复现|
|DexEvolve-style|候选群体，变异/交叉、接触修正、执行与扰动反馈，输出档案及优选Episode|进入相同入口，生成档案供后续腕姿态扩展|本项目适配实现；第三方子模块只读参考，不等同其Isaac版全部实验|
|Wrist Lattice|对源候选进行局部平移/旋转，实际RM75B IK排序，再有限执行生成模板|batch_grasp_edit的主要阶段|默认格点39，默认1cm/15度；这是搜索设置，不是独立Root数或成功数|
|MJWarp PPO|模板选择及六驱动编辑，作为条件性后续阶段|batch对未由lattice解决者调用；Top100登记2条RL_SUCCESS|可简述兜底，不扩成强化学习性能论文，不称2例证明优于格点|
|UltraDexGrasp|在已查source/tools/apps/configs和PIPELINE中未找到调用证据|UNKNOWN，不纳入本章主链|不能把UniDexGrasp、DexGraspNet或其他名称代替该模块|

GraspQP的目标除官方指标还含接触距离、穿透、桌面距离、平移漂移和驱动耦合项；优化变量与目标可据实际公式描述。hand_surrogate.py是六驱动到皮肤点轨迹的可微代理，schema和模型Hash需随版本说明。graspqp_adapter的旧closed-chain措辞不替代当前固定腱实现。

DexEvolve实际使用平移/旋转/驱动变异、位姿与手部组合交叉、密度或新颖性档案管理，并调用execute_grasp及可选MJWarp lifetime评价；不能把同一后端的lifetime、抓持成功与FINAL Strict混成同一个得分。

当前统一预算budget.py为64种子、150步GraspQP、执行12候选；进化种群24、每代12子代、16代，名义216次候选评价，档案Top6。它是当前默认预算，不代表所有历史样本实际运行这些预算。adapter构造默认steps=100与入口采用统一预算150并存，写作按调用层级区分。

没有已认证同对象/初态/预算/后端的多方法公平排行榜。Top100的分级路由统计不能替代GraspQP、DexEvolve和Lattice的独立消融。

## 3.3 机器人约束筛选

rank_candidates_for_scene对pregrasp与grasp两个目标连续求IK，恢复环境状态及控制器历史；排序score=20*最大位置残差+0.6*最大旋转残差+0.08*末端行程。预抓取沿候选手局部方向退让，不能忽略手安装变换。该静态排序临时放宽目标速度限制，与真正执行时的速度平滑不是同一配置。

templates.py按ExecutionConfig位置容差0.025m、方向容差0.22rad保留候选，再按编辑幅度和源执行跟踪误差排序并受模板/执行预算限制。默认local_wrist_lattice围绕源位姿作局部改变，不是将腕部绕物体整体旋转；可用示意图说明局部编辑与世界目标的关系。

**硬边界**：本轮已核验路径只证明两个目标的预检，不支持“Lift之前对整条轨迹所有路点完成IK和连续碰撞认证”。代码中的table几何惩罚、保守下降高度、接触监控和Strict桌面拒绝分属不同阶段，不构成通用连续碰撞规划器。全路点预检查完整产物及历史14物体失败类别清单仍UNKNOWN。

失败原因可从execute_grasp的pregrasp/approach残差、提前终止、hold无拇指对向接触、lift/verify失败追溯；batch还区分无抓取源、无可达模板、训练无进展等。没有候选级统一分母时不合并计算“各失败占比”。

## 3.4 连续轨迹与Strict

_run_pose_segment按当前末端状态到目标进行位置线性插值、四元数SLERP、手命令线性插值；smooth=True时采用3u²−2u³。控制器沿用前一目标配置和速度滤波，不能保证不存在分支跳变或宣称全局最优连续IK。第二章已给出DLS，本节仅说明初值、分段连接、限位及执行误差，不重新推导通用IK。

普通replay_grasp_trajectory加载低层controls，在Lift环境回放，按尾部最后成功且success_fraction≥0.8判断。Strict另检查末段最小/最终抬升、速度、角速度、皮肤接触/对向抓持比例、桌面接触和穿透。FINAL默认：抬升≥0.055m、速度≤0.10m/s、角速度≤0.10rad/s、尾段接触/抓持≥0.80、桌面比例≤0、尾段穿透≤0.003m；verify_tail=20、extra_hold=12。最大全程穿透被记录，但实际success判断使用tail_max_penetration，不能写成全程最大值硬门槛。

profiles.py仅将final profile布尔结果映射FINAL_VERIFIED/FINAL_REJECTED。生成脚本中的strict_execution变量名不是调用此最终验收器的同义词；必须读取result.profile和verification_status。

动作语义同样需区分：旧生成action含末端IK输入，Strict重放使用ctrl中的arm7+hand6位置命令。部分历史代码通过状态重置/终态恢复衔接任务，是否物理连续不能凭数组拼接推断。专家策略学习及闭环控制性能不是本章验收重点。

## 3.5 多任务专家示教

- Lift：settle/transit/pregrasp/approach/close/hold/lift/verify分段执行及误差检查。
- PickPlace：抓持前缀后追加clear/transport/descend/release/retreat/task_verify。task_transfer.py存在保存原Lift前缀和恢复终态的路径，亦有从reset回放开关；必须区分。P32记录修复了旧数组复用路径，不能回填全部旧样本。
- Stack：stack_transfer.py在源抓持状态上对目标和支撑物执行运动、下降/释放及稳定性评价；task-valid物体域与任意物体全集不同。
- Push：push_transfer.py有手掌/四指几何和物体接触检测，采用任务反馈推动；不以Lift通过为成功充分条件。
- NutAssembly：nut_transfer.py执行Bolt抓持、姿态伺服、平移和下降，当前声明版本与旧variant成功物理版本有差异。P32保留失败及retain控制对照，只支持局部条件解释。

各任务返回或保存DemonstrationEpisode及阶段字段，是共享数据合同而不是共享全部控制逻辑。LeRobot入口的Strict筛选和动作字段只作第三章输出接口介绍，导出行数、时间对齐/lineage/格式修复集中第四章。第三章可解释旧post-action Recorder与P32 pre-action记录存在差异，但不在这里完成全量同步审计。

## 3.6 已有结果与可写强度

|实验/原件|本轮实际检查|可写结论|限制|
|---|---|---|---|
|outputs/dex_hand_top100_v2/summary.json|100行；{'LATTICE_SUCCESS': 98, 'RL_SUCCESS': 2}|限定历史路由/任务记录统计|不等于新执行或统一Strict|
|outputs/pick_place_top100_final/summary.json|100行；{'SUCCESS': 100}|限定历史路由/任务记录统计|不等于新执行或统一Strict|
|outputs/stack_task_valid_v24/summary.json|48行；{'SUCCESS': 43, 'FAILED': 5}|限定历史路由/任务记录统计|不等于新执行或统一Strict|
|outputs/push_top100_final/summary.json|100行；{'SUCCESS': 100}|限定历史路由/任务记录统计|不等于新执行或统一Strict|
|outputs/nut_assembly_top100_final/summary.json|100行；{'SUCCESS': 100}|限定历史路由/任务记录统计|不等于新执行或统一Strict|

Top100：100个不同object_id，98 LATTICE_SUCCESS和2 RL_SUCCESS；可作分级路由案例分布，不称100/100 FINAL。PickPlace100条均cached；Push100条中98cached；Nut100条是variant而非100个独立object_id，cached字段缺失不能当成全新执行证明。Stack限定task-valid域48对象，43成功、5失败，并非Top100全覆盖成功。

已保存的source_hashes共18项：12项与当前一致（包括hand XML、adapter、surrogate、templates等），5项不同（含executor、catalog、task objects及batch），1项缺失（collision_decomposition.py）。详细清单见historical_results_check.json。不能把当前全部代码流程未经说明地回填成批量历史执行版本。summary中的runtime含缓存/复用，不能作为算法生成耗时的公平比较。

**主要Strict证据**：outputs/dp_p8_2026-10-14/dataset_audit/source_a.json登记的10条Sugar Box扰动示教，本轮直接检查10份manifest、episode.npz Hash及strict_replay_final.json：10个seed、10个不同NPZ Hash，均与登记Hash一致，10份历史Strict结果均FINAL_VERIFIED。源文件真实存在，数组qpos[477,26]、ctrl[477,13]。独立性限于已有记录中同物体/模板附近的扰动；初态位置两两距离0.707–2.828mm来自历史审计声明，不等于覆盖宽工作空间。历史root0–7用于训练、8–9用于测试的设置属于当时学习实验，不是本章新盲测或未暴露测试组。

**失败分类材料**：outputs/dp_p1_2026-10-11/generation_formal_summary.json登记90次扰动尝试、46接受，分类46成功/18 Strict不稳定/26 Lift失败；角速度和低抬升诊断可重叠。此处为L1历史汇总，本轮未全量重放或逐一认证全部90份原件，作为背景分解而非新统计验收。与10条Sugar样本有重叠，不相加为100条独立新示教。

**五任务及修复对照**：五条P32在线开发Episode的字段检查已在第二章完成，本章主要引用生成来源、阶段和任务控制区别，避免重复触觉合同表。Lift单例Strict final_lift=0.0608926m、tail_contact/grasp=1/1，原始strict JSON已核对。Nut原始抓持失效、降低抓点仍失败、降低抓点并retain抓持命令后单例成功有对应结果和报告；不能称跨seed稳定改进。P32任务结果均是历史执行状态，不是本轮L3。

14物体初期批次、127物体批次的确切原始清单及统一失败分类，本轮未定位，记UNKNOWN；不得用100物体、100个Nut variant或127D触觉实验替代。UltraDexGrasp同样不纳入主结果。

## 3.7 小结可写边界

总结候选、可达、实际任务和Strict质量四层关口及其分级流程；强调可执行示教不是几何分数的直接结果。承接第四章的数据记录质量，而不重复数据集规模、恢复数据库或触觉跨域实验。

## 能主张的贡献与不能主张的贡献

可主张：六驱动候选表达及官方指标适配；结合物体相对目标、腕部局部扩展及机器人执行约束的工程方法链；区分生成成功与严格示教合格的验证流程；任务专属后缀及失败保留的示教实现。属于系统方法与适配特色，未获得充分原创性/优越性认证。

不能主张：原创GraspQP/DexEvolve、完整复现所有第三方系统、统一全路点无碰撞保证、全部五任务统一Strict100%、127物体独立测试通过、实机操作成功或学习策略泛化已经解决。

## 最终就绪判断

不需要为了论文重做优化器或补一轮大规模仿真。采用实现链+历史批量路由+小范围Strict完整证据+任务失败对照，可以写出一版可信初稿；缺失14/127及公平对照应保留为材料边界。建议立即由ChatGPT提供阶段3整章任务书，优先明确标题与历史版本口径，不自行开始写作。
