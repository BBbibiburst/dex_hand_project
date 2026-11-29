from pathlib import Path
import json,hashlib,shutil,difflib
R=Path('/home/zmy/dex_hand_project');D=Path(__file__).parent;D.joinpath('before').mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
protected=[R/'thesis/thesis.tex',R/'thesis/reference.bib']+list((R/'thesis/body/ch05_sections').glob('*.tex'))+list((R/'thesis/body/ch06_sections').glob('*.tex'))+list((R/'thesis/body/ch07_sections').glob('*.tex'))+list((R/'thesis').glob('*.cls'))+list((R/'thesis').glob('*.sty'))
for p in [R/'thesis/body/ch02_simulation_platform.tex',R/'thesis/body/ch04_multimodal_data.tex']:shutil.copy2(p,D/'before'/p.name)
(D/'protected_before.json').write_text(json.dumps({str(p.relative_to(R)):sha(p) for p in protected},ensure_ascii=False,indent=2))
p=R/'thesis/body/ch02_simulation_platform.tex';s=p.read_text()
a='平台采用图\\ref{fig:ch02_architecture}所示的五层结构。';start=s.index(a);end=s.index('\\begin{figure}',start)
s=s[:start]+'''为使机器人模型能够服务于不同操作任务，平台将资产装配、运行组件和环境接口分开组织，如图\\ref{fig:ch02_architecture}所示。资产层保存MJCF模型、网格及配置；装配层根据机器人配置解析机械臂、末端执行器和底座描述，生成统一模型；运行层提供组合控制器、触觉传感器与任务对象；环境接口负责组织复位、控制推进、观测和评价；应用侧调用这些接口执行任务与记录数据。表\\ref{tab:ch02_modules}从模型、控制、感知、任务和记录五类职责概括主要模块。这样的分解使更换物体或任务时可以复用机器人控制与触觉读出，而更换末端资产时又可以保留上层环境调用方式。

'''+s[end:]
s=s.replace('figures/annotation_R2/platform_actual_architecture.pdf','figures/collection_architecture_20261129/platform_assembly_runtime.pdf').replace('\\caption{仿真平台模块及控制、观测数据流}','\\caption{机器人仿真平台的配置装配、运行组件与环境接口}')
start=s.index('一次控制周期中，环境先将动作送入控制器');end=s.index('\\section{RM75B',start)
s=s[:start]+'''模型装配首先解决不同资产如何连接的问题。机器人配置以名称选择已登记的机械臂、手部与底座，描述符进一步提供XML路径、安装位置、名称前缀、控制器工厂和触觉工厂。构建器通过MuJoCo的可编辑模型描述接口MjSpec加载部件，将机械臂安装到底座、将手部安装到指定末端刚体，并施加相应坐标变换。任务对象随后向同一模型描述加入桌面、物体、目标区域及相机等场景元素，触觉模块加入采样区域和传感器定义，最后编译为运行模型。名称前缀和描述符中的地址约定用于建立部件、执行器和传感器之间的对应，避免上层程序依赖手工拼接后的固定数组下标。

运行阶段采用Gymnasium风格的环境接口。复位时分别重置控制器、触觉处理状态和任务初态，再构造初始观测；执行一步时，组合控制器先将动作转换为机械臂与手部执行器目标，环境推进配置数量的MuJoCo物理子步，再读取关节、末端、触觉及任务对象观测。任务对象依据当前观测与仿真状态给出奖励、任务终止和成功信息，环境另外按步数上限给出截断标记。奖励、成功和超时截断由此保留不同含义，记录程序可以分别保存它们，后续质量检查也能够追溯结束原因。

控制与感知通过部件接口连接。组合控制器统一接收机械臂和手部命令，再交给各自控制分支；触觉对象在模型编译后绑定传感器地址，并在复位时清除内部时间状态。环境将读数组织成观测，但观测中的控制目标、策略状态与实际物理状态仍遵循各自定义。记录适配器附着在执行接口外侧，保存动作前后数据及RGB采样关系，具体时序见第四章。任务执行、记录与格式转换因而能够各自修改，而不必将传感器后处理写入任务成功判定。

平台设置抬升、搬移放置、堆叠、推动和装配五类任务接口，并通过任务工厂选择对象和场景。脚本策略与批量采集是本文使用的主要执行路径；交互显示用于观察执行和定位失败。新增任务主要扩展场景、初态、对象观测和评价逻辑，新增机器人部件则需补充资产、描述符及对应控制或感知工厂。这样的接口安排描述软件的复用方式，各任务的实际验证范围仍由保存案例确定。第三章讨论专家轨迹如何生成，第四章进一步说明多个执行实例如何被调度、记录并登记为数据。

'''+s[end:];p.write_text(s)
p=R/'thesis/body/ch04_multimodal_data.tex';s=p.read_text();at=s.index('观测与动作的关联决定模型实际学习的问题。')
s=s[:at]+'''批量示教采集需要同时管理任务需求、并发执行和结果保存。若直接以多个独立脚本持续写文件，进程重启后难以判断哪些任务仍在执行、哪些产物尚未验收，以及哪些时长已被计入。因此，本文将一次仿真执行视为独立采集作业，以持久化队列连接任务调度和数据登记。图\\ref{fig:ch04_collection_architecture}给出生产采集架构：配置确定任务配额、候选来源与资源限制，队列保存作业状态，调度器启动执行子进程，记录器收集多模态数据，验证与登记模块决定产物是否进入正式索引。

\\begin{figure}[p]
 \\centering
 \\includegraphics[width=0.98\\textwidth,height=0.82\\textheight,keepaspectratio]{figures/collection_architecture_20261129/collection_production_architecture.pdf}
 \\caption{示教数据生产采集的调度、执行、登记与监督架构}
 \\label{fig:ch04_collection_architecture}
\\end{figure}

调度器读取尚未完成配额的任务，从队列领取作业，并依据资源准入条件启动独立Worker进程。每个Worker拥有自身的环境和运行状态，完成指定候选的生成或执行，输出来源信息、数组及可用视频。调度器使用线程管理多个子进程，并周期检查执行时限、磁盘和内存条件；并发上限与实际运行数分别记录。实际并发还受可运行候选、任务需求和资源准入影响，因此配置的Worker数量并不直接等于每一时刻的有效执行数。队列和已登记Episode索引跨进程保存，使后续恢复能够接续已有进度。

单个Worker中的记录流程仍需解决观测与动作怎样关联的问题。

'''+s[at:]
old='队列通过任务状态、租约和事务组织提交。';start=s.index(old);end=s.index('\n\n',start)
s=s[:start]+'''队列采用SQLite持久化作业、Episode与事件记录，并用事务完成状态更新。作业从\\mbox{PENDING}进入\\mbox{RUNNING}时获得具有有效期的租约，即一段时间内执行该作业的提交权限；调度器通过心跳续期，并记录关联进程身份。执行结束后先转入\\mbox{VALIDATING}，核查产物、来源和任务所需验证结果，再提交登记。来源或内容重复者进入\\mbox{DUPLICATE}；通过文件验证且无重复者写入Episode表，状态转为\\mbox{EXPORTED}。只有登记后的记录参与对应配额统计，文件已生成与数据已计入因此有明确分界。可重试失败在尝试次数限制内返回待执行状态，耗尽预算或不适合继续执行的作业进入\\mbox{QUARANTINED}隔离状态。

租约还用于约束恢复过程中的提交权。旧Worker即使随后完成计算，也必须以仍然有效的令牌登记结果；过期租约需要先核对进程和已有产物，再决定接续路径。这样可以减少同一作业被重复领取后同时写入索引的风险。事件表保存状态转换和失败原因，便于区分运行超时、文件验证失败、重复数据和资源停止。任务执行成功、Strict状态及记录完整性分别进入验证信息，不能由单一的成功标志代替所有准入条件。

在这一生产流程之外，近期部署版本增加了分层运行监督。内层监督器检查配置和执行合同，管理采集协调进程的有限重启；外层看门狗依据退出原因、资源检查和持久化恢复状态进行退避重试，并可由用户级服务管理其进程生命周期。无可运行候选时进入候选恢复路径，内存或存储停止后先复查资源，主动停止、合同改变及未识别的运行保护错误则保留为停止原因。看板读取队列、汇总与运行状态，用于观察配额及并发，不承担数据验收。图中监督模块表示当前实现，其恢复能力需要结合故障类型判断；本章历史样本的统计与质量结论仍按各自记录版本解释，不因后续增加监督功能而自动获得重新认证。'''+s[end:];p.write_text(s)
diff=''
for n in ['ch02_simulation_platform.tex','ch04_multimodal_data.tex']:
 diff+=''.join(difflib.unified_diff((D/'before'/n).read_text().splitlines(True),(R/'thesis/body'/n).read_text().splitlines(True),fromfile='before/'+n,tofile='after/'+n))
(D/'changes.diff').write_text(diff)
