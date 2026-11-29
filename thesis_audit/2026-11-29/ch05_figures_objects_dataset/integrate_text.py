from pathlib import Path
import json,csv,difflib
R=Path('/home/zmy/dex_hand_project');D=Path(__file__).parent;O='figures/ch05_revision_20261129/'
p=R/'thesis/body/ch03_grasp_demonstrations.tex';s=p.read_text();pos=s.index('抓取输入包括物体标识')
new=r'''为使候选搜索覆盖不同接触形状，物体首先从公开模型库中筛选，而非仅使用少量手工建模物体。本文使用的资产来自Google Scanned Objects（GSO）、Yale--CMU--Berkeley（YCB）物体集和Evolved Grasping Analysis Dataset（EGAD）。GSO与YCB提供日常物品扫描模型，EGAD补充具有不同几何复杂度的生成形状\cite{downs2022gso,calli2015ycb,morrison2020egad}。资产目录统一保存来源标识、网格路径和单位换算关系，候选名单保留原始数据集前缀，以便将几何评价、执行结果与数据来源连接起来。当前百物体名单包含75个GSO、20个YCB及5个EGAD模型，图\ref{fig:ch03_object_catalog}给出按该名单顺序绘制的形状总览；为比较轮廓，各模型单独归一化显示，图中大小不表示实际尺寸。

\begin{figure}[p]
 \centering
 \includegraphics[width=0.98\textwidth,height=0.86\textheight,keepaspectratio]{figures/ch05_revision_20261129/object_catalog_current_100.pdf}
 \caption{来自公开物体库的当前百物体候选名单：编号按配置顺序，颜色区分GSO、YCB与EGAD}
 \label{fig:ch03_object_catalog}
\end{figure}

筛选面向六驱动欠驱动手的包络抓持能力。程序先将网格转换到米制单位，在凸包表面采样并建立主轴坐标，以三个方向的跨度描述尺寸和细长程度。设排序后的跨度为$d_1\le d_2\le d_3$，有效抓持跨度取$\sqrt{d_1d_2}$，长宽比取$d_3/d_1$；前者反映手指需要包覆的横向尺度，后者用于限制过度细长的对象。几何门槛包括抓持跨度25--100~mm、最小跨度至少18~mm、最大跨度不超过240~mm及长宽比不超过5；尺寸适配分数在35--80~mm区间取较高值。形状规则性结合凸包球形度与长宽比适配，包络适合度综合尺寸、两横向跨度的均衡性和凸度，旋转对称性则根据主轴半周旋转后的近邻误差估计。上述量用于提前排除明显不适合当前手型的几何，而实际抓持仍由后续执行评价。

候选按几何先验评分排序，并结合圆柱、盒状、容器、球状、规则和边界形状等粗类别配额组织，近似尺寸与形状的对象共享量化分组，以限制重复扫描模型占据过多名额。历史评分对形状、包络适合度、尺寸和对称性的权重分别为0.25、0.25、0.30和0.20；后续实现将其调整为0.26、0.26、0.30和0.18。当前配置保留原名单92项并替换8项，各自登记分数与相应权重一致，因此属于版本化修订名单，而非一次重新排序的统一基准。替换后类别数量也随之变化，且一项替换物体登记分数约为0.47974，低于配置声明的0.5门槛，该例外保留在来源清单中。图\ref{fig:ch03_object_selection_stats}显示实际来源、跨度和登记分数；几何评分为抓取生成分配搜索对象，后续机器人约束与物理执行决定哪些对象能够形成示教。

\begin{figure}[htbp]
 \centering
 \includegraphics[width=0.98\textwidth]{figures/ch05_revision_20261129/object_selection_statistics.pdf}
 \caption{百物体候选集的公开来源、抓持跨度及不同版本登记评分}
 \label{fig:ch03_object_selection_stats}
\end{figure}

'''.replace('\\\\','\\')
s=s[:pos]+new+s[pos:];p.write_text(s)
p=R/'thesis/body/ch04_multimodal_data.tex';s=p.read_text();pos=s.index('本节以明确的数据范围检验上述合同和审查机制。')
rows=list(csv.DictReader((R/'outputs/collection_quality_audit_20261125/task_distribution.csv').open(encoding='utf-8-sig')));names={'lift':'抬升','pick_place':'搬移放置','stack':'堆叠','push':'推动','nut_assembly':'装配'}
text=r'''面向合作项目的多任务示教需求，平台以累计1000小时仿真轨迹作为阶段性采集目标，将抬升、搬移放置、堆叠、推动和装配分别配置为200小时，并设置物体资产覆盖要求。该目标将前三章的机器人模型、候选生成和任务执行转化为可持续生产需求：调度器既要补足任务时长，也需记录样本来源和任务分布。时长采用轨迹的累计仿真时间，区别于程序运行的墙钟时间；对于允许计入合法失败的版本，成功与失败时长分别保存，再按登记规则汇总。1000小时是待完成目标，本节报告现有可核对的生产进展。

2026年11月24日重新接入存储盘时，读取的主批次汇总更新时间为11月18日。该历史记录登记107773个Episode，可计入时长745.138569小时，其中成功轨迹736.429722小时，符合规则的失败轨迹8.708847小时。直接枚举的Episode目录数量与登记总数相符，形成了超过十万条执行记录的数据资产；统计检查与故障记录仍按第四节的分层要求分别审查。表\ref{tab:ch04_production_progress}与图\ref{fig:ch04_collection_progress}按五个任务展开这一规模，既显示平台持续生产的实际成果，也显示后续采集的重点。

\begin{table}[htbp]
 \centering\small
 \caption{主生产批次的历史登记规模与采集目标（汇总更新于2026年11月18日）}
 \label{tab:ch04_production_progress}
 \begin{tabular}{lrrrrr}
 \hline
 任务 & Episode数 & 成功/h & 合法失败/h & 可计入/h & 目标/h\\
 \hline
'''
for r in rows:text+=f" {names[r['task']]} & {int(r['episodes_by_directory_template_mapping'])} & {float(r['successful_hours_historical']):.2f} & {float(r['failed_hours_historical']):.2f} & {float(r['eligible_hours_historical']):.2f} & 200\\\\\n"
text+=r''' \hline
 合计 & 107773 & 736.43 & 8.71 & 745.14 & 1000\\
 \hline
 \end{tabular}
 \par\smallskip\footnotesize 分项独立四舍五入，合计按未舍入值计算；成功与失败分项不再与可计入时长相加。
\end{table}

\begin{figure}[htbp]
 \centering
 \includegraphics[width=0.94\textwidth]{figures/ch05_revision_20261129/collection_target_progress.pdf}
 \caption{五任务历史可计入时长及200小时目标：成功与合法失败分别堆叠显示}
 \label{fig:ch04_collection_progress}
\end{figure}

该时点搬移放置、堆叠和推动的可计入时长已达到各自200小时，抬升与装配仍有较大缺口。各任务登记asset数量依次为63、85、41、80和1，说明总体规模与对象覆盖并不均衡，尤其装配数据集中于单一登记资产。全局登记asset为101，这是该批次资产标识的统计结果，与百物体候选名单、独立Root及各任务覆盖分别解释。上述数字是已保存汇总与目录核对结果，不是本轮对服务器实时数据库的查询，也不是全部数组、视频和回放的全量复验。后续采集应同时考虑任务缺口、对象分布和质量准入；这批合作采集产物与第五章固定Real、Natural Sim及Paired数据合同分别统计。

下面以明确的数据范围检验上述合同和审查机制。'''
s=s[:pos]+text+s[pos+len('本节以明确的数据范围检验上述合同和审查机制。'):];p.write_text(s)
# Update all five existing Chapter 5 figures; formulas, thresholds and result tables retained.
repl={'ch05_gmm_physical_pipeline.pdf':'gmm_prior_dictionary_evidence.pdf','ch05_gmm_candidate_selection.pdf':'gmm_candidate_recorded_selection.pdf','ch05_dual_vae.pdf':'dual_vae_temporal_conditional.pdf','ch05_translator_paths.pdf':'translator_gradient_training_deployment.pdf','ch05_c0_validation_protocol.pdf':'frozen_validation_protocol_and_instances.pdf'}
for p in (R/'thesis/body/ch05_sections').glob('*.tex'):
 s=p.read_text()
 for old,new in repl.items():s=s.replace('figures/revision_20261127/'+old,O+new)
 s=s.replace('GMM统计先验引导仿真接触与伪配对构建流程','Real训练侧响应、冻结GMM与独立探针字典记录的统计构造依据')
 s=s.replace('软分量分解、候选压缩与单一伪配对选择示意','保存训练目标的分量压缩、探针条件调整及三次候选评分')
 s=s.replace('双域VAE独立表示学习与条件解码结构','双域独立表示、时序Encoder及Mask条件Gamma Decoder的内部结构')
 s=s.replace('伪配对监督训练与自由推理的数据流','Translator的伪配对训练、冻结Decoder梯度路径与自由读出')
 s=s.replace('迁移前冻结C0的Validation评价协议','原冻结Validation协议及三个迁移版本的逐实例AUC与联合判定')
 # Tall network diagram needs a dedicated float, not tiny text in a short strip.
 if p.name=='section_5_4.tex':s=s.replace('width=0.97\\textwidth]{figures/ch05_revision_20261129/dual_vae_temporal_conditional.pdf','width=0.98\\textwidth,height=0.83\\textheight,keepaspectratio]{figures/ch05_revision_20261129/dual_vae_temporal_conditional.pdf')
 if p.name=='section_5_3.tex':
  anchor='这种构造将统计目标转为可执行的探针条件，为后续潜变量映射提供伪配对监督。'
  s=s.replace(anchor,anchor+'图中展示指定Paired Train窗口的Real侧响应、相应Patch的冻结统计先验及独立字典位置的加载记录；它们用于说明各环节的数据形式，不将独立字典示例冒充该窗口已选定的匹配。')
  anchor='图\\ref{fig:ch05_gmm_candidate_selection}中的两次压缩具有不同影响：'
  s=s.replace(anchor,'图\\ref{fig:ch05_gmm_candidate_selection}采用一个保存训练目标的分量与三次实际执行评分，展示最小代价选择及拒收结果。'+anchor)
 p.write_text(s)
# Verified existing papers, no guessed publisher metadata for the two arXiv entries.
p=R/'thesis/reference.bib';s=p.read_text();s+='''
@article{calli2015ycb,
 author={Calli, Berk and Walsman, Aaron and Singh, Arjun and Srinivasa, Siddhartha and Abbeel, Pieter and Dollar, Aaron M.},
 title={Benchmarking in Manipulation Research: Using the Yale--CMU--Berkeley Object and Model Set},
 journal={IEEE Robotics and Automation Magazine}, year={2015}, volume={22}, number={3}, pages={36--52}, doi={10.1109/MRA.2015.2448951}
}
@online{downs2022gso,
 author={Downs, Laura and Francis, Anthony and Koenig, Nate and Kinman, Brandon and Hickman, Ryan and Reymann, Krista and McHugh, Thomas B. and Vanhoucke, Vincent},
 title={Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household Items},
 year={2022}, url={https://arxiv.org/abs/2204.11918}, citedate={2026-11-29}, note={arXiv:2204.11918}
}
@online{morrison2020egad,
 author={Morrison, Douglas and Corke, Peter and Leitner, J{\\"u}rgen},
 title={EGAD! An Evolved Grasping Analysis Dataset for Diversity and Reproducibility in Robotic Manipulation},
 year={2020}, url={https://arxiv.org/abs/2003.01314}, citedate={2026-11-29}, note={arXiv:2003.01314}
}
''';p.write_text(s)
# Complete baseline diff.
diff=''
for before in (D/'before').rglob('*'):
 if before.is_file():
  rel=before.relative_to(D/'before');now=R/rel
  if now.read_bytes()!=before.read_bytes():diff+=''.join(difflib.unified_diff(before.read_text().splitlines(True),now.read_text().splitlines(True),fromfile='before/'+str(rel),tofile='after/'+str(rel)))
(D/'changes.diff').write_text(diff)
