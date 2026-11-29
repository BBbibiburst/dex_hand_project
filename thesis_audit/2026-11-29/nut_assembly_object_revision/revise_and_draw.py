from pathlib import Path
import sys,json,csv,hashlib,shutil,difflib
R=Path('/home/zmy/dex_hand_project');D=Path(__file__).parent;sys.path.insert(0,str(R/'thesis_audit/2026-11-29/ch05_figures_objects_dataset'));from style import *
D=Path(__file__).parent
from matplotlib.patches import Circle,Polygon,Rectangle
import numpy as np
O=R/'thesis/figures/nut_assembly_20261129';O.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();base={str(p.relative_to(R)):sha(p) for p in (R/'thesis/body').rglob('*.tex')};base.update({str(p.relative_to(R)):sha(p) for p in [R/'thesis/thesis.tex',R/'thesis/reference.bib']});(D/'baseline.json').write_text(json.dumps(base,indent=2))
p=R/'thesis/body/ch03_grasp_demonstrations.tex';shutil.copy2(p,D/'before'/p.name)
records=[];sources={}
for i in range(100):
 q=R/f'outputs/nut_assembly_top100_final/variant_{i:03d}/best_trajectory/manifest.json';m=json.loads(q.read_text());v=m['metadata']['variant'];assert v['index']==i
 n=v['polygon_sides'];co=1 if n==0 else np.cos(np.pi/n);v={**v,'normal_gap':v['hole_apothem']-v['peg_radius']*co,'success':m['success']};records.append(v);sources[str(q.relative_to(R))]=sha(q)
# Nominal clearance differs from geometric gap for seven capped triangular shafts.
with (D/'NUT_VARIANT_PARAMETERS.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
fig=plt.figure(figsize=(10,11));gs=fig.add_gridspec(12,10,height_ratios=[.7]+[1]*10+[1.1],hspace=.06,wspace=.04);names=['圆形','方形','三角','五边','六边','七边','八边','十边','十二边','十六边']
for col,name in enumerate(names):a=fig.add_subplot(gs[0,col]);a.axis('off');text(a,.5,.5,name,9)
def verts(n,r):
 ang=(np.pi/4 if n==4 else 0)+np.arange(n)*2*np.pi/n;return np.stack([r*np.cos(ang),r*np.sin(ang)],1)
for v in records:
 i=v['index'];row,col=divmod(i,10);a=fig.add_subplot(gs[row+1,col]);n=v['polygon_sides'];h=v['hole_apothem'];r=v['peg_radius'];outer=h+.016
 if n==0:
  for rad,color in [(outer,'#c7d1dc'),(h,'white'),(r,'#5aac75')]:a.add_patch(Circle((0,0),rad,facecolor=color,edgecolor=GREY,lw=.5))
 else:
  co=np.cos(np.pi/n)
  for vv,color in [(verts(n,outer/co),'#c7d1dc'),(verts(n,h/co),'white'),(verts(n,r),'#5aac75')]:a.add_patch(Polygon(vv,facecolor=color,edgecolor=GREY,lw=.5))
 a.set(xlim=(-.105,.105),ylim=(-.11,.10));a.set_aspect('equal');a.axis('off');text(a,0,-.093,f'{i:02d}',7)
 if col==0:text(a,-.11,.045,f'族{row}',7,ha='right');text(a,-.11,-.025,f'{2*h*1000:.0f} / {v["clearance"]*1000:.0f}',6.5,ha='right')
a=fig.add_subplot(gs[11,:]);a.axis('off');text(a,.5,.75,'灰：固定孔座截面　白：配合孔　绿：自由插销轴截面',10);text(a,.5,.3,'行标数字为孔内切直径 / 法向间隙（mm）；孔座外壁仅为截面示意',9)
fig.savefig(O/'nut_100_historical_sections.pdf',bbox_inches='tight');fig.savefig(O/'nut_100_historical_sections.svg',bbox_inches='tight');fig.savefig(O/'nut_100_historical_sections.png',bbox_inches='tight',dpi=160);plt.close(fig)
# Dimension explanation uses actual saved example parameters, not a physical scene screenshot.
f,axs=plt.subplots(1,2,figsize=(9,4.0));v=records[4];n=v['polygon_sides'];h=v['hole_apothem'];r=v['peg_radius'];a=axs[0]
for vv,color in [(verts(n,h/np.cos(np.pi/n)+.008),'#c7d1dc'),(verts(n,h/np.cos(np.pi/n)),'white'),(verts(n,r),'#5aac75')]:a.add_patch(Polygon(vv,facecolor=color,edgecolor=GREY,lw=.8))
a.set(xlim=(-.055,.055),ylim=(-.055,.055));a.set_aspect('equal');a.axis('off');a.annotate('',xy=(h,0),xytext=(0,0),arrowprops={'arrowstyle':'<->','color':B});text(a,h/2,.005,'a',11);a.annotate('',xy=(r*np.cos(np.pi/n),-.009),xytext=(h,-.009),arrowprops={'arrowstyle':'<->','color':A});text(a,.027,-.015,'c',11,A);title(a,'(a) 六边形配合的孔内切半径与法向间隙',10)
a=axs[1];a.set(xlim=(0,100),ylim=(0,100));a.axis('off');a.add_patch(Rectangle((33,63),34,25,fc=GREY));a.add_patch(Rectangle((42,52),16,11,fc='#879baf'));a.add_patch(Rectangle((46,21),8,31,fc='#5aac75'));a.add_patch(Rectangle((23,12),18,30,fc='#c7d1dc'));a.add_patch(Rectangle((59,12),18,30,fc='#c7d1dc'));text(a,80,76,'抓持把手',10);text(a,79,57,'肩部',10);text(a,79,34,'插销轴',10);text(a,80,14,'固定孔座',10);arrow(a,(13,80),(13,38),A);text(a,14,91,'下降插入',9);title(a,'(b) 任务构型与插入方向（关系示意，非等比例）',10)
f.tight_layout();f.savefig(O/'nut_mating_and_task_roles.pdf',bbox_inches='tight');f.savefig(O/'nut_mating_and_task_roles.svg',bbox_inches='tight');f.savefig(O/'nut_mating_and_task_roles.png',bbox_inches='tight',dpi=160);plt.close(f)
s=p.read_text();at=s.index('NutAssembly包含抓持Bolt、姿态伺服、平移、下降与装配结果评价。')
new=r'''装配任务另使用程序化配合件，与第\ref{sec:grasp_task_pipeline}节的公开百物体名单分别组织。历史NutAssembly批次将10种配合截面与10个尺寸族组合成100个编号，截面依次为圆形、方形及三、五、六、七、八、十、十二、十六边形。每个编号中的固定孔座与自由插销采用对应截面，通过尺寸差保留间隙。自由件上部设置抓持把手和肩部，下部为待插入轴；机器人先建立可保持的抓持，再运输、调整朝向并下降插入。因此，抓持部位与决定装配约束的轴截面承担不同作用，如图\ref{fig:ch03_nut_mating_roles}所示。

\begin{figure}[htbp]
 \centering
 \includegraphics[width=0.97\textwidth]{figures/nut_assembly_20261129/nut_mating_and_task_roles.pdf}
 \caption{程序化装配件的截面配合参数与任务构型示意}
 \label{fig:ch03_nut_mating_roles}
\end{figure}

图\ref{fig:ch03_nut_historical_variants}按100条历史manifest保存的参数绘制截面。各尺寸族的孔内切直径为68、70、72、74、76~mm，并在后一组族中重复该序列；前五族登记间隙为14~mm，后五族为15~mm。圆形配合以半径差表示间隙；对正$n$边形，设孔内切半径为$a$、插销外接半径为$r$，对应法向间隙为$c=a-r\cos(\pi/n)$。三角形插销还受40~mm外接半径上限限制，7个编号的实际法向间隙因此大于登记标称值；按保存几何计算，全部变体的实际间隙范围为14--18~mm。本文分别保留标称参数与由截面计算的间隙，避免把多边形外接半径差当作各边配合间隙。不同截面的旋转对称性也使可接受朝向周期不同：正$n$边形的等价朝向间隔为$2\pi/n$，圆形截面则没有这一平面朝向约束。

\begin{figure}[p]
 \centering
 \includegraphics[width=0.97\textwidth,height=0.84\textheight,keepaspectratio]{figures/nut_assembly_20261129/nut_100_historical_sections.pdf}
 \caption{NutAssembly历史100个程序化变体：10种配合截面与10个尺寸族，依据保存参数重绘}
 \label{fig:ch03_nut_historical_variants}
\end{figure}

这些编号用于系统改变配合形状与尺寸，提供装配策略的结构化考察对象，不计作100个独立公开物体或100个独立采集Root。后文100条历史SUCCESS按相应版本的执行与评价记录解释。当前生成函数已经调整孔径和间隙，现行任务评价还考虑插入深度、竖直姿态、速度及持续稳定状态；因此，本节将截面总览绑定到保存的历史参数，不用当前函数重新生成结果后替代原批次。相应生产数据的资产覆盖仍按第四章实际登记统计，不因存在100个几何编号而自动增加覆盖数。

'''.replace('\\\\','\\')
s=s[:at]+new+s[at:];p.write_text(s);(D/'changes.diff').write_text(''.join(difflib.unified_diff((D/'before'/p.name).read_text().splitlines(True),s.splitlines(True),fromfile='before/'+p.name,tofile='after/'+p.name)))
(D/'sources.json').write_text(json.dumps({'historical_manifests':sources,'code':{str(q.relative_to(R)):sha(q) for q in [R/'source/envs/manipulation/nut_assembly.py',R/'source/envs/manipulation/objects.py',R/'source/envs/manipulation/arenas.py',R/'tools/render_nut_variant_overview.py']},'historical_nominal_gap_max_difference':max(abs(v['normal_gap']-v['clearance']) for v in records),'current_vs_historical':'current source hole_circumradius=.017+.001*(family%5), altered clearance; historical records hole_apothem=.034..038, clearance=.014/.015; never combine as one version','figure_outer_wall':'schematic fixed 16mm wall band as overview convention; not a physical wall thickness measurement'},ensure_ascii=False,indent=2))
print('Nut geometry revision complete')
