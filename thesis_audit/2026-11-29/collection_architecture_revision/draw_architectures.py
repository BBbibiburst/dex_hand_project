from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.font_manager import FontProperties
R=Path('/home/zmy/dex_hand_project');O=R/'thesis/figures/collection_architecture_20261129';O.mkdir(exist_ok=True)
font=FontProperties(fname=str(R/'thesis/.tools/.TinyTeX/texmf-dist/fonts/opentype/public/fandol/FandolSong-Regular.otf'))
plt.rcParams.update({'pdf.fonttype':3,'svg.fonttype':'path'})
B='#245b80';G='#25877f';A='#aa622e';C='#586b7a'
def txt(ax,x,y,s,size=12,color='#203442',ha='center'):
 ax.text(x,y,s,fontproperties=font,fontsize=size*1.12,ha=ha,va='center',color=color,linespacing=1.5)
def box(ax,x,y,w,h,title,body='',color=B,fill='#eff5fa',size=12):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.2,rounding_size=0.9',lw=1,edgecolor=color,facecolor=fill));txt(ax,x+w/2,y+h-(3.1 if body else h/2),title,size,color)
 if body:txt(ax,x+w/2,y+h/2-1.5,body,10.5)
def arrow(ax,a,b,color=B,dash=False):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,lw=1.2,color=color,linestyle='--' if dash else '-'))
def setup():
 f,ax=plt.subplots(figsize=(11,10));ax.set(xlim=(0,100),ylim=(0,100));ax.axis('off');return f,ax
def save(f,n):
 f.savefig(O/(n+'.pdf'),bbox_inches='tight');f.savefig(O/(n+'.svg'),bbox_inches='tight');f.savefig(O/(n+'.png'),dpi=140,bbox_inches='tight');plt.close(f)
f,ax=setup()
for y,h,label in [(86,12,'资产与配置'),(66,15,'装配过程'),(39,21,'运行组件'),(18,15,'环境接口'),(2,10,'应用调用')]:
 ax.add_patch(FancyBboxPatch((.7,y-1),98,h+2,boxstyle='round,pad=0.2',facecolor='#f7f9fb',edgecolor='#d6e0e8'));txt(ax,6.7,y+h/2,label.replace('与','与\n') if label=='资产与配置' else label[:2]+'\n'+label[2:],11,B)
box(ax,14,87,25,10,'部件资产','MJCF / STL / 材质')
box(ax,43,87,25,10,'机器人配置','型号、安装与控制配置')
box(ax,72,87,24,10,'场景与任务配置','物体、目标、初态')
box(ax,14,68,25,11,'注册表与描述符','部件名称 → 资产与工厂')
box(ax,43,68,25,11,'MjSpec模型装配','底座 → 机械臂 → 手部')
box(ax,72,68,24,11,'场景与触觉注入','加入对象、相机与传感器')
for x in [26.5,55.5,84]:arrow(ax,(x,87),(x,80))
arrow(ax,(39,73.5),(43,73.5));arrow(ax,(68,73.5),(72,73.5));arrow(ax,(84,68),(84,61));txt(ax,71,63.5,'编译并绑定运行地址',9.5)
box(ax,14,41,25,17,'组合控制器','机械臂：位置 / IK\n手部：六通道腱目标',G,'#edf7f4')
box(ax,43,41,25,17,'MuJoCo运行状态','关节、执行器、接触\n推进配置数量的物理子步',B)
box(ax,72,41,24,17,'触觉与任务观测','712维触觉 / 对象状态\n读取并组织观测',G,'#edf7f4')
arrow(ax,(39,49.5),(43,49.5));arrow(ax,(68,49.5),(72,49.5));txt(ax,41,53,'控制',9);txt(ax,70,53,'读出',9)
box(ax,14,20,82,11,'环境复位与单步接口（Gymnasium风格）','reset：控制 / 触觉 / 任务复位；step：动作 → 推进 → 观测 → 任务评价')
arrow(ax,(26,31),(26,40));arrow(ax,(84,41),(84,32),G)
box(ax,14,3,39,8,'任务策略与执行入口','脚本示教 / 批量任务',A,'#fcf5ed',11)
box(ax,57,3,39,8,'在线记录与交互显示','动作前后观测 / RGB / 执行反馈',A,'#fcf5ed',11)
arrow(ax,(33,11),(33,19));arrow(ax,(76,20),(76,12),G)
# Compact, concrete task responsibility note occupies the space between layers.
txt(ax,55,35.1,'任务对象：场景扩展、初态、奖励、成功与终止；环境另检查步数截断',9.3)
save(f,'platform_assembly_runtime')
f,ax=setup()
box(ax,3,90,94,8,'采集配置：任务配额 / 候选来源 / 资源与执行合同','',B)
box(ax,3,73,29,12,'持久化作业队列','PENDING / 租约 / 事件',B)
box(ax,38,73,32,12,'采集协调器','配额筛选 / 资源准入 / 子进程',B)
box(ax,75,73,22,12,'服务进程管理','启动与生命周期',C,'#f2f4f6',11)
arrow(ax,(19,90),(19,86));arrow(ax,(54,90),(54,86));arrow(ax,(32,79),(38,79));txt(ax,35,82,'领取',9)
box(ax,3,49,67,18,'','',G,'#edf7f4',12);txt(ax,36.5,63.5,'并发执行Worker（各自拥有独立环境与状态）',11.5,G)
for x,label in [(7,'Worker 1'),(28,'Worker 2'),(49,'Worker n')]:box(ax,x,51,17,8,label,'策略 → 仿真执行',G,'white',10)
arrow(ax,(54,73),(54,68));arrow(ax,(41,73),(41,70),G,True);arrow(ax,(41,70),(19,70),G,True);arrow(ax,(19,70),(19,72),G,True);txt(ax,28,68.5,'协调器心跳续租',9,G)
box(ax,3,29,31,13,'多模态记录与产物','NPZ / 视频 / 来源元数据',G,'#edf7f4')
box(ax,39,29,31,13,'验证与去重登记','文件检查 / 验证结果 / 来源与内容',B,size=11)
arrow(ax,(19,49),(19,43),G);arrow(ax,(34,35.5),(39,35.5));arrow(ax,(54,49),(54,43));txt(ax,60,45.2,'执行结果',9)
box(ax,3,10,67,12,'Episode索引、配额统计及数据转换','EXPORTED登记 / DUPLICATE去重 / 独立导出LeRobot',B)
arrow(ax,(54,29),(54,23));txt(ax,34,25.5,'登记后计入；失败按规则重试或隔离',9)
box(ax,75,49,22,18,'分层运行监督','内层：有限重启\n外层：退避、复查与恢复',A,'#fcf5ed',11)
arrow(ax,(86,73),(86,68),A);arrow(ax,(75,64),(71,76),A,True)
box(ax,75,29,22,13,'日志与采集看板','读取状态、进度与并发',C,'#f2f4f6',11)
arrow(ax,(70,16),(73,16),C,True);arrow(ax,(73,16),(73,35.5),C,True);arrow(ax,(73,35.5),(75,35.5),C,True)
box(ax,75,10,22,12,'保护性停止保留','主动停止 / 合同改变\n未知保护错误',A,'#fcf5ed',11)
arrow(ax,(86,49),(86,43),C,True)
txt(ax,50,3.5,'蓝：作业与登记　绿：执行与记录　橙：监督与保护　虚线：状态反馈或监督',10)
save(f,'collection_production_architecture')
