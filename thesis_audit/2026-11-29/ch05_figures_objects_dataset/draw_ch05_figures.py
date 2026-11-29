from style import *
import numpy as np,csv,collections
from matplotlib.patches import Rectangle
P=R/'outputs/tactile_p43_c3_dictionary_inverse_c0_2026-11-16';GMM=R/'outputs/tactile_gmm_dual_vae_2026-11-16/gmm_parameters.npz';g=dict(np.load(GMM,allow_pickle=False));pair=np.load(P/'paired_train.npz',allow_pickle=False);dictionary=np.load(P/'dictionary_responses.npz',allow_pickle=False)['processed'];records=list(csv.DictReader((P/'dictionary_manifest.csv').open()));metadata_path=R/'outputs/tactile_p43_c2_spherical_indenter_2026-11-16/sensor_metadata.json';metadata=json.loads(metadata_path.read_text());shapes=[(v['rows'],v['cols']) for v in metadata['patches'].values()];offset=np.array([v['flat_slice'][0] for v in metadata['patches'].values()]+[712]);x=pair['real'][0];mass=np.array([x[:,offset[i]:offset[i+1]].sum() for i in range(16)]);eligible=np.flatnonzero((g['components'][0]>1)&(mass>0));p=int(eligible[mass[eligible].argmax()]) if len(eligible) else int(mass.argmax());sl=slice(offset[p],offset[p+1]);k=int(g['components'][0,p]);mu=g['means'][0,p,:k];cov=g['covariances'][0,p,:k];weights=g['weights'][0,p,:k]
f=plt.figure(figsize=(10,8.6));gs=f.add_gridspec(2,2,hspace=.55,wspace=.38)
ax=f.add_subplot(gs[0,0]);im=ax.imshow(x[:,sl],aspect='auto',cmap='magma');ax.set(xlabel=f'local taxel index (Patch {p})',ylabel='retained frame',yticks=range(4));title(ax,'(a) Paired Train第0窗的Real侧响应');f.colorbar(im,ax=ax,shrink=.7,label='processed value')
ax=f.add_subplot(gs[0,1]);xx,yy=np.meshgrid(np.linspace(-.5,.5,100),np.linspace(-.5,.5,100));xy=np.stack([xx,yy],-1);density=np.zeros_like(xx)
for j in range(k):
 d=xy-mu[j];density+=weights[j]*np.exp(-.5*np.einsum('...i,ij,...j->...',d,np.linalg.inv(cov[j]),d))/(2*np.pi*np.sqrt(np.linalg.det(cov[j])))
im=ax.imshow(density,origin='lower',extent=[-.5,.5,-.5,.5],cmap='Blues',aspect='equal')
for j in range(k):
 vals,vecs=np.linalg.eigh(cov[j]);angle=np.degrees(np.arctan2(vecs[1,1],vecs[0,1]));ax.add_patch(Ellipse(mu[j],2*np.sqrt(vals[1]),2*np.sqrt(vals[0]),angle=angle,fill=False,edgecolor=A,lw=1.2));ax.plot(*mu[j],'o',color=A,ms=3)
ax.set(xlabel='relative index u',ylabel='relative index v');title(ax,f'(b) 冻结ALL阶段GMM：Patch {p}，K={k}');f.colorbar(im,ax=ax,shrink=.7,label='index-space density')
ax=f.add_subplot(gs[1,0]);patch=records[0]['patch'] if p==0 else records[p*30]['patch'];inds=[i for i,r in enumerate(records) if r['patch']==patch and r['position']=='0' and r['posture']=='0'];inds=sorted(inds,key=lambda i:float(records[i]['depth_mm']));depth=np.array([float(records[i]['depth_mm']) for i in inds]);tot=[dictionary[i,:,sl].sum()/4 for i in inds];ax.plot(depth,tot,'o-',color=G);ax.set(xlabel='registered probe depth / mm',ylabel='mean Patch response sum');title(ax,'(c) 独立字典位置的三个离散加载记录');ax.grid(alpha=.2)
ax=f.add_subplot(gs[1,1]);ax.set(xlim=(-2,102),ylim=(-3,103));ax.axis('off');box(ax,4,73,92,20,'Real统计结构','偏移分量、响应量与四帧变化');box(ax,4,39,92,20,'检索并设置物理探针','16 Patch × 5位置 × 3深度 × 2指令');box(ax,4,5,92,20,'保存仿真触觉响应','480行字典；目标与探针记录可追溯');arrow(ax,(50,73),(50,60));arrow(ax,(50,39),(50,26));title(ax,'(d) 统计信息与可执行条件的连接')
save(f,'gmm_prior_dictionary_evidence')
compfile=P/'inverse_gmm_train_000.json';co=json.loads(compfile.read_text())['components'];co=sorted(co,key=lambda q:-q['mass']);rows=[r for r in csv.DictReader((P/'inverse_attempts.csv').open()) if r['target_id']=='train_000'];rows=sorted(rows,key=lambda q:int(q['candidate_index']));f,axs=plt.subplots(2,2,figsize=(10.1,8));f.subplots_adjust(hspace=.55,wspace=.35)
a=axs[0,0];n=min(12,len(co));a.bar(range(n),[q['mass'] for q in co[:n]],color=[A if i<5 else '#a7bac7' for i in range(n)]);a.set_xticks(range(n),[f"P{q['patch']}:C{q['component']}" for q in co[:n]],rotation=55,fontsize=8);a.set_ylabel('component response mass');title(a,f'(a) 保存目标的分量响应量：前{n}/{len(co)}项')
a=axs[0,1];configs=[json.loads(r['sphere_config']) for r in rows]
for i in range(min(map(len,configs))):a.plot(range(len(rows)),[q[i]['depth_mm'] for q in configs],'o-',label=f'probe {i+1}')
a.set(xticks=range(len(rows)),xlabel='executed candidate index',ylabel='base depth / mm');a.legend(frameon=False,fontsize=8,ncol=2);title(a,'(b) 三次实际候选的探针深度')
a=axs[1,0];ii=np.arange(len(rows));vals=np.array([[float(r['patch_cosine'])/.8,float(r['centroid_distance'])/.2,float(r['covariance_error'])/.1] for r in rows]);colors=[B,A,G]
for j,(label,col) in enumerate(zip(['s / 0.8 (>=1)','d / 0.2 (<=1)','e / 0.1 (<=1)'],colors)):a.bar(ii+(j-1)*.24,vals[:,j],.24,label=label,color=col)
a.axhline(1,color=GREY,ls='--');a.set(xticks=ii,xlabel='executed candidate index',ylabel='metric / registered threshold');a.legend(frameon=False,fontsize=8);title(a,'(c) 原始评分对登记门槛的比例')
a=axs[1,1];cost=np.array([float(r['structural_loss']) for r in rows]);a.bar(ii,cost,color=[G if i==cost.argmin() else '#a7bac7' for i in ii]);a.set(xticks=ii,xlabel='executed candidate index',ylabel='1 - s + d + e');title(a,'(d) 已执行集合中的最小代价');text(a,.03,.94,'此训练目标三个候选均未通过，最终拒收',9,ha='left',transform=a.transAxes);a.set_ylim(0,max(cost)*1.25)
save(f,'gmm_candidate_recorded_selection')
# VAE architecture: tensors, time recursion, condition switching. No neural forward call.
f=plt.figure(figsize=(10.1,11.5));gs=f.add_gridspec(3,1,height_ratios=[.85,1.1,1.5],hspace=.32)
a=f.add_subplot(gs[0]);a.set(xlim=(-2,102),ylim=(-3,103));a.axis('off');title(a,'(a) 两域分别自重建：结构相同，参数独立')
for y,label in [(57,'Real Train'),(10,'Natural + Paired Sim')]:
 box(a,1,y,23,31,label,'4 × 712');box(a,33,y,26,31,'本域Encoder','4 × 64后验');box(a,69,y,29,31,'本域Decoder','本域4 × 712目标');arrow(a,(24,y+15),(33,y+15));arrow(a,(59,y+15),(69,y+15))
a=f.add_subplot(gs[1]);a.set(xlim=(-2,102),ylim=(-3,103));a.axis('off');title(a,'(b) 时序Encoder：逐帧处理后沿四帧递推')
box(a,0,55,26,30,'Mask与对数幅值','[M, log(1+X)/s_enc]\n每帧1424维');box(a,34,55,28,30,'单帧投影','Linear 128 / GELU / LN');arrow(a,(26,70),(34,70));arrow(a,(62,70),(70,70))
for i in range(4):
 box(a,70+i*7.3,58,6.4,22,f'{i+1}','',G)
 if i:arrow(a,(70+(i-1)*7.3+6.4,69),(70+i*7.3,69),G)
text(a,84,89,'GRU：4 × 128',10);box(a,10,5,31,27,'均值与对数方差头','每帧64；logvar限制[-8,4]');box(a,52,5,44,27,'训练采样 / 推理取后验均值','z = mu + exp(logvar/2) * eps');arrow(a,(84,58),(84,42));arrow(a,(84,42),(26,42));arrow(a,(26,42),(26,33));arrow(a,(41,18),(52,18))
a=f.add_subplot(gs[2]);a.set(xlim=(-2,102),ylim=(-3,103));a.axis('off');title(a,'(c) 条件Decoder：Mask与幅值通过时序状态及当前Mask连接')
box(a,0,71,27,20,'前帧Mask → 32维','首帧用可学习BOS');box(a,36,71,27,20,'GRUCell：96 → 128','输入潜变量64 + 上下文32');box(a,73,71,25,20,'Mask预测头','712 logits → 阈值Mask');arrow(a,(27,81),(36,81));arrow(a,(63,81),(73,81));text(a,49,96,'h(t-1) → h(t)，窗口起始h=0',9)
box(a,0,36,27,20,'当前Mask → 32维','条件选择见下方');box(a,36,36,27,20,'幅值条件头','[h(t), 当前Mask嵌入]');box(a,73,36,25,20,'两分量Gamma','权重 / shape / rate');arrow(a,(27,46),(36,46));arrow(a,(63,46),(73,46));arrow(a,(49,71),(49,57));arrow(a,(85,71),(85,62));arrow(a,(85,62),(13,62));arrow(a,(13,62),(13,57),G);arrow(a,(13,23),(13,35),A,True)
box(a,0,0,62,23,'训练：真实前帧Mask与当前Mask','前者作循环上下文；后者作幅值条件并监督Mask头');box(a,70,0,28,23,'自由读出','预测Mask ×\n恢复尺度的Gamma均值');arrow(a,(85,36),(85,24));text(a,99,27,'712维/帧',9,ha='right')
save(f,'dual_vae_temporal_conditional')
# Translator training and deployment with backward input gradient across frozen decoder.
f,ax=plt.subplots(figsize=(10.3,8.4));ax.set(xlim=(-2,102),ylim=(-3,103));ax.axis('off');title(ax,'伪配对监督训练与Natural Sim自由推理')
box(ax,1,82,22,13,'Paired Sim','4 × 712');box(ax,31,82,25,13,'冻结Sim Encoder','后验均值4 × 64');arrow(ax,(23,88),(31,88))
box(ax,1,59,22,13,'对应Real窗口','同一伪配对索引');box(ax,31,59,25,13,'冻结Real Encoder','目标后验均值4 × 64');arrow(ax,(23,65),(31,65))
box(ax,65,79,33,18,'可训练Translator','两层单向GRU，hidden 128\nLinear 128 → 64；181824参数',G);arrow(ax,(56,88),(65,88));box(ax,65,56,33,15,'潜变量Huber监督','预测Real latent与目标比较');arrow(ax,(81,79),(81,72));arrow(ax,(56,65),(65,65))
box(ax,30,31,32,16,'冻结Real Decoder','真实前帧 / 当前Mask条件');box(ax,70,31,28,16,'总训练目标','Huber + 0.1 × Decoder NLL');arrow(ax,(65,85),(60,85),G);arrow(ax,(60,85),(60,48),G);arrow(ax,(62,39),(70,39));arrow(ax,(81,56),(81,48));arrow(ax,(70,34),(63,34),A,True);arrow(ax,(45,47),(45,51),A,True);arrow(ax,(45,51),(27,51),A,True);arrow(ax,(27,51),(27,76),A,True);arrow(ax,(27,76),(62,76),A,True);arrow(ax,(62,76),(62,82),A,True);arrow(ax,(62,82),(64,82),A,True);text(ax,31,22,'反向梯度穿过固定Decoder，只有Translator更新',10,A,ha='left')
# The decoder target side remains explicit and does not pass through a learnable Real encoder.
arrow(ax,(12,59),(12,39));arrow(ax,(12,39),(29,39));text(ax,13,49,'Real Mask',9,ha='left')
for x,w,head,body in [(0,20,'Natural Sim','4 × 712'),(27,20,'Sim均值编码','4 × 64'),(54,20,'Translator','预测Real latent'),(81,18,'Real Decoder','预测Mask ×\nGamma均值(尺度恢复)')]:box(ax,x,0,w,14,head,body,G)
for x,y in [(20,27),(47,54),(74,81)]:arrow(ax,(x,7),(y,7),G)
text(ax,50,17,'部署不需要对应Real窗口；幅值恢复本域正值尺度后输出4 × 712',10)
save(f,'translator_gradient_training_deployment')
# Frozen Validation records only; no C0 run, predictions, Test or Holdout loaded.
p3=R/'outputs/tactile_p43_c11_latent_support_audit_2026-11-17/probe_metrics.csv';p13=R/'outputs/tactile_c13_frozen_c0_validation_2026-11-18/metrics.csv';p27=R/'outputs/tactile_c27_c3_route_improvement_2026-11-18/metrics.csv'
r3=[q for q in csv.DictReader(p3.open()) if q['role']=='validation' and q['group']=='F'];r13=list(csv.DictReader(p13.open()));r27=list(csv.DictReader(p27.open()));names=['logistic','knn']+[f'{t}_{i}' for t in ['mlp','gru','transformer'] for i in [11,12,13]]
def table(rows,field):
 out={}
 for q in rows:
  if q.get('role','validation').lower() not in ['validation','val']:continue
  n=q.get('instance',q.get('probe',''));seed=q.get('seed','')
  if n in ['mlp','gru','transformer'] and seed:n+='_'+seed
  if n in names:out[n]=float(q[field])
 if set(out)!=set(names):raise ValueError(('instance mismatch',out.keys(),rows[0]))
 return out
m3=table(r3,'roc_auc');m13=table(r13,'roc_auc');m27=table(r27,'roc_auc');ba3=table(r3,'balanced_accuracy');ba13=table(r13,'balanced_accuracy');ba27=table(r27,'balanced_accuracy')
f=plt.figure(figsize=(10.5,8.2));gs=f.add_gridspec(2,2,height_ratios=[.55,1.55],wspace=.5,hspace=.3);a=f.add_subplot(gs[0,:]);a.set(xlim=(-2,102),ylim=(-3,103));a.axis('off')
box(a,0,48,27,43,'原始Train建立评价基线','Real 5153 / Natural Sim 4049');box(a,36,48,28,43,'冻结11个分类器实例','权重、Scaler、log1p、阈值0.5');box(a,73,48,27,43,'Validation比较','Real 780 / Translated Sim 905');arrow(a,(27,70),(36,70));arrow(a,(64,70),(73,70));text(a,50,15,'Logistic、kNN各1；MLP、GRU、Transformer各3个Seed；Real=1、Sim=0',10)
a=f.add_subplot(gs[1,0]);yy=np.arange(11)
for vals,col,label,dy in [(m3,B,'C3',-.18),(m13,A,'C13',0),(m27,G,'C27',.18)]:a.scatter([vals[n] for n in names],yy+dy,c=col,s=24,label=label)
a.axvspan(.475,.525,color=G,alpha=.13);a.set_yticks(yy,[n.replace('transformer','Trans.') for n in names],fontsize=9);a.invert_yaxis();a.set(xlim=(.15,.8),xlabel='Validation AUC');a.legend(frameon=False,ncol=3,fontsize=9);a.grid(axis='x',alpha=.2);title(a,'(a) 每个冻结实例的排序指标，浅绿为准入区间',11)
a=f.add_subplot(gs[1,1]);passed=np.array([[.45<=ba[n]<=.55 and .475<=m[n]<=.525 for m,ba in [(m3,ba3),(m13,ba13),(m27,ba27)]] for n in names]);a.imshow(passed,cmap='Blues',vmin=0,vmax=1,aspect='auto');a.set_xticks(range(3),['C3','C13','C27']);a.set_yticks(range(11),[n.replace('transformer','Trans.') for n in names],fontsize=9)
for i in range(11):
 for j in range(3):a.text(j,i,'PASS' if passed[i,j] else '—',ha='center',va='center',fontsize=8,color='white' if passed[i,j] else GREY)
title(a,'(b) 同实例联合判定：1/11、1/11、2/11',11);a.set_xlabel('BA/D等价门槛均11/11；AUC仍须单独满足',fontproperties=FONT,fontsize=10)
save(f,'frozen_validation_protocol_and_instances')
prov('ch05_figures',[metadata_path,GMM,P/'paired_train.npz',P/'dictionary_responses.npz',P/'dictionary_manifest.csv',P/'inverse_attempts.csv',compfile,P/'code/models.py',P/'code/matching.py',P/'code/inverse.py',p3,p13,p27],{'role':'Train windows + dictionary records and existing Validation scalar CSVs only','no_neural_forward_or_model_loading':True,'no_training_simulation_C0':True,'gmm_example_patch':p,'gmm_components':k,'paired_train_example':0,'dictionary_example_is_independent_not_matched_pair':True,'candidate_example':'train_000; all three fail, no false successful registration','C0_pass_counts':passed.sum(0).tolist()})
print('five Chapter 5 figures done',flush=True)
