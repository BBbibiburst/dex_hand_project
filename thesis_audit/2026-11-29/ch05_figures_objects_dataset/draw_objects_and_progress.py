from style import *
import sys,csv,collections,numpy as np
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,str(R));from tools.render_object_catalog import render_shape
from source.grasping.catalog import resolve_object_mesh
p=R/'configs/underactuated_top100_v2.json';c=json.loads(p.read_text());objs=c['objects'];colors={'gso':G,'ycb':A,'egad':B};sheet=Image.new('RGB',(2200,2450),'white');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',32);meshpaths=[];registry=[]
for i,o in enumerate(objs):
 path=resolve_object_mesh(o['object_id']);meshpaths.append(path);tile=render_shape(path,210,200,colors[o['dataset']]);x=(i%10)*220;y=(i//10)*245;sheet.paste(tile,(x,y+42));draw.text((x+5,y+5),f'{i+1:03d} {o["dataset"][0].upper()}',font=font,fill=colors[o['dataset']]);g=o['geometry'];registry.append({'figure_index':i+1,'object_id':o['object_id'],'dataset':o['dataset'],'category':o['category'],'geometry_prior':g['geometry_prior'],'grasp_span_mm':g['grasp_span_m']*1000,'mesh':str(path.relative_to(R))})
 if i%20==19:print('mesh previews',i+1,flush=True)
sheet.save(D/'current_100_shapes.png')
with (D/'OBJECT_INDEX.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(registry[0]));w.writeheader();w.writerows(registry)
f,ax=plt.subplots(figsize=(9.5,10.7));ax.imshow(sheet);ax.axis('off');title(ax,'当前百物体名单：GSO 75 / YCB 20 / EGAD 5',13);save(f,'object_catalog_current_100')
f,ax=plt.subplots(1,3,figsize=(11,3.8));counts=collections.Counter(o['dataset'] for o in objs);ax[0].bar(list(counts),list(counts.values()),color=[colors[x] for x in counts]);title(ax[0],'(a) 公开来源构成');ax[0].set_ylabel('objects')
ax[1].hist([o['geometry']['grasp_span_m']*1000 for o in objs],bins=np.linspace(25,100,16),color=B,edgecolor='white');ax[1].axvspan(35,80,color=G,alpha=.1);ax[1].set(xlabel='grasp span / mm',ylabel='objects');title(ax[1],'(b) 包络跨度与适配区间')
xx=np.arange(100);ss=[o['geometry']['geometry_prior'] for o in objs];repl=set(c['replacements'].values());ax[2].scatter(xx,ss,c=[A if o['object_id'] in repl else B for o in objs],s=14);ax[2].axhline(.5,color=GREY,ls='--');ax[2].set(xlabel='stored list index',ylabel='registered geometry prior');title(ax[2],'(c) 登记评分（橙色为替换项）');f.tight_layout();save(f,'object_selection_statistics')
stat=R/'outputs/storage_recheck_2026-11-24/inventory.json';v=json.loads(stat.read_text())['datasets']['dex_hand_dataset_batch2'];tasks=v['inventory']['tasks'];names=['lift','pick_place','stack','push','nut_assembly'];labels=['抬升','搬移放置','堆叠','推动','装配'];suc=[tasks[n]['successful_hours'] for n in names];fail=[tasks[n]['failed_hours'] for n in names]
f,ax=plt.subplots(figsize=(8.6,4.3));yy=np.arange(5);ax.barh(yy,suc,color=B,label='successful');ax.barh(yy,fail,left=suc,color=A,label='eligible failure');ax.axvline(200,color=GREY,ls='--',lw=1);ax.set_yticks(yy,labels,fontproperties=FONT,fontsize=12);ax.invert_yaxis();ax.set(xlim=(0,230),xlabel='registered simulation hours');ax.legend(frameon=False);title(ax,'历史登记规模与每任务200小时目标（汇总时间：2026-11-18）',12)
for i,(a,b) in enumerate(zip(suc,fail)):ax.text(a+b+2,i,f'{a+b:.2f}',va='center',fontsize=10)
save(f,'collection_target_progress')
prov('objects_and_progress',[p,R/'source/grasping/affordance.py',D/'sources/affordance_f54aea6.py',R/'tools/rank_underactuated_candidates.py',stat,R/'outputs/collection_quality_audit_20261125/task_distribution.csv',*meshpaths],{'method':'saved selection metrics + pure mesh projection only; no MuJoCo stepping or grasp validation','object_count':100,'dataset_counts':dict(counts),'selection_versions':'92 retained old score weights .25/.25/.30/.20; 8 replacements .26/.26/.30/.18; one replacement prior below declared .5','hours_scope':'summary dated 2026-11-18, read-only inspection 2026-11-24; not live server query or full-data certification'})
