from run_comparison import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib import font_manager
font=Path('/mnt/c/Windows/Fonts/simsun.ttc')
if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42})
F=ROOT/'thesis/figures/surface_comparison_20261202';F.mkdir(exist_ok=True)
methods=['proposed','LSCM','ARAP','DiscreteAuthalic'];labels=['本文方法','LSCM','ARAP','Discrete Authalic']
for name,tag in [('skin_0_0_p','segment'),('skin_0_2_p','fingertip'),('skin_palm_p','palm')]:
 r,c,_=next(x[1:] for x in DEX_HAND_PATCH_LAYOUT if x[0]==name);mesh=trimesh.load(DEX_HAND_MESH_DIR/(name+'.STL'),process=True);bounds=mesh.bounds*1000;center=bounds.mean(0);half=np.ptp(bounds,axis=0).max()*.52
 fig=plt.figure(figsize=(6.4,5.6))
 for j,(method,label) in enumerate(zip(methods,labels)):
  ax=fig.add_subplot(2,2,j+1,projection='3d');p=np.load(OUT/'full_aligned/final_arrays'/(name+'_'+method+'.npz'))['positions']*1000;g=p.reshape(r,c,3)
  ax.add_collection3d(Poly3DCollection(mesh.triangles*1000,facecolors='#BAC6CD',edgecolors='none',alpha=.18,rasterized=True))
  for v in g:ax.plot(*v.T,c='#237C9A',lw=.8)
  for v in g.transpose(1,0,2):ax.plot(*v.T,c='#D68946',lw=.8)
  ax.scatter(*p.T,s=7,c=np.repeat(np.arange(r),c),cmap='viridis',depthshade=False)
  ax.set(xlim=(center[0]-half,center[0]+half),ylim=(center[1]-half,center[1]+half),zlim=(center[2]-half,center[2]+half));ax.set_box_aspect([1,1,1]);ax.view_init(elev=25,azim=-12 if tag=='palm' else -58);ax.set_proj_type('ortho')
  ax.set_title(f'({chr(97+j)}) {label}  {np.isfinite(p).all(1).sum()}/{r*c}',pad=0,fontsize=10)
  ax.set_xlabel('x / mm',labelpad=-1,fontsize=8);ax.set_ylabel('y / mm',labelpad=-1,fontsize=8);ax.set_zlabel('z / mm',labelpad=-2,fontsize=8);ax.tick_params(labelsize=7,pad=-1);ax.locator_params(nbins=3)
 fig.subplots_adjust(left=.02,right=.97,bottom=.03,top=.96,wspace=.02,hspace=.12);fig.savefig(F/f'{tag}_comparison.pdf');fig.savefig(F/f'{tag}_comparison.png',dpi=180);plt.close(fig)
# Same input index/contact response matrices: native and full-FOV three-component angular bins.
fig,axs=plt.subplots(3,2,figsize=(6.4,7.3))
for i,(name,label) in enumerate([('skin_0_0_p','指节'),('skin_0_2_p','指尖'),('skin_palm_p','手掌')]):
 z=np.load(OUT/'curved_contact_coverage'/(name+'_responses.npz'));N=z['native'].shape[1];native=(abs(z['native'][256:])>1e-10).astype(int).T;angular=(np.linalg.norm(z['wide_3'][256:].reshape(N,3,N),axis=1)>1e-10).astype(int).T
 for j,(a,title) in enumerate([(native,'本文阵列'),(angular,'Touch Grid（最大视场）')]):
  ax=axs[i,j];ax.imshow(a,cmap='Blues' if j==0 else 'Oranges',vmin=0,vmax=1,origin='lower',interpolation='nearest',aspect='auto');ax.set_title(f'{label}：{title}',fontsize=10);ax.set_xlabel('施加接触的阵列中心索引',fontsize=9);ax.set_ylabel('响应通道/角度分箱',fontsize=9);ax.tick_params(labelsize=8)
fig.tight_layout(pad=.7,h_pad=1.1);fig.savefig(F/'contact_addressing.pdf');fig.savefig(F/'contact_addressing.png',dpi=180);plt.close(fig)
# Coverage of 4096 equal-count, area-uniform contact targets, grouped by geometry.
a=json.loads((OUT/'curved_contact_coverage/summary.json').read_text());groups=[('指节',lambda n:n!='skin_palm_p' and not n.endswith('_2_p')),('指尖',lambda n:n.endswith('_2_p')),('手掌',lambda n:n=='skin_palm_p')]
fig,ax=plt.subplots(figsize=(6.4,3.1));x=np.arange(3);width=.24
for j,(key,label,color) in enumerate([('native_response_samples','本文阵列','#267C9E'),('wide_1_response_samples','Touch Grid单分量','#D5984C'),('wide_3_response_samples','Touch Grid三分量','#51A078')]):
 values=[]
 for _,selector in groups:
  rr=[v for v in a if v['mode']=='area' and selector(v['patch'])];values.append(100*sum(v[key] for v in rr)/sum(v['target_samples'] for v in rr))
 bars=ax.bar(x+(j-1)*width,values,width,color=color,label=label)
 for b,v in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,v+1,f'{v:.2f}',ha='center',fontsize=8)
ax.set_xticks(x,[x[0] for x in groups]);ax.set_ylim(0,116);ax.set_ylabel('有响应位置 / %');ax.legend(loc='lower right',fontsize=8);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);fig.tight_layout();fig.savefig(F/'curved_contact_coverage.pdf');fig.savefig(F/'curved_contact_coverage.png',dpi=180);plt.close(fig)
print('paper figures:',F)
