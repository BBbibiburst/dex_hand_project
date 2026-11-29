from pathlib import Path
import sys,json,hashlib,gzip,difflib,shutil,os
R=Path('/home/zmy/dex_hand_project');D=Path(__file__).parent;sys.path.insert(0,str(R/'thesis_audit/2026-11-29/ch05_figures_objects_dataset'));from style import *
D=Path(__file__).parent;O=R/'thesis/figures/grasp_cases_20261129';O.mkdir(exist_ok=True);os.environ['MUJOCO_GL']='egl'
sys.path.insert(0,str(D/'.plotting_tools'))
import fast_simplification
import mujoco,numpy as np,trimesh
def display_mesh(v,faces,n):
 return fast_simplification.simplify(np.asarray(v,dtype=np.float64),np.asarray(faces,dtype=np.int32),target_count=n) if len(faces)>n else (v,faces)
from scipy.spatial.transform import Rotation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from source.grasping.catalog import resolve_object_mesh
from source.envs.manipulation.object_catalog import resolve_record,limited_mesh_scale
from tools.render_object_catalog import render_shape,render_mujoco_scene
from PIL import Image
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
protected=[p for p in (R/'thesis/body').rglob('*.tex')]+[R/'thesis/thesis.tex',R/'thesis/reference.bib'];body=R/'thesis/body/ch03_grasp_demonstrations.tex'
if not (D/'baseline.json').exists():
 (D/'baseline.json').write_text(json.dumps({str(p.relative_to(R)):sha(p) for p in protected},indent=2));shutil.copy2(body,D/'before'/body.name)
mp=R/'outputs/five_task_p44_integration_2026-11-05/dataset/episodes/lift_sugar_ac9b12bc48cbf5775e50/source_episode/model.mjb.gz';m=mujoco.MjModel.from_binary_path('model.mjb',assets={'model.mjb':gzip.decompress(mp.read_bytes())});data=mujoco.MjData(m);ee=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,'right_hand_site');handgeoms=[i for i in range(m.ngeom) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) or '').startswith('dexhand_') and m.geom_type[i]==mujoco.mjtGeom.mjGEOM_MESH];assert ee>=0 and len(handgeoms)>10
joint_order=[{'name':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,i),'qpos_address':int(m.jnt_qposadr[i])} for i in range(m.njnt)];sources={str(mp.relative_to(R)):sha(mp)};records=[]
names=[('ycb_004_sugar_box','Sugar Box'),('ycb_005_tomato_soup_can','Tomato Soup Can'),('ycb_006_mustard_bottle','Mustard Bottle'),('ycb_013_apple','Apple')]
f=plt.figure(figsize=(11.5,11.6));gs=f.add_gridspec(4,2,height_ratios=[2.5,.8,2.5,.8],hspace=.5,wspace=.14)
for col,(folder,label) in enumerate(names):
 base=R/'outputs/dex_hand_top100_v2/grasp'/folder/'seed_0000';mf=base/'manifest.json';npz=base/'episode.npz';record=json.loads(mf.read_text());z=dict(np.load(npz,allow_pickle=False));assert z['qpos'].shape[1]==m.nq
 ids=np.flatnonzero(z['stage']==5);assert len(ids);frame=int(ids[-1]);q=z['qpos'][frame];objpos=z['object_position'][frame];rot=Rotation.from_quat(z['object_quaternion_wxyz'][frame][[1,2,3,0]]).as_matrix();data.qpos[:]=q;mujoco.mj_kinematics(m,data)
 # World geometry into the stored object's frame; no hand-control or IK execution.
 triangles=[]
 for geom in handgeoms:
  mid=int(m.geom_dataid[geom]);v=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]];face=m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid]+m.mesh_facenum[mid]];v,face=display_mesh(v,face,1200);world=v@data.geom_xmat[geom].reshape(3,3).T+data.geom_xpos[geom];local=(world-objpos)@rot;triangles.append(local[face]*1000)
 path=resolve_object_mesh(record['object_id']);mesh=trimesh.load(path,force='mesh',process=False);v=np.array(mesh.vertices);bounds=np.array(mesh.bounds);scale=limited_mesh_scale(resolve_record(record['object_id']),bounds[1]-bounds[0]);v=(v-bounds.mean(0))*scale;faces=np.asarray(mesh.faces);v,faces=display_mesh(v,faces,5000);
 trace=[];pi=np.flatnonzero(z['stage']==3)
 for index in pi:
  data.qpos[:]=z['qpos'][index];mujoco.mj_kinematics(m,data);trace.append((data.site_xpos[ee]-objpos)@rot*1000)
 trace=np.asarray(trace)
 # Cross-check the reused robot's endpoint against the saved target; not an IK test.
 ai=int(np.flatnonzero(z['stage']==3)[-1]);data.qpos[:]=z['qpos'][ai];mujoco.mj_kinematics(m,data);ep=float(np.linalg.norm(data.site_xpos[ee]-record['metadata']['grasp_ee_position']))
 a=f.add_subplot(gs[2*(col//2),col%2],projection='3d');a.add_collection3d(Poly3DCollection(np.concatenate(triangles),facecolor='#d68b4e',alpha=.36,edgecolor='none',rasterized=True));a.add_collection3d(Poly3DCollection(v[faces]*1000,facecolor='#527d9e',alpha=.95,edgecolor='none',rasterized=True));cp=np.asarray(record['candidate']['contact_points'])*1000;a.scatter(*cp.T,color='#b22d36',s=20,depthshade=False);a.plot(*trace.T,color=G,lw=1.7,label='recorded EE path');allpoints=np.concatenate([np.concatenate(triangles).reshape(-1,3),v*1000,trace]);cen=(allpoints.min(0)+allpoints.max(0))/2;radius=max(np.ptp(allpoints,axis=0))*.56
 a.set(xlim=(cen[0]-radius,cen[0]+radius),ylim=(cen[1]-radius,cen[1]+radius),zlim=(cen[2]-radius,cen[2]+radius),xlabel='x',ylabel='y',zlabel='z');a.set_box_aspect((1,1,1));a.view_init(25,-60);a.xaxis.set_major_locator(plt.MaxNLocator(3));a.yaxis.set_major_locator(plt.MaxNLocator(3));a.zaxis.set_major_locator(plt.MaxNLocator(3));a.tick_params(labelsize=7);a.xaxis.label.set_fontsize(8);a.yaxis.label.set_fontsize(8);a.zaxis.label.set_fontsize(8);a.xaxis.labelpad=0;a.yaxis.labelpad=0;a.zaxis.labelpad=0;a.grid(False);title(a,f'({chr(97+col)}) {label}',11)
 a=f.add_subplot(gs[2*(col//2)+1,col%2]);im1=render_shape(path,300,240,B);im2=render_mujoco_scene(path,300,240,B);im=Image.new('RGB',(600,240),'white');im.paste(im1,(0,0));im.paste(im2,(300,0));a.imshow(im);a.axis('off');status='SUCCESS' if record['success'] else 'FAILED';title(a,'历史执行：'+status,10);
 sources.update({str(p.relative_to(R)):sha(p) for p in [mf,npz,path]});records.append({'object_id':record['object_id'],'stored_frame':frame,'stage':5,'stage_name':'hold_last','historical_success':record['success'],'saved_contact_count_at_frame':int(z['robot_object_contact_count'][frame]),'approach_frames':pi.tolist(),'archived_model_ee_to_saved_target_m':ep,'historical_approach_position_error':record['metadata']['approach_position_error'],'mesh_scale':float(scale)})
f.text(.5,.94,'橙：手部网格　蓝：物体　红：保存候选接触点　绿：重建末端接近路径（坐标单位：mm）',ha='center',fontproperties=FONT,fontsize=12,color=B);f.savefig(O/'four_grasp_cases.pdf',bbox_inches='tight');f.savefig(O/'four_grasp_cases.svg',bbox_inches='tight');f.savefig(O/'four_grasp_cases.png',bbox_inches='tight',dpi=170);plt.close(f)
(D/'sources.json').write_text(json.dumps({'inputs':sources,'records':records,'archived_joint_order':joint_order,'method':'static archived-model mj_kinematics at saved qpos; geometry into saved object frame; no mj_step, IK, force or collision evaluation','model_scope':'one archived robot model reused for robot geometry across saved 26D records; source object mesh resolved separately; not exact original per-case model replay','contacts':'saved candidate geometric contact points, not newly measured contacts or force closure certification','path':'kinematic reconstruction from stored pregrasp/approach qpos; NOT certified collision-free','display_mesh_LOD':'quadric surface simplification: up to 1200 faces per hand mesh, 5000 object faces; visualization only, not collision or penetration evaluation','metrics':'reference screenshot Efc/PASS unavailable in these records; not copied'},ensure_ascii=False,indent=2))
s=(D/'before'/body.name).read_text().replace('figures/annotation_R2/grasp_evidence_pipeline.pdf','figures/grasp_cases_20261129/four_grasp_cases.pdf').replace('Sugar Box同物体案例的候选几何、执行反馈与示教构建证据','四个保存抓取案例的手物几何、候选接触点与末端接近路径重建');start=s.find('图\\ref{fig:ch03_overall_pipeline}以Sugar Box贯穿候选几何与执行反馈：');end=s.index('机器人约束筛选将对象相对抓取',start) if '机器人约束筛选将对象相对抓取' in s[start:] else s.index('机器人约束筛选将对象相对目标',start)
s=s[:start]+'''图\\ref{fig:ch03_overall_pipeline}展示Sugar Box、Tomato Soup Can、Mustard Bottle和Apple四条保存记录。上排将保持阶段末帧的手部网格、物体几何与候选接触点放入同一物体坐标系，并由接近阶段的保存关节状态重建末端路径；下排给出对应物体的归一化形状、静态资产渲染和历史执行状态。手部几何采用同一归档机器人模型重建，候选点与执行结果分别取自各自记录，接近路径不另作无碰撞认证。三个成功案例与一个失败案例并列，用于观察手物构型与任务结果的关系；几何接触点的存在本身不构成抓持成功判据。'''+s[end:];body.write_text(s);(D/'changes.diff').write_text(''.join(difflib.unified_diff((D/'before'/body.name).read_text().splitlines(True),s.splitlines(True),fromfile='before/'+body.name,tofile='after/'+body.name)))
print(json.dumps(records,ensure_ascii=False,indent=2))
