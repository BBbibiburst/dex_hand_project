"""Same-contact, native MuJoCo test on original curved skin mesh assets.
No production assets or physics files are edited. Freeze protocol before run.
"""
from run_comparison import *
import mujoco
from source.sensors.tactile.dex_hand import SimpleBoxTactileSensor,_quat_to_mat,_transform_points,_rotation_matrix_to_quat
DEST=OUT/'curved_contact_coverage';DEST.mkdir(exist_ok=False)
PROFILE=json.loads((ROOT/'configs/robot_profiles/rm75b_dex_hand.json').read_text())
REG=dict(seed=20261202,area_samples_per_patch=256,probe_radius_m=.002,probe_penetration_m=.0001,response_threshold=1e-10,gravity=[0,0,0],fov_presets={'wide':[180,90],'front':[90,90]},gamma=0,channel_counts=[1,3],scopes=['16 original skin mesh assets, independent frozen patch scenes','area-uniform ROI contacts and registered taxel-centre contacts','raw native sensors before signal processing'],collision='native MuJoCo mesh collision (convex representation); actual contact positions and original STL distances saved',formal_profile=str(ROOT/'configs/robot_profiles/rm75b_dex_hand.json'))
savejson(DEST/'registration.json',REG)

def v(a):return ' '.join(str(float(x)) for x in np.ravel(a))
def model(name,r,c,kind,meta):
 original=mujoco.MjSpec.from_file(str(ROOT/'assets/grippers/dex_hand/dex_hand.xml'));g=original.geom(name)
 path=DEX_HAND_MESH_DIR/(name+'.STL')
 mesh=trimesh.load(path,process=True);centre=(mesh.bounds[0]+mesh.bounds[1])/2
 direction=np.array(meta['outward_axis']);x=np.eye(3)[meta['chart_axes'][0]]*meta['chart_signs'][0];z=-direction;y=np.cross(z,x);R=np.column_stack((x,y,z))
 G=_quat_to_mat(np.array(g.quat));p=_transform_points(centre[None],np.array(g.pos),np.array(g.quat))[0];quat=_rotation_matrix_to_quat(G@R)
 xml=f'''<mujoco><compiler angle="radian"/><option gravity="0 0 0"/><extension><plugin plugin="mujoco.sensor.touch_grid"/></extension><asset><mesh name="{name}" file="{path}"/></asset><worldbody><body name="skin"><geom name="{name}" type="mesh" mesh="{name}" pos="{v(g.pos)}" quat="{v(g.quat)}" contype="{g.contype}" conaffinity="{g.conaffinity}" condim="{g.condim}" friction="{v(g.friction)}" solref="{v(g.solref)}" solimp="{v(g.solimp)}"/><site name="angular_origin" pos="{v(p)}" quat="{v(quat)}" size=".001"/></body><body name="probe" pos="0 0 .5"><freejoint/><geom name="probe_geom" type="sphere" size=".002" mass=".01" contype="1" conaffinity="2"/></body></worldbody><sensor>'''
 for preset,fov in REG['fov_presets'].items():
  for channel in REG['channel_counts']:
   xml+=f'<plugin name="{preset}_{channel}" plugin="mujoco.sensor.touch_grid" objtype="site" objname="angular_origin"><config key="nchannel" value="{channel}"/><config key="size" value="{c} {r}"/><config key="fov" value="{v(fov)}"/><config key="gamma" value="0"/></plugin>'
 xml+='</sensor></mujoco>'
 spec=mujoco.MjSpec.from_string(xml)
 sensor=SimpleBoxTactileSensor(patch_layout=((name,r,c,kind),),**PROFILE['tactile_options'])
 sensor.augment_spec(spec)
 (DEST/(name+'.xml')).write_text(spec.to_xml())
 m=spec.compile();d=mujoco.MjData(m)
 return m,d,G,np.array(g.pos)

def run_patch(index,entry):
 name,r,c,kind=entry;full,roi,chart,b,meta=prepare(name);m,d,G,translation=model(name,r,c,kind,meta)
 rng=np.random.default_rng(REG['seed']+index);fi=rng.choice(len(roi.faces),size=256,p=roi.area_faces/roi.area)
 u=rng.random((256,2));root=np.sqrt(u[:,0]);bary=np.c_[1-root,root*(1-u[:,1]),root*u[:,1]]
 points=np.einsum('ni,nij->nj',bary,roi.triangles[fi]);normals=roi.face_normals[fi]
 registered=np.load(OUT/'full_aligned/final_arrays'/(name+'_proposed.npz'))['positions'];projected,dist,faces=trimesh.proximity.closest_point(full,registered)
 points=np.r_[points,projected];normals=np.r_[normals,full.face_normals[faces]];N=len(points)
 values=[];rows=[];native_ids=np.array([i for i in range(m.nsensor) if m.sensor_type[i]==mujoco.mjtSensor.mjSENS_TOUCH]);native_adr=m.sensor_adr[native_ids]
 ids={name:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SENSOR,name) for name in ['wide_1','wide_3','front_1','front_3']}
 runtime=[]
 for j,(point,normal) in enumerate(zip(points,normals)):
  centre=point+normal*(REG['probe_radius_m']-REG['probe_penetration_m']);d.qpos[:3]=G@centre+translation;d.qpos[3:]=[1,0,0,0];d.qvel[:]=0
  start=time.perf_counter();mujoco.mj_forward(m,d);runtime.append(time.perf_counter()-start)
  native=d.sensordata[native_adr].copy();row=dict(patch=name,sample=j,mode='area' if j<256 else 'taxel',target_index=-1 if j<256 else j-256,contacts=int(d.ncon),native_nonzero=int((abs(native)>REG['response_threshold']).sum()),native_any=bool(np.any(abs(native)>REG['response_threshold'])),forward_seconds=runtime[-1])
  if j>=256:row['native_target_hit']=bool(abs(native[j-256])>REG['response_threshold'])
  sensor_outputs={}
  for label,sid in ids.items():
   adr=int(m.sensor_adr[sid]);dim=int(m.sensor_dim[sid]);a=d.sensordata[adr:adr+dim].copy();channel=3 if label.endswith('3') else 1
   bybin=np.linalg.norm(a.reshape(channel,r*c),axis=0);active=np.where(bybin>REG['response_threshold'])[0]
   row[label+'_any']=bool(len(active));row[label+'_bins']=';'.join(map(str,active.tolist()));row[label+'_peak_bin']=int(np.argmax(bybin)) if len(active) else -1;sensor_outputs[label]=a
  cp=np.array([x.pos.copy() for x in d.contact[:d.ncon]])
  if len(cp):
   local=(cp-translation)@G;_,cd,_=trimesh.proximity.closest_point(full,local);row['contact_to_stl_max_mm']=float(np.max(cd)*1e3)
  else:row['contact_to_stl_max_mm']=None
  rows.append(row);values.append(dict(native=native,**sensor_outputs))
  if j%100==0:print(name,j,'/',N,flush=True)
 np.savez_compressed(DEST/(name+'_responses.npz'),sample_positions=points,sample_normals=normals,**{k:np.stack([x[k] for x in values]) for k in values[0]})
 savejson(DEST/(name+'_records.json'),rows)
 summaries=[]
 for mode in ['area','taxel']:
  rr=[x for x in rows if x['mode']==mode];nc=sum(x['contacts']>0 for x in rr)
  s=dict(patch=name,mode=mode,target_samples=len(rr),contact_samples=nc,native_response_samples=sum(x['native_any'] for x in rr),native_response_fraction=sum(x['native_any'] for x in rr)/len(rr),native_expected_hit_samples=sum(x.get('native_target_hit',False) for x in rr) if mode=='taxel' else None,total_forward_seconds=sum(x['forward_seconds'] for x in rr))
  for label in ids:
   s[label+'_response_samples']=sum(x[label+'_any'] for x in rr);s[label+'_response_fraction']=sum(x[label+'_any'] for x in rr)/len(rr)
   seen={int(v) for x in rr for v in x[label+'_bins'].split(';') if v};s[label+'_visited_bins']=len(seen)
   if mode=='taxel':
    # Pairwise alias count concerns specified point contacts, not physical calibration.
    bins=[x[label+'_peak_bin'] for x in rr if x[label+'_peak_bin']>=0];s[label+'_reused_peak_bin_targets']=len(bins)-len(set(bins))
  s['contact_to_stl_max_mm']=max([x['contact_to_stl_max_mm'] for x in rr if x['contact_to_stl_max_mm'] is not None],default=None)
  summaries.append(s)
 return summaries

all_results=[]
for i,entry in enumerate(DEX_HAND_PATCH_LAYOUT):
 all_results.extend(run_patch(i,entry));savejson(DEST/'summary.json',all_results)
keys=list(dict.fromkeys(k for x in all_results for k in x))
with (DEST/'summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(all_results)
print('DONE',flush=True)
