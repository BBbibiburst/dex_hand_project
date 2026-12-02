from run_comparison import *
import mujoco
from source.sensors.tactile.dex_hand import _quat_to_mat, _transform_points, _orient_frame_outward, _taxel_frame

def production_frames(p,r,c,name):
    spec=mujoco.MjSpec.from_file(str(ROOT/'assets/grippers/dex_hand/dex_hand.xml'));g=spec.geom(name)
    rot=_quat_to_mat(np.asarray(g.quat));body=_transform_points(p,np.asarray(g.pos),np.asarray(g.quat)).reshape(r,c,3)
    R=np.full((r*c,3,3),np.nan);center=np.nanmean(body,axis=(0,1))
    for i in range(r):
        for j in range(c):
            try:R[i*c+j]=rot.T@_orient_frame_outward(_taxel_frame(body,i,j),body[i,j],center)
            except (ValueError,FloatingPointError):pass
    return R

def verify(folder):
    records=json.loads((folder/'metrics.json').read_text());dest=folder/'final_arrays';dest.mkdir(exist_ok=True)
    for row in records:
        if row['status']=='FAILED':continue
        name=row['patch'];r,c,_=next(x[1:] for x in DEX_HAND_PATCH_LAYOUT if x[0]==name)
        full,roi,*_=prepare(name)
        z=np.load(folder/(name+'_'+row['method']+'.npz'));p=z['positions'];R=production_frames(p,r,c,name)
        if row['method'] != 'proposed' and 'uv' in z.files:
            # Baselines use the differentiable piecewise-linear UV inverse map,
            # not the production body-origin sign heuristic of the proposed model.
            uv=z['uv'];_,ids,_=backmap(roi,uv,query_grid(r,c));R[:]=np.nan
            for i,f in enumerate(ids):
                if f<0:continue
                vs=roi.vertices[roi.faces[f]];us=uv[roi.faces[f]]
                duv=np.column_stack((us[1]-us[0],us[2]-us[0]))
                if abs(np.linalg.det(duv))<1e-14:continue
                jac=np.column_stack((vs[1]-vs[0],vs[2]-vs[0]))@np.linalg.inv(duv)
                normal=roi.face_normals[f];col=jac[:,0]/np.linalg.norm(jac[:,0])
                rowdir=np.cross(normal,col);rowdir/=np.linalg.norm(rowdir)
                R[i]=np.column_stack((col,rowdir,normal))
            row['normal_definition']='piecewise-linear inverse UV Jacobian, with original STL facet outward orientation; zero normal error is structural, not independent evidence'
        else:row['normal_definition']='frozen production finite-difference frame and body-origin orientation'
        row.update(evaluate(full,roi,p,R,r,c,z['uv'] if 'uv' in z.files else None))
        row['normal_defined_taxels']=int(np.isfinite(R).all((1,2)).sum())
        row['normal_frame_contract']='STL-local; proposed uses exact production body transform; baselines use inverse UV derivatives'
        np.savez_compressed(dest/(name+'_'+row['method']+'.npz'),positions=p,rotations=R,normals=R[:,:,2],row_index=np.repeat(np.arange(r),c),col_index=np.tile(np.arange(c),r),patch_id=np.repeat(name,r*c))
    savejson(folder/'metrics_final.json',records)
    fields=list(dict.fromkeys(k for x in records for k in x))
    with (folder/'metrics_final.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
if __name__=='__main__':verify(OUT/'full_aligned')
