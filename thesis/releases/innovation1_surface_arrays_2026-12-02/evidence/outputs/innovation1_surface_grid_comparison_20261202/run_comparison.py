"""Offline, isolated geometry comparison; production sources remain read-only."""
from pathlib import Path
import sys, os, json, time, csv, hashlib, subprocess, importlib.util, traceback
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(OUT/'vendor'),str(ROOT)]
os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np, scipy, scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import dijkstra
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree
import trimesh, igl
from source.assets import DEX_HAND_MESH_DIR
from source.sensors.tactile.fitting.surfaces import grid_points_for_kind
from source.sensors.tactile.fitting.layout import DEX_HAND_PATCH_LAYOUT
from source.sensors.tactile.dex_hand import _taxel_frame, _orient_frame_outward

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savejson(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else float(a)))
def prepare(name):
    path=DEX_HAND_MESH_DIR/(name+'.STL'); full=trimesh.load(path,process=True)
    direction=np.array([-1.,0,0]) if 'palm' in name else np.array([0.,0,1.])
    # One shared surface-selection rule, fixed before measurements. No filling holes.
    indices=np.where(full.face_normals@direction > -0.01)[0]
    sub=full.submesh([indices],append=True)
    components=sub.split(only_watertight=False); roi=max(components,key=lambda m:m.area)
    # Anchor orientation is original local mesh axes, NOT any tested method's output.
    axes=(2,1) if 'palm' in name else ((1,0) if name.startswith('skin_4_') else (0,1))
    signs=np.array([1.,-1.]) if 'palm' in name else (np.array([1.,1.]) if name.startswith('skin_4_2') else np.array([-1.,1.]))
    chart=roi.vertices[:,axes].copy()*signs; low=chart.min(0); span=np.ptp(chart,axis=0)
    chart=(chart-low)/span
    loops=igl.boundary_loop_all(np.asarray(roi.faces,dtype=np.int64))
    b=np.unique(np.concatenate(loops)).astype(np.int64)
    return full,roi,chart,b,dict(mesh=str(path.relative_to(ROOT)),sha256=sha(path),outward_axis=direction.tolist(),chart_axes=list(axes),chart_signs=signs.tolist(),chart_low=low.tolist(),chart_span=span.tolist(),original_faces=len(full.faces),roi_faces=len(roi.faces),discarded_components=len(components)-1,boundary_loop_sizes=[len(x) for x in loops],roi_euler=roi.euler_number)

def query_grid(r,c):
    u,v=np.meshgrid((np.arange(c)+.5)/c,(np.arange(r)+.5)/r)
    return np.c_[u.ravel(),v.ravel()]

def backmap(mesh,uv,q):
    tri=uv[mesh.faces]; a=tri[:,0]; d1=tri[:,1]-a;d2=tri[:,2]-a
    den=d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0]
    p=np.full((len(q),3),np.nan);ids=np.full(len(q),-1,dtype=int);multiplicity=np.zeros(len(q),int)
    for i,x in enumerate(q):
        w=x-a
        v=(w[:,0]*d2[:,1]-w[:,1]*d2[:,0])/np.where(abs(den)>1e-14,den,np.nan)
        z=(d1[:,0]*w[:,1]-d1[:,1]*w[:,0])/np.where(abs(den)>1e-14,den,np.nan)
        ok=np.where((v>=-1e-9)&(z>=-1e-9)&(v+z<=1+1e-9))[0]
        multiplicity[i]=len(ok)
        if len(ok):
            j=ok[0];p[i]=(1-v[j]-z[j])*mesh.vertices[mesh.faces[j,0]]+v[j]*mesh.vertices[mesh.faces[j,1]]+z[j]*mesh.vertices[mesh.faces[j,2]];ids[i]=j
    return p,ids,multiplicity

def authalic_uv(V,F,b,bc):
    """Small SciPy adapter of CGAL v6.0's directed authalic weight formula.
    w_ij=sum_{adjacent faces}(cot(angle at j))/||vi-vj||^2.
    No clamping, no remeshing, no replacement by harmonic/cotangent weights.
    """
    ii=[];jj=[];ww=[]
    for i,j,k in [(0,1,2),(1,2,0),(2,0,1),(1,0,2),(2,1,0),(0,2,1)]:
        e=V[F[:,i]]-V[F[:,j]]; f=V[F[:,k]]-V[F[:,j]]
        cot=np.einsum('ij,ij->i',e,f)/np.maximum(np.linalg.norm(np.cross(e,f),axis=1),1e-30)
        w=cot/np.maximum(np.einsum('ij,ij->i',e,e),1e-30)
        ii.extend(F[:,i]);jj.extend(F[:,j]);ww.extend(w)
    W=sp.coo_matrix((ww,(ii,jj)),shape=(len(V),len(V))).tocsr();L=sp.diags(np.asarray(W.sum(1)).ravel())-W
    free=np.setdiff1d(np.arange(len(V)),b);uv=np.zeros((len(V),2));uv[b]=bc
    uv[free]=spsolve(L[free][:,free],-L[free][:,b]@bc)
    return uv,dict(adapter='CGAL v6.0 formula + SciPy sparse Dirichlet solve; NOT CGAL binary',negative_directed_weights=int((W.data<0).sum()))

def spline_adaptation(roi,chart,q):
    """Tensor B-spline height-field supplementary adaptation, NOT a replication
    of the cited paper's plane-line constrained nonlinear section fitting.
    Kept explicitly separate from B2 faithful-reproduction status.
    """
    nk=8;deg=3;knots=np.r_[np.zeros(4),np.linspace(0,1,nk-deg+1)[1:-1],np.ones(4)]
    Bx=BSpline.design_matrix(chart[:,0],knots,deg).toarray();By=BSpline.design_matrix(chart[:,1],knots,deg).toarray()
    A=np.einsum('ni,nj->nij',Bx,By).reshape(len(chart),-1)
    coef=np.linalg.lstsq(A,roi.vertices,rcond=None)[0]
    Qx=BSpline.design_matrix(q[:,0],knots,deg).toarray();Qy=BSpline.design_matrix(q[:,1],knots,deg).toarray()
    return np.einsum('ni,nj->nij',Qx,Qy).reshape(len(q),-1)@coef,dict(degree=3,control_grid=[8,8],fit='fixed projected UV least squares, all ROI vertices',identity='SUPPLEMENTARY tensor B-spline; not B2 2023 reproduction')

def frames(p,r,c):
    grid=p.reshape(r,c,3);R=np.full((r*c,3,3),np.nan);center=np.nanmean(p,axis=0)
    for a in range(r):
        for b in range(c):
            try:R[a*c+b]=_orient_frame_outward(_taxel_frame(grid,a,b),grid[a,b],center)
            except (ValueError,FloatingPointError):pass
    return R

def stats(a,prefix):
    a=np.asarray(a);a=a[np.isfinite(a)]
    return {prefix+k:(float(v) if len(a) else None) for k,v in [('mean',np.mean(a) if len(a) else np.nan),('median',np.median(a) if len(a) else np.nan),('p95',np.percentile(a,95) if len(a) else np.nan),('max',np.max(a) if len(a) else np.nan)]}

def evaluate(full,roi,p,R,r,c,uv=None):
    ok=np.isfinite(p).all(1);n=len(p);d=np.full(n,np.nan);face=np.full(n,-1,int)
    if ok.any():_,dd,ff=trimesh.proximity.closest_point(full,p[ok]);d[ok]=dd;face[ok]=ff
    m={'target_taxels':n,'generated_taxels':int(ok.sum()),'missing_taxels':int((~ok).sum())}
    m.update(stats(d*1e3,'adherence_mm_'))
    angles=np.full(n,np.nan);rok=ok&np.isfinite(R).all((1,2))
    if rok.any():angles[rok]=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',R[rok,:,2],full.face_normals[face[rok]]),-1,1)))
    m.update(stats(angles,'normal_deg_'))
    g=p.reshape(r,c,3);lr=np.linalg.norm(np.diff(g,axis=0),axis=2);lc=np.linalg.norm(np.diff(g,axis=1),axis=2)
    for axis,a in [('row',lr),('col',lc)]:
        m.update(stats(a.ravel()*1e3,axis+'_spacing_mm_'));v=a[np.isfinite(a)];m[axis+'_spacing_cv']=float(np.std(v)/np.mean(v)) if len(v) else None
        m[axis+'_design_pitch_error']=None
    dup=int(ok.sum()-len(np.unique(np.round(p[ok],10),axis=0)))
    m['duplicate_taxels_1e10m']=dup;m['surface_valid_ratio_0p1mm']=float(((d<=1e-4)&ok).sum()/n)
    if full.is_watertight:
        inside=np.zeros(n,bool);inside[ok]=full.contains(p[ok]);m['inside_beyond_0p1mm']=int((inside&(d>1e-4)).sum());m['outside_beyond_0p1mm']=int((~inside&ok&(d>1e-4)).sum())
    else:m['inside_beyond_0p1mm']=None;m['outside_beyond_0p1mm']=None
    # Deterministic equal-area quadrature: four equal-area child-triangle centroids.
    tri=roi.triangles;A,B,C=tri[:,0],tri[:,1],tri[:,2];AB=(A+B)/2;BC=(B+C)/2;CA=(C+A)/2
    samples=np.concatenate([(A+AB+CA)/3,(B+AB+BC)/3,(C+BC+CA)/3,(AB+BC+CA)/3]);w=np.tile(roi.area_faces/4,4)
    if ok.any():
        nearest=cKDTree(p[ok]).query(samples)[0];m['coverage_fixed_1mm_area_fraction']=float(w[nearest<=.001].sum()/w.sum())
    else:m['coverage_fixed_1mm_area_fraction']=0.
    # Index continuity is checked from saved metadata. Folds are diagnosed against
    # nearest STL normals without flipping their sign to flatter the result.
    s1=np.cross(g[:-1,1:]-g[:-1,:-1],g[1:,:-1]-g[:-1,:-1]);s2=np.cross(g[1:,1:]-g[:-1,1:],g[1:,:-1]-g[:-1,1:])
    m['grid_cells']=int((r-1)*(c-1));m['opposed_cell_triangle_normals']=int((np.einsum('ijk,ijk->ij',s1,s2)<0).sum())
    ds=np.r_[lr.ravel(),lc.ravel()];finite=ds[np.isfinite(ds)];m['adjacency_over_3median']=int((finite>3*np.median(finite)).sum()) if len(finite) else None
    if uv is not None:
        a=uv[roi.faces];cross=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);sgn=1 if np.median(cross)>=0 else -1;m['uv_flipped_faces']=int((cross*sgn<-1e-12).sum());m['uv_degenerate_faces']=int((abs(cross)<=1e-12).sum())
        area=np.abs(cross)/2;rat=area/roi.area_faces;rat/=area.sum()/roi.area
        m['uv_relative_area_ratio_cv']=float(np.std(rat)/np.mean(rat))
    # Edge-graph geodesic approximation; detached Taxels projected to nearest vertex.
    edges=roi.edges_unique;weights=np.linalg.norm(roi.vertices[edges[:,0]]-roi.vertices[edges[:,1]],axis=1)
    G=sp.coo_matrix((np.r_[weights,weights],(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(roi.vertices),)*2).tocsr()
    if ok.all():
        ids=cKDTree(roi.vertices).query(p)[1];D=dijkstra(G,directed=False,indices=ids);idx=np.arange(n).reshape(r,c)
        for key,i,j in [('row',idx[:-1].ravel(),idx[1:].ravel()),('col',idx[:,:-1].ravel(),idx[:,1:].ravel())]:m.update(stats(D[i,ids[j]]*1e3,key+'_graph_geodesic_mm_'))
    return m

def run(smoke):
    ds=OUT/('smoke_aligned' if smoke else 'full_aligned');ds.mkdir(exist_ok=True)
    layout=DEX_HAND_PATCH_LAYOUT if not smoke else tuple(x for x in DEX_HAND_PATCH_LAYOUT if x[0] in ['skin_0_0_p','skin_0_2_p','skin_palm_p'])
    results=[]
    for name,r,c,kind in layout:
        t=time.perf_counter();full,roi,chart,b,meta=prepare(name);prep=time.perf_counter()-t
        np.savez_compressed(ds/(name+'_roi.npz'),vertices=roi.vertices,faces=roi.faces,chart=chart,boundary=b)
        savejson(ds/(name+'_protocol.json'),dict(**meta,rows=r,cols=c,preprocess_seconds=prep,design_pitch_source='NOT FOUND; never substitute proposed method distances as truth'))
        q=query_grid(r,c);lscm=None
        for method in ['proposed','LSCM','ARAP','DiscreteAuthalic']:
            t=time.perf_counter();detail={};uv=None
            try:
                if method=='proposed':p=grid_points_for_kind(kind,DEX_HAND_MESH_DIR/(name+'.STL'),r,c)
                elif method=='BSpline_supplementary':p,detail=spline_adaptation(roi,chart,q)
                else:
                    if method=='LSCM':uv,_=igl.lscm(roi.vertices,roi.faces.astype(np.int64),b,chart[b]);lscm=uv.copy()
                    elif method=='ARAP':
                        if lscm is None:raise RuntimeError('LSCM initial UV unavailable')
                        data=igl.ARAPData();data.max_iter=20
                        # Physical-size coordinates preserve the solver scale.
                        scale=np.linalg.norm(np.ptp(roi.vertices,axis=0));igl.arap_precomputation(roi.vertices/scale,roi.faces.astype(np.int64),2,b.astype(np.int32),data)
                        uv=igl.arap_solve(chart[b],data,lscm.copy());detail={'max_iter':20,'initialization':'LSCM','fixed_all_boundary_vertices':True}
                    else:uv,detail=authalic_uv(roi.vertices,roi.faces,b,chart[b])
                    if not np.isfinite(uv).all():raise RuntimeError('nonfinite UV')
                    p,ids,multiplicity=backmap(roi,uv,q);detail.update({'unmapped_indices':np.where(ids<0)[0].tolist(),'multi_hit_indices':np.where(multiplicity>1)[0].tolist()})
                gen=time.perf_counter()-t;R=frames(p,r,c);metrics=evaluate(full,roi,p,R,r,c,uv)
                np.savez_compressed(ds/(name+'_'+method+'.npz'),positions=p,rotations=R,normals=R[:,:,2],row_index=np.repeat(np.arange(r),c),col_index=np.tile(np.arange(c),r),patch_id=np.repeat(name,r*c),**({'uv':uv} if uv is not None else {}))
                row=dict(patch=name,method=method,status='COMPLETE' if metrics['missing_taxels']==0 else 'INCOMPLETE_GRID',rows=r,cols=c,preprocess_seconds=prep,generation_seconds=gen,**metrics)
                savejson(ds/(name+'_'+method+'_details.json'),detail)
            except Exception as e:
                row=dict(patch=name,method=method,status='FAILED',error=str(e),generation_seconds=time.perf_counter()-t);(ds/(name+'_'+method+'_error.txt')).write_text(traceback.format_exc())
            results.append(row);print(name,method,row['status'],row.get('generated_taxels'),row.get('adherence_mm_mean'),flush=True)
            savejson(ds/'metrics.json',results)
    fields=list(dict.fromkeys(k for x in results for k in x))
    with (ds/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(results)
    return results
if __name__=='__main__':run('--smoke' in sys.argv)
