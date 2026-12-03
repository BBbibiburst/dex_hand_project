"""Shared downstream driver, independent output only. No core kernel edits."""
import sys,os,json,time,subprocess,traceback,argparse,hashlib,fcntl
from pathlib import Path
from dataclasses import asdict
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];sys.path.insert(0,str(ROOT));os.environ.setdefault('MUJOCO_GL','egl')
from source.rl.grasp_edit.templates import discover_grasp_attempts,build_grasp_edit_templates
from source.verification.strict_replay import strict_replay_manifest
from tools.grasping import batch_grasp_edit as batch
p=argparse.ArgumentParser();p.add_argument('--object-id',required=True);p.add_argument('--method',required=True);p.add_argument('--resume-after-evolution',action='store_true');args=p.parse_args();oid=args.object_id;method=args.method;slug=oid.replace(':','_');base=OUT/'methods'/method;case=base/'cases'/slug;case.mkdir(parents=True,exist_ok=args.resume_after_evolution);grasp=base/'grasp'/slug;poolpath=OUT/'pools'/method/slug/'pool.json';pool=json.loads(poolpath.read_text());start=time.monotonic()
r={'object_id':oid,'method':method,'status':'RUNNING','native_count':pool['native_count'],'legal_count':pool['legal_count'],'pool_sha256':hashlib.sha256(poolpath.read_bytes()).hexdigest(),'selected_seed_count':0,'seed_execution_successes':0,'dexevolve_success':False,'default_new_success':False,'recovery_new_success':False,'ppo_new_success':False,'final_strict_executed':False,'final_strict_success':None,'times':{'candidate_preparation_wall_s':pool['preparation_wall_s']},'phase_errors':[]}
prior_wall=0.
if args.resume_after_evolution:
 old=json.loads((case/'result.json').read_text())
 if old.get('status')!='PROGRAM_ERROR':raise RuntimeError('Resume only the interrupted PROGRAM_ERROR record')
 if old.get('pool_sha256')!=r['pool_sha256']:raise RuntimeError('Input pool changed')
 cached=json.loads((grasp/'run.json').read_text())
 if len(cached.get('history',[]))!=16:raise RuntimeError('Missing complete cached evolution')
 archive=case/'resume_backup';archive.mkdir(exist_ok=False)
 (archive/'result.json').write_bytes((case/'result.json').read_bytes())
 sources=[x for x in grasp.rglob('*') if x.is_file()]+[case/'evolve_console.log']
 (case/'evolution_hashes_before_resume.json').write_text(json.dumps({str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in sources},indent=2))
 r=old;r['status']='RUNNING';r.pop('error',None);r.pop('traceback',None);prior_wall=r['times'].get('total_pipeline_wall_s',0.)
 r['resumed_after_evolution']=True;r['evolution_reexecuted']=False
def save():
 tmp=case/'result.tmp';tmp.write_text(json.dumps(r,ensure_ascii=False,indent=2));tmp.replace(case/'result.json')
def lattice(root,lift):
 t=time.monotonic()
 try:
  templ=build_grasp_edit_templates(oid,output_root=root,grasp_roots=(base/'grasp',),base_candidates=3,maximum_templates=12,maximum_executions=32,execution_lift_height=lift,seed=0,overwrite=False,failed_only=False,verbose=True);return templ,time.monotonic()-t
 except (FileNotFoundError,RuntimeError) as e:
  if isinstance(e,RuntimeError) and 'no usable reachable wrist-lattice templates' not in str(e).lower():raise
  r['phase_errors'].append({'phase':'default' if lift==.065 else 'recovery','error':str(e)});return (),time.monotonic()-t
try:
 assert pool['legal_count']==pool['native_count'] and pool['native_count']>0,'Invalid/empty pool: preserve, do not substitute'
 t=time.monotonic();log=case/'evolve_console.log'
 if args.resume_after_evolution:
  from types import SimpleNamespace
  cp=SimpleNamespace(returncode=r['evolve_exit_code'])
 else:
  with log.open('x') as f:
   cp=subprocess.run([sys.executable,str(OUT/'imported_evolve.py'),'--candidate-pool',str(poolpath),'--object-id',oid,'--seed','0','--graspqp-seeds',str(pool['native_count']),'--graspqp-executions','12','--population','24','--offspring','12','--generations','16','--archive-candidates','6','--device','cuda:0','--output',str(grasp)],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','MUJOCO_GL':'egl'})
  r['times']['seed_and_evolution_wall_s']=time.monotonic()-t;r['evolve_exit_code']=cp.returncode
 selection=grasp/'input_selection.json'
 if selection.is_file():
  sel=json.loads(selection.read_text());r.update(ik_reachable_count=sel['ik_reachable_count'],selected_seed_count=len(sel['selected_seed_indices']),selected_seed_indices=sel['selected_seed_indices']);historic=[x['seed_index'] for x in pool['historical_dexevolve_inputs']];r['historical_selected_seed_indices']=historic;r['historical_selection_matches']=historic==sel['selected_seed_indices'] if historic else None
 attempts=[]
 for f in sorted((grasp/'graspqp_attempts').glob('rank_*/manifest.json')):
  d=json.loads(f.read_text());attempts.append({'manifest':str(f),'seed_index':d['candidate']['seed_index'],'success':d['success'],'failure_reason':d.get('failure_reason')})
 r['seed_execution_count']=len(attempts);r['seed_execution_successes']=sum(x['success'] for x in attempts);None if args.resume_after_evolution else (case/'seed_execution_records.json').write_text(json.dumps(attempts,ensure_ascii=False,indent=2))
 rr=grasp/'run.json';run=json.loads(rr.read_text()) if rr.is_file() else {};r['dexevolve_success']=bool(run.get('success',False));r['evolution_completed']=bool(run.get('history')) or '[timing] dexevolve=' in log.read_text();r['times'].update(run.get('timings',{}));r['full_source_count']=len(discover_grasp_attempts(oid,roots=(base/'grasp',),maximum=3));r['candidate_generation_failed']=False
 if cp.returncode:
  text=log.read_text();expected=(cp.returncode==2 and rr.is_file() and run.get('success') is False) or any(x in text for x in ['GraspQP produced no RM75B-reachable candidates.','DexEvolve archive has no strictly RM75B-reachable survivors.','DexEvolve archive has no strict execution with sustained thumb-opposed contact.'])
  if not expected:raise RuntimeError('Imported evolution entry program failure; inspect '+str(log))
  r['phase_errors'].append({'phase':'seed_reachability' if r.get('ik_reachable_count',0)==0 else 'evolution','error':text.splitlines()[-1] if text.splitlines() else 'nonzero exit'})
 save();final=None;active=base/'lattice';lift=.065;edit=.35
 if r['dexevolve_success']:final=grasp/'manifest.json';r['exit_stage']='dexevolve'
 else:
  default,elapsed=lattice(active,.065);r['times']['default_lattice_wall_s']=elapsed;r['default_templates']=len(default);success=[x for x in default if x.success]
  if success:r['default_new_success']=True;final=success[0].manifest;r['exit_stage']='default_lattice'
  else:
   recovery,elapsed=lattice(base/'lattice/recovery_lift_085mm',.085);r['times']['recovery_wall_s']=elapsed;r['recovery_templates']=len(recovery)
   # Keep exactly the existing preference rule for recovery templates.
   templates=recovery if recovery or not default else default
   if recovery:active=base/'lattice/recovery_lift_085mm';lift=.085;edit=.20
   success=[x for x in templates if x.success]
   if success:r['recovery_new_success']=True;final=success[0].manifest;r['exit_stage']='recovery'
   elif templates:
    b=batch.build_parser().parse_args([]);b.device='cuda:0';b.seed=0;b.num_envs=64;b.initial_updates=5;b.mid_updates=10;b.max_updates=15;b.base_candidates=3;b.lattice_max_templates=12;b.lattice_max_executions=32;b.execution_lift_height=lift;b.hand_edit_fraction=edit;b.lattice_root=active;b.resume_existing_rl=False;b.verbose_child=False
    r['ppo_triggered']=True;t=time.monotonic();ppo_lock=(OUT/'ppo_gpu.lock').open('a');fcntl.flock(ppo_lock,fcntl.LOCK_EX);child=batch._adaptive_train(args=b,object_id=oid,grasp_roots=(base/'grasp',),root=ROOT,log_path=case/'ppo_console.log',rl_root=base/'rl');fcntl.flock(ppo_lock,fcntl.LOCK_UN);ppo_lock.close();r['times']['ppo_wall_s']=time.monotonic()-t;r['ppo_exit_code']=child.returncode
    if child.returncode not in (0,2):raise RuntimeError('PPO program failure; inspect ppo_console.log')
    best=base/'rl'/slug/'best_trajectory/manifest.json'
    if best.is_file():r['ppo_new_success']=True;final=best;r['exit_stage']='ppo'
   else:r['ppo_triggered']=False;r['phase_errors'].append({'phase':'ppo','error':'No valid complete reachable template; not executed'})
 if final is not None:
  t=time.monotonic();result=strict_replay_manifest(final,use_cache=False);r['times']['final_strict_wall_s']=time.monotonic()-t;(case/'final_strict.json').write_text(json.dumps(asdict(result),ensure_ascii=False,indent=2));r.update(final_strict_executed=True,final_strict_success=result.success,final_manifest=str(final));r['status']='COMPLETED'
 else:r['status']='NO_SUCCESSFUL_FINAL_TRAJECTORY';r['failure_category']='mechanical_arm_reachability' if r.get('ik_reachable_count',0)==0 else 'physical_optimization_or_recovery'
except Exception as e:r.update(status='PROGRAM_ERROR',error=repr(e),traceback=traceback.format_exc());print(traceback.format_exc(),flush=True)
finally:
 elapsed=time.monotonic()-start
 if args.resume_after_evolution:r['times']['resume_downstream_wall_s']=elapsed
 r['times']['total_pipeline_wall_s']=prior_wall+elapsed
 if args.resume_after_evolution:
  hashes=json.loads((case/'evolution_hashes_before_resume.json').read_text());changed=[x for x,h in hashes.items() if hashlib.sha256(Path(x).read_bytes()).hexdigest()!=h];(case/'evolution_hash_check_after_resume.json').write_text(json.dumps({'checked':len(hashes),'changed':changed},indent=2))
 save();print('FINAL_CASE',json.dumps(r,ensure_ascii=False),flush=True)
sys.exit(1 if r['status']=='PROGRAM_ERROR' else 0)
