"""One union experiment, preserving audited depth8 and depth5 baselines."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import importlib.util,json,os,traceback
P=Path(__file__).resolve().parent;R=P.parents[1]
s=importlib.util.spec_from_file_location('union_fit_engine',R/'models/xgb30_teammate_single_add/run_experiment.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.HERE=P;e=m.engine
read=m.read;write=m.write;sha=m.sha
def initialize():m.P=read(P/'protocol.json');e.initialize()
def work(j):return m.fit_job(j)
def check():
 for path,h in read(P/'manifest.json')['hashes'].items():assert sha(Path(path))==h,path
def prepare():
 (P/'runs').mkdir(exist_ok=True,parents=True);(P/'qa').mkdir(exist_ok=True)
 if (P/'manifest.json').exists():check();return
 previous=R/'models/xgb30_depth8_existing_add'; assert read(previous/'qa/post_run_audit.json')['all_passed'];old=read(previous/'protocol.json');result=read(previous/'results.json'); cb=read(R/'models/teammate_lightweight_backward/rounds/round003_results.json')[0]; assert cb['drop']=='speed_kmh' and len(cb['features'])==46
 source=read(R/'models/xgb30_teammate_single_add/candidate_sources.json');records={v['original']:v for v in source['records']}; assert {v['feature'] for v in source['excluded']}=={'peer__amt','peer__rel_category_1d'}
 fm=read(R/'models/teammate_exact_lofo/feature_manifest.json'); assert read(R/'models/teammate_exact_lofo/qa/features.json')['all_passed']; orig_records={v['feature']:v for v in fm['records']}
 names=[];columns={}
 for c in cb['features']:
  if c in ['amt','rel_category_1d']:continue
  rec=records[c]; name=rec['feature']; info=rec['column']; prior=orig_records[c];assert name not in old['features'] and sha(Path(info['path']))==prior['sha256'];assert bool(info['categorical'])==bool(fm['columns'][c]['categorical']);names.append(name);columns[name]=info
 assert len(names)==44 and len(set(names))==44 and 'peer__hour' in names and not columns['peer__hour']['categorical'] and columns['peer__category']['categorical'];features=old['features']+names;assert len(set(features))==74
 p={k:old[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','config','features']};p['columns']={c:old['columns'][c] for c in p['features']};p['columns'].update(columns);p['union_features']=features;p['added']=names;p['baseline_depth8']=result['depth8_baseline'];p['baseline_depth5']=result['depth5_baseline'];p['reused']={j['run_id']:str(previous/'runs'/j['run_id']) for j in p['baseline_depth8']['jobs']}
 e.initialize();jobs=[];aliases={}
 for k in range(1,6):
  spec=dict(kind='prefix',k=k);j=dict(run_id=f'union__prefix{k}',candidate_id='union',removed=None,added='catboost46_missing_union',features=features,config=p['config'],spec=spec,split_sha256=e.split_key(spec));jobs.append(j);aliases[json.dumps(spec,sort_keys=True)]=j['run_id'];(P/'runs'/j['run_id']).mkdir(exist_ok=True)
 p.update(jobs=jobs,aliases=aliases);write(P/'protocol.json',p)
 paths=[P/'README.md',P/'run_experiment.py',P/'protocol.json',previous/'protocol.json',previous/'results.json',previous/'qa/post_run_audit.json',R/'models/xgb30_teammate_single_add/candidate_sources.json',R/'models/teammate_exact_lofo/feature_manifest.json',R/'models/teammate_exact_lofo/qa/features.json',R/'models/teammate_lightweight_backward/rounds/round003_results.json',R/'models/xgb30_teammate_single_add/run_experiment.py',R/'models/xgb34_training_search/run_search.py',R/'models/core_baseline/run_core.py',R/'models/capacity_comparison/model_io.py']+[Path(v['path']) for v in p['columns'].values()]+[R/'models/block_feature_selection/columns'/f'{c}.npy' for c in ['ID','y','fold']]
 for j in p['baseline_depth8']['jobs']:paths.extend(previous/'runs'/j['run_id']/v for v in ['result.json','scores.npz','schema.json','native_parameters.json'])
 write(P/'manifest.json',dict(hashes={str(v):sha(v) for v in dict.fromkeys(paths)}));write(P/'qa/preflight.json',dict(all_passed=True,cb46=46,already_present=['amt','peer__rel_category_1d'],added=names,union_inputs=74,prior_feature_sha_exact=True,numeric_hour_role_preserved=True,no_test=True));print('PREFLIGHT_COMPLETE_44_ADDED',flush=True)
def main():
 prepare();initialize();check();fd=os.open(P/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  pending=[]
  for j in m.P['jobs']:
   if (P/'runs'/j['run_id']/'result.json').exists():m.validate(j)
   else:pending.append(j)
  with ProcessPoolExecutor(max_workers=3,initializer=initialize) as pool:
   for f in as_completed([pool.submit(work,j) for j in pending]):print('FIT_COMPLETE',*f.result(),flush=True);write(P/'progress.json',dict(stage='union training',completed=len(list((P/'runs').glob('*/result.json'))),total=5))
  old=e.validate;e.validate=m.validate
  try:
   p=m.P;b=e.policy_result(p['config'],'forward_oof',p['baseline_depth8']['jobs'],p['baseline_depth8']['aliases']);assert b['pooled']==p['baseline_depth8']['pooled'] and b['folds']==p['baseline_depth8']['folds'];u=e.policy_result(p['config'],'forward_oof',p['jobs'],p['aliases']);u.update(jobs=p['jobs'],aliases=p['aliases'],features=p['union_features']);write(P/'results.json',dict(depth5_baseline=p['baseline_depth5'],depth8_baseline=b,union=u,gain_vs_depth8=u['pooled']['utility']-b['pooled']['utility'],gain_vs_depth5=u['pooled']['utility']-p['baseline_depth5']['pooled']['utility']))
  finally:e.validate=old
  check();write(P/'progress.json',dict(stage='complete; independent audit pending',completed=5,total=5));print('TRAINING_COMPLETE_AUDIT_PENDING',flush=True)
 except Exception:write(P/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(P/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
