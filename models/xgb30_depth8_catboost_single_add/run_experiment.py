"""Independent depth8 additions; reuse five prior audited summary rows."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import importlib.util,json,os,traceback
P=Path(__file__).resolve().parent;R=P.parents[1]
s=importlib.util.spec_from_file_location('single_add_depth8_fit',R/'models/xgb30_teammate_single_add/run_experiment.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.HERE=P;e=m.engine
read=m.read;write=m.write;sha=m.sha
def initialize():m.P=read(P/'protocol.json');e.initialize()
def work(j):return m.fit_job(j)
def check():
 for path,h in read(P/'manifest.json')['hashes'].items():assert sha(Path(path))==h,path
def prepare():
 (P/'runs').mkdir(exist_ok=True,parents=True);(P/'qa').mkdir(exist_ok=True)
 if (P/'manifest.json').exists():check();return
 union=R/'models/xgb30_depth8_catboost_union'; prior=R/'models/xgb30_depth8_existing_add';assert read(union/'qa/post_run_audit.json')['all_passed'] and read(prior/'qa/post_run_audit.json')['all_passed'];u=read(union/'protocol.json');old=read(prior/'results.json');op=read(prior/'protocol.json');cleanup=read(prior/'qa/post_cleanup.json');assert cleanup['status']=='complete';names=u['added'];assert len(names)==44 and len(set(names))==44
 historical={r['added']:r for r in old['candidates']};assert len(historical)==5 and set(historical)<=set(names);base=old['depth8_baseline'];assert base['pooled']['utility']==260140 and u['baseline_depth8']==base
 for c,r in historical.items():assert r['features']==op['features']+[c] and len(r['jobs'])==5 and r['gain_vs_d8']==r['pooled']['utility']-260140
 p={k:op[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','config','features']};p.update(columns={c:u['columns'][c] for c in u['features']+names},baseline=base,baseline_depth5=old['depth5_baseline'],historical=historical,all_candidates=names,reused={j['run_id']:str(prior/'runs'/j['run_id']) for j in base['jobs']},workers=4,threads=4)
 e.initialize(); groups=[];jobs=[]
 for i,c in enumerate(names):
  if c in historical:continue
  fs=p['features']+[c];group=[];aliases={}
  for k in range(1,6):
   spec=dict(kind='prefix',k=k);j=dict(run_id=f'add{i:02d}__prefix{k}',candidate_id=f'add{i:02d}',removed=None,added=c,features=fs,config=p['config'],spec=spec,split_sha256=e.split_key(spec));jobs.append(j);group.append(j);aliases[json.dumps(spec,sort_keys=True)]=j['run_id'];(P/'runs'/j['run_id']).mkdir(exist_ok=True)
  groups.append(dict(added=c,features=fs,jobs=group,aliases=aliases))
 assert len(groups)==39 and len(jobs)==195;p.update(groups=groups,jobs=jobs);write(P/'protocol.json',p)
 paths=[P/'README.md',P/'run_experiment.py',P/'protocol.json',union/'protocol.json',union/'qa/post_run_audit.json',prior/'protocol.json',prior/'results.json',prior/'qa/post_run_audit.json',prior/'qa/post_cleanup.json',R/'models/xgb30_teammate_single_add/run_experiment.py',R/'models/xgb34_training_search/run_search.py',R/'models/core_baseline/run_core.py',R/'models/capacity_comparison/model_io.py']+[Path(v['path']) for v in p['columns'].values()]+[R/'models/block_feature_selection/columns'/f'{c}.npy' for c in ['ID','y','fold']]
 for j in base['jobs']:paths.extend(prior/'runs'/j['run_id']/v for v in ['result.json','scores.npz','schema.json','native_parameters.json'])
 for r in historical.values():
  for j in r['jobs']:
   for v in ['result.json','schema.json','native_parameters.json']:paths.append(prior/'runs'/j['run_id']/v)
 write(P/'manifest.json',dict(hashes={str(x):sha(x) for x in dict.fromkeys(paths)}));write(P/'qa/preflight.json',dict(all_passed=True,baseline_inputs=30,candidates=44,new_candidates=39,new_fits=195,prior_audited_candidates=5,prior_nonwinner_probabilities_cleaned=True,no_test=True));print('PREFLIGHT_COMPLETE_NEW195_REUSE5',flush=True)
def summarize():
 p=m.P;old=e.validate;e.validate=m.validate
 try:
  base=e.policy_result(p['config'],'forward_oof',p['baseline']['jobs'],p['baseline']['aliases']);assert base['pooled']==p['baseline']['pooled'] and base['folds']==p['baseline']['folds']; rows=[]
  for c in p['groups']:
   r=e.policy_result(p['config'],'forward_oof',c['jobs'],c['aliases']);r.update(added=c['added'],features=c['features'],jobs=c['jobs'],aliases=c['aliases'],gain=r['pooled']['utility']-base['pooled']['utility'],provenance='new_fits');rows.append(r)
  for c,r in p['historical'].items():r={**r,'gain':r['gain_vs_d8'],'provenance':'prior_audited_summary'};rows.append(r)
  order={c:i for i,c in enumerate(p['all_candidates'])};rows.sort(key=lambda r:(-r['gain'],order[r['added']]));write(P/'results.json',dict(baseline=base,baseline_depth5=p['baseline_depth5'],rows=rows));write(P/'progress.json',dict(stage='complete; independent audit pending',completed=195,total=195));print('TRAINING_COMPLETE_AUDIT_PENDING',flush=True)
 finally:e.validate=old
def main():
 prepare();initialize();check();fd=os.open(P/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  pending=[]
  for j in m.P['jobs']:
   if (P/'runs'/j['run_id']/'result.json').exists():m.validate(j)
   else:pending.append(j)
  with ProcessPoolExecutor(max_workers=4,initializer=initialize) as pool:
   for f in as_completed([pool.submit(work,j) for j in pending]):print('FIT_COMPLETE',*f.result(),flush=True);write(P/'progress.json',dict(stage='training',completed=len(list((P/'runs').glob('*/result.json'))),total=195,workers=4,threads=4))
  check();summarize()
 except Exception:write(P/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(P/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
