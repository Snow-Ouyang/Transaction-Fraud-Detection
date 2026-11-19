"""Fixed XGB30 depth8 factorial contrast with five historical candidates."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import importlib.util,json,os,traceback
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;R=P.parents[1]
s=importlib.util.spec_from_file_location('depth8_existing_engine',R/'models/xgb30_teammate_single_add/run_experiment.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.HERE=P;e=m.engine
read=m.read;write=m.write;sha=m.sha
NAMES=['peer__amt_over_max','peer__ncat_24h','peer__new_category','peer__cnt_24h','peer__rel_hour_7d']
def initialize():
 m.P=read(P/'protocol.json');e.initialize()
def work(j):
 return m.fit_job(j)
def check():
 for path,h in read(P/'manifest.json')['hashes'].items():assert sha(Path(path))==h,path
def prepare():
 (P/'runs').mkdir(exist_ok=True,parents=True);(P/'qa').mkdir(exist_ok=True)
 if (P/'manifest.json').exists():check();return
 src=R/'models/xgb29_behavior_campaign';old=read(R/'models/xgb30_teammate_single_add/results.json');cs=read(R/'models/xgb30_teammate_single_add/candidate_sources.json');pre=read(R/'models/xgb30_teammate_single_add/qa/post_run_audit.json');assert pre['all_passed'];base=read(src/'selected_model.json')['model'];orig=read(src/'protocol.json');cur=read(R/'configs/current30_inputs.json');assert cur['features']==base['features'] and base['pooled']['utility']==260755
 config={**base['config'],'id':'depth8_n800','max_depth':8}; p={k:orig[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility']};p.update(config=config,features=base['features'],columns={c:cur['columns'][c]['source'] for c in cur['features']},baseline_depth5=base,historical_depth5={c:next(x for x in old if x['added']==c) for c in NAMES},reused={j['run_id']:str(src/'runs'/j['run_id']) for j in base['jobs']},workers=3,threads=4)
 p['columns'].update({c:cs['columns'][c] for c in NAMES});e.initialize(); groups=[];jobs=[]
 for i,c in enumerate([None]+NAMES):
  features=base['features']+([c] if c else []); group=[];aliases={}
  for k in range(1,6):
   spec=dict(kind='prefix',k=k);j=dict(run_id=f'd8_c{i:02d}__prefix{k}',candidate_id=f'c{i:02d}',removed=None,added=c,features=features,config=config,spec=spec,split_sha256=e.split_key(spec));group.append(j);jobs.append(j);aliases[json.dumps(spec,sort_keys=True)]=j['run_id'];(P/'runs'/j['run_id']).mkdir(exist_ok=True)
  groups.append(dict(added=c,features=features,jobs=group,aliases=aliases))
 p.update(groups=groups,jobs=jobs);write(P/'protocol.json',p)
 paths=[P/'README.md',P/'run_experiment.py',P/'protocol.json',src/'selected_model.json',src/'protocol.json',R/'configs/current30_inputs.json',R/'models/xgb30_teammate_single_add/results.json',R/'models/xgb30_teammate_single_add/candidate_sources.json',R/'models/xgb30_teammate_single_add/qa/post_run_audit.json',R/'models/xgb30_teammate_single_add/run_experiment.py',R/'models/xgb34_training_search/run_search.py',R/'models/capacity_comparison/model_io.py',R/'models/core_baseline/run_core.py']+[Path(v['path']) for v in p['columns'].values()]+[R/'models/block_feature_selection/columns'/f'{x}.npy' for x in ['ID','y','fold']]
 for j in base['jobs']:paths.extend(src/'runs'/j['run_id']/x for x in ['result.json','scores.npz','schema.json','native_parameters.json'])
 write(P/'manifest.json',dict(hashes={str(x):sha(x) for x in dict.fromkeys(paths)}));write(P/'qa/preflight.json',dict(all_passed=True,baseline_inputs=30,candidates=NAMES,new_fits=30,reused_depth5_fits=5,no_test=True));print('PREFLIGHT_COMPLETE',flush=True)
def summarize():
 old=e.validate;e.validate=m.validate
 try:
  p=m.P;original=e.policy_result(p['baseline_depth5']['config'],'forward_oof',p['baseline_depth5']['jobs'],p['baseline_depth5']['aliases']);assert original['pooled']==p['baseline_depth5']['pooled'] and original['folds']==p['baseline_depth5']['folds']
  rows=[]
  for g in p['groups']:
   row=e.policy_result(p['config'],'forward_oof',g['jobs'],g['aliases']);row.update(added=g['added'],features=g['features'],jobs=g['jobs'],aliases=g['aliases']);rows.append(row)
  b=rows[0]['pooled']['utility']
  for row in rows[1:]:
   old5=p['historical_depth5'][row['added']];row.update(gain_vs_d8=row['pooled']['utility']-b,old_depth5_gain=old5['gain'],interaction=(row['pooled']['utility']-b)-old5['gain'])
  write(P/'results.json',dict(depth5_baseline=original,depth8_baseline=rows[0],candidates=rows[1:]));write(P/'progress.json',dict(stage='training complete; independent audit pending',completed=30,total=30));print('TRAINING_COMPLETE_AUDIT_PENDING',flush=True)
 finally:e.validate=old
def main():
 prepare();initialize();check();fd=os.open(P/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  pending=[]
  for j in m.P['jobs']:
   if (P/'runs'/j['run_id']/'result.json').exists():m.validate(j)
   else:pending.append(j)
  with ProcessPoolExecutor(max_workers=3,initializer=initialize) as pool:
   for f in as_completed([pool.submit(work,j) for j in pending]):
    print('FIT_COMPLETE',*f.result(),flush=True);write(P/'progress.json',dict(stage='training',completed=len(list((P/'runs').glob('*/result.json'))),total=30,workers=3,threads=4))
  check();summarize()
 except Exception:write(P/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(P/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
