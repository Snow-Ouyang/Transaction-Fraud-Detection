"""Fixed prior best CatBoost params on current30; independent single drops."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import importlib.util,json,os,time,traceback,gc,argparse,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('cb40_backward_engine',ROOT/'models/xgb34_training_search/run_search.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
read=e.read;write=e.write_json;sha=e.sha256;P=None

def initialize():
 global P
 P=read(HERE/'protocol.json');e.initialize()

def check():
 for p,h in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/p)==h,p

def atomic(path,value):
 tmp=path.with_name(path.name+'.tmp');e.write_json(tmp,value);os.replace(tmp,path)
write=atomic
SOURCE=ROOT/'models/catboost40_revisit'
def folder_for(j):
 key=j['run_id'];return Path(P['reused'].get(key,P['external_runs'].get(key,str(HERE/'runs'/key))))
def prepare():
 global P
 if (HERE/'manifest.json').exists():initialize();check();return
 for q in [HERE/'qa',HERE/'runs',HERE/'rounds']:q.mkdir(exist_ok=True,parents=True)
 source=ROOT/'models/catboost_postprune_additions';old=read(source/'protocol.json');lock=read(HERE/'candidate_lock.json');base=lock['baseline'];fm=read(HERE/'feature_manifest.json');assert read(HERE/'qa/features.json')['all_passed']
 P={k:old[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','config']};P['categorical_features']=list(set(P['categorical_features'])|{'peer__category'});P.update(features=base['features'],columns=fm['columns'],reused={},external_runs={},workers=6,threads=4,candidates=lock['candidates'],previous_candidates=lock['previous_candidates'],initial_baseline_candidate=dict(id=base['candidate_id'],removed=base['removed'],added=base.get('added'),features=base['features'],jobs=base['jobs'],aliases=base['aliases']))
 for c in [P['initial_baseline_candidate']]+P['previous_candidates']:
  for j in c['jobs']:P['external_runs'][j['run_id']]=str(source/'runs'/j['run_id'])
 write(HERE/'protocol.json',P);initialize()
 paths=[Path(__file__),HERE/'protocol.json',HERE/'candidate_lock.json',HERE/'feature_manifest.json',HERE/'qa/features.json',source/'rounds/round001_results.json',source/'rounds/round002_results.json']+[Path(v['path']) for v in P['columns'].values()]
 write(HERE/'manifest.json',dict(hashes={q.relative_to(ROOT).as_posix():sha(q) for q in dict.fromkeys(paths)}));got=evaluate([P['initial_baseline_candidate']])[0];assert got['pooled']==base['pooled'] and got['folds']==base['folds']
 for c in P['previous_candidates']:
  for j in c['jobs']:validate(j)
 write(HERE/'baseline.json',got);write(HERE/'state.json',dict(status='running',round=0,current=got,best_score_model=got,accepted=[],completed_rounds=[]));progress('prepared;34 baseline and145 earlier fits reused')

def validate(job):
 folder=folder_for(job);r=read(folder/'result.json')
 if job['run_id'] in P.get('reused',{}):assert job['run_id']=='baseline__prefix5' and r['fold']==5 and r['job']['features']==job['features'] and r['job']['config']==job['config']
 else:assert r['job']==job
 fit,score=e.masks(job['spec']);assert r['fit_n']==int(fit.sum()) and r.get('score_n',r.get('validation_n'))==int(score.sum());assert r['parameters']==e.parameters(P,'catboost',P['config'])
 for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json','native_sha256')]:assert sha(folder/name)==r[key]
 schema=read(folder/'schema.json');assert schema['features']==job['features'] and (job['removed'] is None or job['removed'] not in schema['features']);assert set(schema['categorical'])==set(job['features'])&set(P['categorical_features'])
 for c,levels in schema['categorical'].items():assert levels==sorted(pd.Series(np.load(P['columns'][c]['path'],mmap_mode='r')[fit]).astype(str).unique().tolist())
 a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],e.META['ID'][score]);assert np.isfinite(a['score']).all() and np.all((a['score']>=0)&(a['score']<=1));n=read(folder/'native_parameters.json')
 for key in ['depth','iterations','l2_leaf_reg','learning_rate']:assert np.isclose(n[key],P['config'][key],rtol=1e-6)
 assert n['random_seed']==7406 and (n.get('has_time') is True or (not schema['categorical'] and r.get('actual_constructor',r['parameters']).get('has_time') is True)) and n['boosting_type']=='Plain' and (n.get('counter_calc_method')=='SkipTest' or (not schema['categorical'] and r.get('actual_constructor',r['parameters']).get('counter_calc_method')=='SkipTest'));assert n.get('class_weights',[]) in [[],[1,1]] and n.get('auto_class_weights','None')=='None';assert r.get('actual_constructor',r['parameters'])['thread_count']==4 and r.get('tree_count',n['iterations'])==600
 return pd.Series(a['score'],index=np.flatnonzero(score)),r

def fit_job(job):
 folder=HERE/'runs'/job['run_id']
 if job['run_id'] in P.get('reused',{}) or job['run_id'] in P['external_runs'] or (folder/'result.json').exists():validate(job);return job['run_id'],'reused'
 tick=time.perf_counter();fit,score=e.masks(job['spec']);frame=pd.DataFrame({c:np.load(P['columns'][c]['path'],mmap_mode='r') for c in job['features']},copy=False);f=frame.loc[fit];d=frame.loc[score];schema=e.schema_for(f,job['features'],P['categorical_features']);x=e.transform(f,schema,'catboost');xd=e.transform(d,schema,'catboost');model=e.make_model(P,'catboost',P['config'],job['features']);model.set_params(verbose=False);actual=model.get_params();expected=e.parameters(P,'catboost',P['config']);assert all(actual[k]==v for k,v in expected.items());start=time.perf_counter();model.fit(x,e.META['y'][fit]);secs=time.perf_counter()-start;start=time.perf_counter();prob=model.predict_proba(xd)[:,1].astype('float64');infer=time.perf_counter()-start;assert list(model.feature_names_)==job['features'];np.savez_compressed(folder/'scores.npz',ID=e.META['ID'][score],score=prob);write(folder/'schema.json',schema);write(folder/'native_parameters.json',model.get_all_params());write(folder/'result.json',dict(job=job,parameters=expected,actual_constructor=actual,tree_count=model.tree_count_,fit_n=int(fit.sum()),score_n=int(score.sum()),score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native_parameters.json'),training_seconds=secs,inference_seconds=infer,wall_seconds=time.perf_counter()-tick));validate(job);gc.collect();return job['run_id'],'trained'

def progress(stage):
 state=read(HERE/'state.json') if (HERE/'state.json').exists() else {};write(HERE/'progress.json',dict(stage=stage,round=state.get('round',0),current_inputs=len(state['current']['features']) if state else 40,accepted_additions=[r['added'] for r in state.get('accepted',[])],completed_own_fits=len(list((HERE/'runs').glob('*/result.json'))),reused_source_fits=len(P.get('external_runs',{})),updated_utc=e.stamp()))
def evaluate(candidates):
 old=e.validate;e.validate=validate;rows=[]
 try:
  for c in candidates:
   r=e.policy_result(P['config'],'forward_oof',c['jobs'],c['aliases']);r.update(removed=c.get('removed'),added=c.get('added'),features=c['features'],candidate_id=c['id'],jobs=c['jobs'],aliases=c['aliases']);rows.append(r)
 finally:e.validate=old
 return rows
def make_round(state):
 n=state['round'];path=HERE/'rounds'/f'round{n:03d}.json'
 if path.exists():
  plan=read(path);assert plan['baseline']==state['current'];return plan
 cs=[]
 remaining=[f for f in P['candidates'] if f not in state['current']['features']]
 for i,f in enumerate(remaining):
  cid=f'r{n:03d}_add{i:02d}';features=state['current']['features']+[f];jobs=[];aliases={}
  for k in range(1,6):
   spec=dict(kind='prefix',k=k);job=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=None,added=f,features=features,config=P['config'],spec=spec,split_sha256=e.split_key(spec));jobs.append(job);aliases[json.dumps(spec,sort_keys=True)]=job['run_id']
  cs.append(dict(id=cid,removed=None,added=f,features=features,jobs=jobs,aliases=aliases))
 if n==0:
  previous={c['added']:c for c in P['previous_candidates']};cs=[previous.get(c['added'],c) for c in cs]
 for c in cs:
  for j in c['jobs']:
   q=HERE/'runs'/j['run_id'];q.mkdir(exist_ok=True);probe=q/'.probe';probe.write_text('ok');probe.unlink()
 plan=dict(round=n,baseline=state['current'],candidates=cs,jobs=[j for c in cs for j in c['jobs']],tie_break='frozen candidate order',criterion='accept highest score single addition if gain >= 200,otherwise stop without adding');write(path,plan);return plan
def train(plan):
 pending=[]
 for j in plan['jobs']:
  if (folder_for(j)/'result.json').exists():validate(j)
  else:pending.append(j)
 progress('training current full single-add round')
 with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
  for future in as_completed([pool.submit(fit_job,j) for j in pending]):print('FIT_COMPLETE',*future.result(),flush=True);progress('training current full single-add round')
def select_round(state,plan):
 rows=evaluate(plan['candidates']);base=state['current'];order={f:i for i,f in enumerate(P['candidates'])}
 for row in rows:row.update(gain=row['pooled']['utility']-base['pooled']['utility'],outer_score_gains=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(row['folds'],base['folds'])])
 rows.sort(key=lambda r:(-r['pooled']['utility'],order[r['added']]));best=rows[0];accept=best['gain']>=200;write(HERE/'rounds'/f"round{state['round']:03d}_results.json",rows);write(HERE/'qa'/f"round{state['round']:03d}.json",dict(all_passed=True,candidates=len(rows),complete_round=True,best=best['added'],gain=best['gain'],accepted=accept))
 done=dict(round=state['round'],baseline_score=base['pooled']['utility'],baseline_inputs=len(base['features']),best_added=best['added'],gain=best['gain'],accepted=accept,candidate_score=best['pooled']['utility']);state['completed_rounds'].append(done)
 if accept:
  state['current']=best;state['accepted'].append(dict(round=state['round'],added=best['added'],gain=best['gain'],score=best['pooled']['utility'],inputs=len(best['features'])))
  if best['pooled']['utility']>state['best_score_model']['pooled']['utility']:state['best_score_model']=best
 state['round']+=1;write(HERE/'state.json',state);print('FULL_ROUND_QA_COMPLETE',done['round'],'accepted' if accept else 'stop',flush=True);return accept

def finish(reason):
 check();state=read(HERE/'state.json');state.update(status='complete',stop_reason=reason);write(HERE/'state.json',state);write(HERE/'selected_model.json',dict(model=state['current'],best_score_model=state['best_score_model'],production_unchanged=True,no_new_public_score=True));write(HERE/'qa/completion.json',dict(all_passed=True,complete_rounds=len(state['completed_rounds']),accepted_additions=len(state['accepted']),stop_reason=reason,no_test=True));(HERE/'FINDINGS.md').write_text('# CatBoost postprune additions\n\n'+json.dumps(state['completed_rounds'],ensure_ascii=False,indent=2)+'\n\nRepeated-selection local development scores; no public evaluation.\n',encoding='utf-8');progress('complete; awaiting independent audit')

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');a=parser.parse_args();prepare();initialize();check()
 if a.prepare_only:return
 fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  while True:
   state=read(HERE/'state.json')
   if state['status']=='complete':return
   if all(f in state['current']['features'] for f in P['candidates']):finish('CANDIDATES_EXHAUSTED');return
   plan=make_round(state);train(plan)
   if not select_round(state,plan):finish('BEST_SINGLE_ADDITION_GAIN_BELOW_200');return
 except Exception:write(HERE/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(HERE/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
