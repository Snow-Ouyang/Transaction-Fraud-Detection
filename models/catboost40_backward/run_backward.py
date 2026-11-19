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
 original=read(SOURCE/'protocol.json');P={k:original[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','features','config','columns','reused']};P.update(workers=6,threads=4,maximum_single_step_loss=200,round0_candidates=original['candidates'][1:],initial_baseline_candidate=original['candidates'][0],external_runs={})
 for j in original['jobs']:
  folder=SOURCE/'runs'/j['run_id']
  if (folder/'result.json').exists():P['external_runs'][j['run_id']]=str(folder)
 write(HERE/'protocol.json',P);initialize()
 paths=[Path(__file__),HERE/'protocol.json',HERE/'plan.json',SOURCE/'protocol.json',SOURCE/'manifest.json',SOURCE/'feature_manifest.json',SOURCE/'qa/reconstructed_features.json',SOURCE/'user_flow_switch.json',ROOT/'models/capacity_comparison/model_io.py',ROOT/'models/core_baseline/run_core.py',e.HERE/'run_search.py',e.HERE/'month.npy']+[ROOT/'models/block_feature_selection/columns'/f'{c}.npy' for c in ['ID','y','fold']]+[Path(P['columns'][c]['path']) for c in P['features']]
 for j in original['jobs']:
  if j['run_id'] in P['external_runs'] or j['run_id'] in P['reused']:
   validate(j);folder=folder_for(j);paths += [folder/n for n in ['scores.npz','schema.json','native_parameters.json','result.json']]
 write(HERE/'manifest.json',dict(hashes={q.relative_to(ROOT).as_posix():sha(q) for q in dict.fromkeys(paths)}));base=evaluate([P['initial_baseline_candidate']])[0];assert len(base['features'])==40
 write(HERE/'baseline40.json',base);write(HERE/'state.json',dict(status='running',round=0,current=base,best_score_model=base,accepted=[],completed_rounds=[]));write(HERE/'qa/preflight.json',dict(all_passed=True,initial_inputs=40,reused_successful_newfits=len(P['external_runs']),reused_historical_prefix5=1,step_loss_limit=200,full_remaining_pool_every_round=True,no_addition_stage=True,no_test=True));progress('prepared; successful fits reused')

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
 state=read(HERE/'state.json') if (HERE/'state.json').exists() else {};write(HERE/'progress.json',dict(stage=stage,round=state.get('round',0),current_inputs=len(state['current']['features']) if state else 40,accepted_deletions=[r['removed'] for r in state.get('accepted',[])],completed_own_fits=len(list((HERE/'runs').glob('*/result.json'))),reused_source_fits=len(P.get('external_runs',{}))+1,updated_utc=e.stamp()))
def evaluate(candidates):
 old=e.validate;e.validate=validate;rows=[]
 try:
  for c in candidates:
   r=e.policy_result(P['config'],'forward_oof',c['jobs'],c['aliases']);r.update(removed=c['removed'],features=c['features'],candidate_id=c['id'],jobs=c['jobs'],aliases=c['aliases']);rows.append(r)
 finally:e.validate=old
 return rows
def make_round(state):
 n=state['round'];path=HERE/'rounds'/f'round{n:03d}.json'
 if path.exists():
  plan=read(path);assert plan['baseline']==state['current'];return plan
 if n==0:cs=P['round0_candidates']
 else:
  cs=[]
  for i,f in enumerate(state['current']['features']):
   cid=f'r{n:03d}_drop{i:02d}';features=[c for c in state['current']['features'] if c!=f];jobs=[];aliases={}
   for k in range(1,6):
    spec=dict(kind='prefix',k=k);job=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=f,added=None,features=features,config=P['config'],spec=spec,split_sha256=e.split_key(spec));jobs.append(job);aliases[json.dumps(spec,sort_keys=True)]=job['run_id']
   cs.append(dict(id=cid,removed=f,added=None,features=features,jobs=jobs,aliases=aliases))
 for c in cs:
  for j in c['jobs']:
   q=HERE/'runs'/j['run_id'];q.mkdir(exist_ok=True);probe=q/'.probe';probe.write_text('ok');probe.unlink()
 plan=dict(round=n,baseline=state['current'],candidates=cs,jobs=[j for c in cs for j in c['jobs']],tie_break='baseline input order',criterion='accept highest score single deletion if gain >= -200,otherwise stop without deleting');write(path,plan);return plan
def train(plan):
 pending=[]
 for j in plan['jobs']:
  if (folder_for(j)/'result.json').exists():validate(j)
  else:pending.append(j)
 progress('training current full single-drop round')
 with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
  for future in as_completed([pool.submit(fit_job,j) for j in pending]):print('FIT_COMPLETE',*future.result(),flush=True);progress('training current full single-drop round')
def select_round(state,plan):
 rows=evaluate(plan['candidates']);base=state['current'];order={f:i for i,f in enumerate(base['features'])}
 for row in rows:row.update(gain=row['pooled']['utility']-base['pooled']['utility'],outer_score_gains=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(row['folds'],base['folds'])])
 rows.sort(key=lambda r:(-r['pooled']['utility'],order[r['removed']]));best=rows[0];accept=best['gain']>=-200;write(HERE/'rounds'/f"round{state['round']:03d}_results.json",rows);write(HERE/'qa'/f"round{state['round']:03d}.json",dict(all_passed=True,candidates=len(rows),complete_round=True,best=best['removed'],gain=best['gain'],accepted=accept))
 done=dict(round=state['round'],baseline_score=base['pooled']['utility'],baseline_inputs=len(base['features']),best_removed=best['removed'],gain=best['gain'],accepted=accept,candidate_score=best['pooled']['utility']);state['completed_rounds'].append(done)
 if accept:
  state['current']=best;state['accepted'].append(dict(round=state['round'],removed=best['removed'],gain=best['gain'],score=best['pooled']['utility'],inputs=len(best['features'])))
  if best['pooled']['utility']>state['best_score_model']['pooled']['utility']:state['best_score_model']=best
 state['round']+=1;write(HERE/'state.json',state);print('FULL_ROUND_QA_COMPLETE',done['round'],'accepted' if accept else 'stop',flush=True);return accept

def finish(reason):
 check();state=read(HERE/'state.json');state.update(status='complete',stop_reason=reason);write(HERE/'state.json',state);write(HERE/'selected_model.json',dict(model=state['current'],best_score_model=state['best_score_model'],production_unchanged=True,no_addition_stage=True,no_new_public_score=True));lines=['# CatBoost40循环单删：逐步损失门槛200','', '每轮对当前全部剩余变量单删，选择最高score；增量>=-200则实际删除并进入下一轮，最高增量<-200时停止且保留该变量。门槛是相对上一轮的单步损失，允许累计损失大于200；同时保留路径最高分候选供对比，不自动进入加变量。','', '|轮次|起点项数|起点score|本轮最优删项|增量|执行删除|结果score|','|---:|---:|---:|---|---:|---|---:|']
 for r in state['completed_rounds']:lines.append(f"|{r['round']}|{r['baseline_inputs']}|{r['baseline_score']}|{r['best_removed']}|{r['gain']:+}|{r['accepted']}|{r['candidate_score']}|")
 lines += ['',f"最终精简{len(state['current']['features'])}项，score{state['current']['pooled']['utility']}；路径最高score{state['best_score_model']['pooled']['utility']}，{len(state['best_score_model']['features'])}项。停止原因{reason}。",'', '每轮完整排名在rounds/roundNNN_results.json。固定d7/600/LR.05/L2=30/seed7406/has_timeTrue/未加权、原严格前推和此前阈值；每步实际重拟合全部剩余候选，不用旧单删结果机械拼接。旧40起点与14重建列来源保持，成功旧折复用。这里是反复选择的本地开发分数，非网站/隐藏分数或全局最优。无加变量、调参、加权、新特征、test、预测、Kaggle、push、原生封存。']
 (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');write(HERE/'qa/completion.json',dict(all_passed=True,complete_rounds=len(state['completed_rounds']),accepted_deletions=len(state['accepted']),stop_reason=reason,step_limit_verified=True,no_addition=True,no_test=True));progress('complete; awaiting independent audit');print('BACKWARD_TRAINING_COMPLETE',reason,flush=True)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');a=parser.parse_args();prepare();initialize();check()
 if a.prepare_only:return
 fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  while True:
   state=read(HERE/'state.json')
   if state['status']=='complete':return
   if len(state['current']['features'])<=1:finish('ONE_FEATURE_REMAINS');return
   plan=make_round(state);train(plan)
   if not select_round(state,plan):finish('BEST_SINGLE_DELETION_LOSS_EXCEEDS_200');return
 except Exception:write(HERE/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(HERE/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
