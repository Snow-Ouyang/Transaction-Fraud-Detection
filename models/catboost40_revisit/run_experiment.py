"""Fixed prior best CatBoost params on current30; independent single drops."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import importlib.util,json,os,time,traceback,gc,argparse,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('cb40_revisit_engine',ROOT/'models/xgb34_training_search/run_search.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
read=e.read;write=e.write_json;sha=e.sha256;P=None

def initialize():
 global P
 P=read(HERE/'protocol.json');e.initialize()

def check():
 for p,h in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/p)==h,p

def candidate(cid,features,removed=None,added=None):
 jobs=[];aliases={}
 for k in range(1,6):
  sp=dict(kind='prefix',k=k);j=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=removed,added=added,features=features,config=P['config'],spec=sp,split_sha256=e.split_key(sp));folder=HERE/'runs'/j['run_id'];folder.mkdir(exist_ok=True);jobs.append(j);aliases[json.dumps(sp,sort_keys=True)]=j['run_id']
 return dict(id=cid,removed=removed,added=added,features=features,jobs=jobs,aliases=aliases)
def folder_for(j):return Path(P['reused'][j['run_id']]) if j['run_id'] in P.get('reused',{}) else HERE/'runs'/j['run_id']
def prepare():
 global P
 if (HERE/'manifest.json').exists():initialize();check();return
 for q in [HERE/'qa',HERE/'runs']:q.mkdir(exist_ok=True,parents=True)
 assert read(HERE/'qa/reconstructed_features.json')['all_passed'];orig=read(ROOT/'models/block_positive_iteration3/protocol.json');m=read(ROOT/'models/block_positive_iteration3/selected_models.json')['models']['catboost'];fm=read(HERE/'feature_manifest.json');P={k:orig[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility']};P.update(features=m['features'],config=m['config'],columns=fm['columns'],workers=6,threads=4);e.initialize();assert len(P['features'])==40 and P['config']['depth']==7 and P['config']['iterations']==600
 P['candidates']=[candidate('baseline',P['features'])]+[candidate(f'drop{i:02d}',[c for c in P['features'] if c!=f],removed=f) for i,f in enumerate(P['features'])];P['jobs']=[j for c in P['candidates'] for j in c['jobs']]
 prior=read(ROOT/'models/block_positive_followup/selected_models.json')['models']['catboost'];assert prior['features']==P['features'] and prior['config']==P['config'];reuse=ROOT/'models/block_positive_followup/runs'/prior['run_id']/'block5';assert (reuse/'scores.npz').exists();P['reused']={'baseline__prefix5':str(reuse)};write(HERE/'protocol.json',P)
 paths=[Path(__file__),HERE/'protocol.json',HERE/'plan.json',HERE/'feature_manifest.json',HERE/'qa/reconstructed_features.json',ROOT/'models/block_positive_iteration3/protocol.json',ROOT/'models/block_positive_iteration3/selected_models.json',ROOT/'models/block_positive_followup/selected_models.json',ROOT/'configs/current30_inputs.json',ROOT/'models/capacity_comparison/model_io.py',ROOT/'models/core_baseline/run_core.py',e.HERE/'run_search.py',e.HERE/'month.npy']+[reuse/n for n in ['scores.npz','schema.json','native_parameters.json','result.json']]+[ROOT/'models/block_feature_selection/columns'/f'{c}.npy' for c in ['ID','y','fold']]
 hashes={q.relative_to(ROOT).as_posix():sha(q) for q in paths};hashes.update(fm['hashes']);hashes.update(fm['source_hashes']);write(HERE/'manifest.json',dict(hashes=hashes));write(HERE/'qa/preflight.json',dict(all_passed=True,initial_inputs=40,drop_candidates=40,new_drop_fits=204,reused_baseline_prefix5=1,max_add_candidates=11,no_test=True));initialize();validate(P['candidates'][0]['jobs'][-1]);check()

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
 if job['run_id'] in P.get('reused',{}) or (folder/'result.json').exists():validate(job);return job['run_id'],'reused'
 tick=time.perf_counter();fit,score=e.masks(job['spec']);frame=pd.DataFrame({c:np.load(P['columns'][c]['path'],mmap_mode='r') for c in job['features']},copy=False);f=frame.loc[fit];d=frame.loc[score];schema=e.schema_for(f,job['features'],P['categorical_features']);x=e.transform(f,schema,'catboost');xd=e.transform(d,schema,'catboost');model=e.make_model(P,'catboost',P['config'],job['features']);model.set_params(verbose=False);actual=model.get_params();expected=e.parameters(P,'catboost',P['config']);assert all(actual[k]==v for k,v in expected.items());start=time.perf_counter();model.fit(x,e.META['y'][fit]);secs=time.perf_counter()-start;start=time.perf_counter();prob=model.predict_proba(xd)[:,1].astype('float64');infer=time.perf_counter()-start;assert list(model.feature_names_)==job['features'];np.savez_compressed(folder/'scores.npz',ID=e.META['ID'][score],score=prob);write(folder/'schema.json',schema);write(folder/'native_parameters.json',model.get_all_params());write(folder/'result.json',dict(job=job,parameters=expected,actual_constructor=actual,tree_count=model.tree_count_,fit_n=int(fit.sum()),score_n=int(score.sum()),score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native_parameters.json'),training_seconds=secs,inference_seconds=infer,wall_seconds=time.perf_counter()-tick));validate(job);gc.collect();return job['run_id'],'trained'

def progress(stage):write(HERE/'progress.json',dict(stage=stage,completed_new_fits=len(list((HERE/'runs').glob('*/result.json'))),drop_stage_new_fits=204,updated_utc=e.stamp()))
def train(jobs,stage):
 pending=[]
 for j in jobs:
  if j['run_id'] in P.get('reused',{}) or (HERE/'runs'/j['run_id']/'result.json').exists():validate(j)
  else:pending.append(j)
 progress(stage)
 with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
  for future in as_completed([pool.submit(fit_job,j) for j in pending]):print('FIT_COMPLETE',*future.result(),flush=True);progress(stage)
def evaluate(candidates):
 old=e.validate;e.validate=validate;rows=[]
 try:
  for c in candidates:
   r=e.policy_result(P['config'],'forward_oof',c['jobs'],c['aliases']);r.update(removed=c['removed'],added=c['added'],features=c['features'],candidate_id=c['id'],jobs=c['jobs'],aliases=c['aliases']);rows.append(r)
 finally:e.validate=old
 return rows
def lock_additions():
 rows=evaluate(P['candidates']);base=rows[0]
 for r in rows:r.update(gain=r['pooled']['utility']-base['pooled']['utility'],outer_score_gains=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(r['folds'],base['folds'])])
 rows.sort(key=lambda r:(-r['pooled']['utility'],r['removed'] is not None,r['removed'] or ''));winner=rows[0];write(HERE/'drop_results.json',rows);write(HERE/'baseline40.json',base);write(HERE/'qa/drop_stage.json',dict(all_passed=True,candidates=41,unique_fits=205,new_fits=204,reused=1))
 missing=[f for f in read(ROOT/'configs/current30_inputs.json')['features'] if f not in winner['features']];assert len(missing)<=11;cs=[candidate(f'add{i:02d}',winner['features']+[f],added=f) for i,f in enumerate(missing)];lock=dict(baseline=winner,missing_features=missing,candidates=cs,jobs=[j for c in cs for j in c['jobs']],no_cumulative_addition=True)
 if (HERE/'addition_lock.json').exists():assert read(HERE/'addition_lock.json')==lock
 else:write(HERE/'addition_lock.json',lock)
 print('DROP_STAGE_QA_COMPLETE; ADDITION_LOCKED',len(missing),flush=True);return lock
def finish(lock):
 check();base=lock['baseline'];rows=evaluate(lock['candidates'])
 for r in rows:r.update(gain=r['pooled']['utility']-base['pooled']['utility'],outer_score_gains=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(r['folds'],base['folds'])])
 rows.sort(key=lambda r:(-r['pooled']['utility'],r['added']));write(HERE/'add_results.json',rows);best=rows[0] if rows and rows[0]['gain']>0 else base;write(HERE/'selected_model.json',dict(model=best,stage1_model=base,production_unchanged=True,no_new_public_score=True));old=read(HERE/'baseline40.json')
 lines=['# 原CatBoost40复访：全单删，再补XGBoost缺席输入','',f"固定d7/600/LR.05/L2=30。新40项前推基线{old['pooled']['utility']}，阶段1最佳{len(base['features'])}项{base['pooled']['utility']}；最终最高已测{len(best['features'])}项{best['pooled']['utility']}。原六块OOF483335仅来源，不同口径不可比绝对分数。"]
 for title,rr in [('第一阶段：相对新40基线独立删除',read(HERE/'drop_results.json')),('第二阶段：相对锁定精简候选独立单加',rows)]:
  lines += ['',f'## {title}','','|变化|score|增量|逐期增量|FP|FN|','|---|---:|---:|---|---:|---:|']
  for r in rr:lines.append(f"|{r['removed'] or r['added'] or '基线'}|{r['pooled']['utility']}|{r['gain']:+}|{r['outer_score_gains']}|{r['pooled']['FP']}|{r['pooled']['FN']}|")
 lines += ['','阶段1最多选择一个实际测试过的删除；阶段2以同一锁定候选独立添加，不累计、不机械合并。阈值只用此前prefix1..k-1概率，外层共同2024Q4/2025Q1/2025Q2，pooled官方score主。','', '已删除的14列仅本轮必需输入按原公式从训练CSV重建，原NPY哈希逐列一致；共享列直接引用，不恢复整批缓存。所有分数为反复筛选本地开发，非新盲测或网站保证；旧CB40public141160与当前XGB30public150945均用户报告。无官方test/预测/提交/查分/push/HPO/类别权重/原生封存。']
 (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');check();write(HERE/'qa/completion.json',dict(all_passed=True,new_fits=len(list((HERE/'runs').glob('*/result.json'))),drop_candidates=40,add_candidates=len(rows),prior_only=True,no_test=True));progress('complete; awaiting independent audit');print('CB40_REVISIT_TRAINING_COMPLETE',flush=True)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');a=parser.parse_args();prepare();initialize();check()
 if a.prepare_only:return
 fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  train(P['candidates'][0]['jobs'],'training CB40 baseline');train([j for c in P['candidates'][1:] for j in c['jobs']],'training40 independent drops');lock=lock_additions();train(lock['jobs'],'training missing-XGB independent adds');finish(lock)
 except Exception:write(HERE/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(HERE/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
