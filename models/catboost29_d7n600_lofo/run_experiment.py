"""Fixed prior best CatBoost params on current30; independent single drops."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import importlib.util,json,os,time,traceback,gc,argparse,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('cb29_d7n600_forward_engine',ROOT/'models/xgb34_training_search/run_search.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
read=e.read;write=e.write_json;sha=e.sha256;P=None

def initialize():
 global P
 P=read(HERE/'protocol.json');e.initialize()

def check():
 for p,h in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/p)==h,p

def prepare():
 if (HERE/'manifest.json').exists():check();return
 for p in [HERE/'qa',HERE/'runs']:p.mkdir(exist_ok=True,parents=True)
 source=ROOT/'models/catboost30_full_lofo';orig=read(source/'protocol.json');canonical=read(ROOT/'configs/current30_inputs.json');reference=read(source/'selected_model.json')['model'];assert reference['removed']=='merchant' and reference['pooled']['utility']==258130
 config=dict(id='CB29_D7_N600',depth=7,iterations=600,l2_leaf_reg=30,learning_rate=.05)
 p={k:orig[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns']};assert p['catboost_fixed']['has_time'] and p['catboost_fixed']['thread_count']==4
 assert canonical['features']==orig['features'] and len(orig['features'])==30
 features=[c for c in canonical['features'] if c!='merchant'];assert len(features)==29
 for c in features:
  q=Path(canonical['columns'][c]['path']);assert q.is_file() and sha(q)==canonical['columns'][c]['sha256'];assert p['columns'][c]['path']==str(q)
 jobs=[];candidates=[];e.initialize()
 for i,col in enumerate([None]+features):
  cid='baseline' if col is None else f'drop{i-1:02d}';kept=[c for c in features if c!=col];cj=[];aliases={}
  for k in range(1,6):
   sp=dict(kind='prefix',k=k);fit,score=e.masks(sp);assert not (fit&score).any() and (e.META['fold'][fit]<k).all();job=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=col,features=kept,config=config,spec=sp,split_sha256=e.split_key(sp));folder=HERE/'runs'/job['run_id'];folder.mkdir(exist_ok=True);probe=folder/'.probe';probe.write_text('ok');probe.unlink();cj.append(job);aliases[json.dumps(sp,sort_keys=True)]=job['run_id']
  candidates.append(dict(id=cid,removed=col,features=kept,jobs=cj,aliases=aliases));jobs+=cj
 p.update(features=features,config=config,candidates=candidates,jobs=jobs,workers=6,threads=4,policy='forward_oof',outer_blocks=[3,4,5],parameter_source='User explicitly requests d7/600,delete merchant; remaining params from previous CatBoost settings',old_depth8_reference=reference,selection='rank all single deletions by baseline-minus-drop pooled score ascending; no automatic combined deletions or production switch',calibration='Each candidate pools earlier prefix blocks1..k-1 to pick tie-safe score threshold then scores outer k',limits='Viewed development windows; no untouched holdout claim, no officialtest/submission/new features/HPO/class weights/native weights')
 write(HERE/'protocol.json',p)
 paths=[Path(__file__),HERE/'protocol.json',source/'protocol.json',source/'selected_model.json',source/'qa/post_run_audit.json',ROOT/'configs/current30_inputs.json',ROOT/'models/capacity_comparison/model_io.py',ROOT/'models/core_baseline/run_core.py',e.HERE/'run_search.py',e.HERE/'month.npy']
 paths += [Path(p['columns'][c]['path']) for c in features]+[ROOT/'models/block_feature_selection/columns'/f'{c}.npy' for c in ['ID','y','fold']]
 # Post-cleanup canonical inputs,not historical full-cache manifests.
 write(HERE/'manifest.json',dict(hashes={x.relative_to(ROOT).as_posix():sha(x) for x in dict.fromkeys(paths)}));write(HERE/'qa/preflight.json',dict(all_passed=True,inputs=29,dropped_inputs=28,configurations=30,new_fits=150,prior_only_fit_and_calibration=True,explicit_user_depth7_trees600=True,merchant_removed_from_every_fit=True,canonical_postcleanup_hashes_verified=True,fit_only_vocab=True,no_official_test=True))

def validate(job):
 folder=HERE/'runs'/job['run_id'];r=read(folder/'result.json');assert r['job']==job;fit,score=e.masks(job['spec']);assert r['fit_n']==int(fit.sum()) and r['score_n']==int(score.sum());assert r['parameters']==e.parameters(P,'catboost',P['config'])
 for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json','native_sha256')]:assert sha(folder/name)==r[key]
 schema=read(folder/'schema.json');assert schema['features']==job['features'] and (job['removed'] is None or job['removed'] not in schema['features']);assert set(schema['categorical'])==set(job['features'])&set(P['categorical_features'])
 for c,levels in schema['categorical'].items():assert levels==sorted(pd.Series(np.load(P['columns'][c]['path'],mmap_mode='r')[fit]).astype(str).unique().tolist())
 a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],e.META['ID'][score]);assert np.isfinite(a['score']).all() and np.all((a['score']>=0)&(a['score']<=1));n=read(folder/'native_parameters.json')
 for key in ['depth','iterations','l2_leaf_reg','learning_rate']:assert np.isclose(n[key],P['config'][key],rtol=1e-6)
 assert n['random_seed']==7406 and n['has_time'] is True and n['boosting_type']=='Plain' and n['counter_calc_method']=='SkipTest';assert n.get('class_weights',[]) in [[],[1,1]] and n.get('auto_class_weights','None')=='None';assert r['actual_constructor']['thread_count']==4 and r['tree_count']==600
 return pd.Series(a['score'],index=np.flatnonzero(score)),r

def fit_job(job):
 folder=HERE/'runs'/job['run_id']
 if (folder/'result.json').exists():validate(job);return job['run_id'],'reused'
 tick=time.perf_counter();fit,score=e.masks(job['spec']);frame=pd.DataFrame({c:np.load(P['columns'][c]['path'],mmap_mode='r') for c in job['features']},copy=False);f=frame.loc[fit];d=frame.loc[score];schema=e.schema_for(f,job['features'],P['categorical_features']);x=e.transform(f,schema,'catboost');xd=e.transform(d,schema,'catboost');model=e.make_model(P,'catboost',P['config'],job['features']);model.set_params(verbose=False);actual=model.get_params();expected=e.parameters(P,'catboost',P['config']);assert all(actual[k]==v for k,v in expected.items());start=time.perf_counter();model.fit(x,e.META['y'][fit]);secs=time.perf_counter()-start;start=time.perf_counter();prob=model.predict_proba(xd)[:,1].astype('float64');infer=time.perf_counter()-start;assert list(model.feature_names_)==job['features'];np.savez_compressed(folder/'scores.npz',ID=e.META['ID'][score],score=prob);write(folder/'schema.json',schema);write(folder/'native_parameters.json',model.get_all_params());write(folder/'result.json',dict(job=job,parameters=expected,actual_constructor=actual,tree_count=model.tree_count_,fit_n=int(fit.sum()),score_n=int(score.sum()),score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native_parameters.json'),training_seconds=secs,inference_seconds=infer,wall_seconds=time.perf_counter()-tick));validate(job);gc.collect();return job['run_id'],'trained'

def progress(stage):write(HERE/'progress.json',dict(stage=stage,completed_fits=len(list((HERE/'runs').glob('*/result.json'))),total_fits=150,updated_utc=e.stamp()))
def train(jobs,stage):
 pending=[]
 for j in jobs:
  if (HERE/'runs'/j['run_id']/'result.json').exists():validate(j)
  else:pending.append(j)
 progress(stage)
 with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
  for f in as_completed([pool.submit(fit_job,j) for j in pending]):print('FIT_COMPLETE',*f.result(),flush=True);progress(stage)

def finish():
 check();old=e.validate;e.validate=validate;rows=[];times=[]
 try:
  for c in P['candidates']:
   r=e.policy_result(P['config'],'forward_oof',c['jobs'],c['aliases']);r.update(removed=c['removed'],features=c['features'],candidate_id=c['id'],jobs=c['jobs'],aliases=c['aliases']);rows.append(r)
   for j in c['jobs']:
    _,rec=validate(j);times.append(dict(run_id=j['run_id'],training_seconds=rec['training_seconds'],inference_seconds=rec['inference_seconds']))
 finally:e.validate=old
 baseline=rows[0];write(HERE/'baseline.json',baseline);rank=[]
 for r in rows[1:]:
  r.update(gain=r['pooled']['utility']-baseline['pooled']['utility'],score_loss=baseline['pooled']['utility']-r['pooled']['utility'],outer_score_gains=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(r['folds'],baseline['folds'])]);rank.append(r)
 rank.sort(key=lambda r:(r['score_loss'],r['removed']));write(HERE/'results.json',rank);best=rank[0] if rank[0]['gain']>0 else baseline;write(HERE/'selected_model.json',dict(model=best,production_unchanged=True,no_new_public_score=True));pd.DataFrame(times).to_csv(HERE/'timings.csv',index=False)
 tab=[dict(rank=i+1,removed=r['removed'],score=r['pooled']['utility'],score_loss=r['score_loss'],gain=r['gain'],FP=r['pooled']['FP'],FN=r['pooled']['FN']) for i,r in enumerate(rank)];pd.DataFrame(tab).to_csv(HERE/'ranking.csv',index=False)
 b=baseline['pooled'];old=P['old_depth8_reference']['pooled'];lines=['# CatBoost29：去merchant、d7/600，再全单删','',f"固定d7/600/LR.05/L2=30/has_time=True/seed7406/未加权。29项基线score{b['utility']}，FP{b['FP']}，FN{b['FN']}；同29项旧d8/800参考{old['utility']}（FP{old['FP']}/FN{old['FN']}）。各drop只再删1项成为28项，每组自己用更早prefix概率选阈值。",'', '|排名|再删除变量|score|损失（负数为提分）|三个时期增量|FP|FN|','|---:|---|---:|---:|---|---:|---:|']
 for i,r in enumerate(rank,1):lines.append(f"|{i}|{r['removed']}|{r['pooled']['utility']}|{r['score_loss']:+}|{r['outer_score_gains']}|{r['pooled']['FP']}|{r['pooled']['FN']}|")
 lines+=['','150新拟合含5基线+145单删，29个分支独立，不累计、不自动联合删除。所有阈值仅由更早prefix1..k−1选取，在共同2024Q4/2025Q1/2025Q2外层评估；pooled官方score主排序。记录AP/AUC/precision/recall/F1/FPR/logloss/Brier辅助指标。','', '变量由XGBoost多轮筛选而来，因此跨模型对比是固定输入诊断，不是各自最优管线的公平上限比较。已反复观察的开发数据不等于新盲测。本轮只测试指定CatBoost设置，原30 XGBoost生产/public150945保持；无官方test、预测、Kaggle、push、新HPO/权重/特征或封存。']
 (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');check();write(HERE/'qa/completion.json',dict(all_passed=True,new_fits=150,drop_candidates=29,source_hashes_fixed=True,parameters_native_prob_ID_schema_verified=True,prior_only_thresholds=True,no_official_test=True));progress('complete; final QA passed');ctx=read(HERE/'execution_context.json');ctx.update(status='complete; final QA passed',completed_utc=e.stamp());write(HERE/'execution_context.json',ctx);print('CATBOOST29_D7N600_LOFO_COMPLETE',flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');a=p.parse_args();prepare();initialize();check()
 if a.prepare_only:return
 fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  train(P['candidates'][0]['jobs'],'training new29 d7n600 CatBoost baseline; no score read');train([j for c in P['candidates'][1:] for j in c['jobs']],'training all29 independent single drops');finish()
 except Exception:write(HERE/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(HERE/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
