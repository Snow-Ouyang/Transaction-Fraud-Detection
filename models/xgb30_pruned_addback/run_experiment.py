"""Frozen XGB34 single removals, five expanding-prefix fits per candidate."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,gc,importlib.util,json,os,time,traceback
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('xgb30_pruned_addback_engine',ROOT/'models/xgb34_training_search/run_search.py')
engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
read=engine.read;write=engine.write_json;sha=engine.sha256
P=None

def initialize():
    global P
    P=read(HERE/'protocol.json');engine.initialize()

def check():
    for path,h in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==h,path

def prepare():
 if (HERE/'manifest.json').exists():check();return
 for path in [HERE/'qa',HERE/'runs']:path.mkdir(exist_ok=True,parents=True)
 assert read(HERE/'qa/feature_preflight.json')['all_passed'];source=ROOT/'models/xgb29_behavior_campaign';s=read(source/'selected_model.json')['model'];orig=read(source/'protocol.json');current=read(ROOT/'configs/current30_inputs.json');adds=read(HERE/'candidate_sources.json');assert s['features']==current['features'] and s['pooled']['utility']==260755
 p={k:orig[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility']};p.update(features=s['features'],config=s['config'],columns={c:current['columns'][c]['source'] for c in current['features']},baseline=s,workers=1,threads=4,selection='Rank seven independent add-backs on current public production XGB30,pooled official score;no cumulative union/automatic adoption',reused={j['run_id']:str(source/'runs'/j['run_id']) for j in s['jobs']});p['columns'].update(adds['columns']);e=engine;e.initialize();cs=[];jobs=[]
 for i,c in enumerate(adds['candidates']):
  features=p['features']+[c];cid=f'add{i:02d}';cj=[];aliases={}
  for k in range(1,6):
   sp=dict(kind='prefix',k=k);j=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=None,added=c,features=features,config=p['config'],spec=sp,split_sha256=e.split_key(sp));folder=HERE/'runs'/j['run_id'];folder.mkdir(exist_ok=True);probe=folder/'.probe';probe.write_text('ok');probe.unlink();cj.append(j);aliases[json.dumps(sp,sort_keys=True)]=j['run_id']
  cs.append(dict(id=cid,added=c,features=features,jobs=cj,aliases=aliases));jobs+=cj
 p.update(candidates=cs,jobs=jobs);write(HERE/'protocol.json',p);initialize();old=e.validate;e.validate=validate
 try:baseline=e.policy_result(p['config'],'forward_oof',s['jobs'],s['aliases']);assert baseline['pooled']==s['pooled'] and baseline['folds']==s['folds']
 finally:e.validate=old
 paths=[Path(__file__),HERE/'protocol.json',HERE/'prepare_columns.py',HERE/'candidate_sources.json',HERE/'qa/feature_preflight.json',source/'selected_model.json',source/'protocol.json',ROOT/'configs/current30_inputs.json',ROOT/'models/correlation_joint_prune/protocol.json',ROOT/'models/block_feature_selection/manifest.json',ROOT/'models/capacity_comparison/model_io.py',ROOT/'models/core_baseline/run_core.py',engine.HERE/'run_search.py',engine.HERE/'month.npy',ROOT/'fraudTrain.csv']+[Path(v['path']) for v in p['columns'].values()]+[ROOT/'models/block_feature_selection/columns'/f'{c}.npy' for c in ['ID','y','fold']]
 for j in s['jobs']:paths += [Path(p['reused'][j['run_id']])/name for name in ['result.json','schema.json','native_parameters.json','scores.npz']]
 write(HERE/'manifest.json',dict(hashes={q.relative_to(ROOT).as_posix():sha(q) for q in dict.fromkeys(paths)}));write(HERE/'qa/preflight.json',dict(all_passed=True,baseline_exact=260755,inputs=30,add_inputs=31,new_fits=35,reused_baseline=5,workers=1,threads=4,former_joint_prune_candidates=7,prior_only=True,no_test=True))

def validate(job):
    folder=Path(P['reused'][job['run_id']]) if job['run_id'] in P['reused'] else HERE/'runs'/job['run_id'];record=read(folder/'result.json');assert record['job']==job
    fit,score=engine.masks(job['spec']);assert record['fit_n']==int(fit.sum()) and record['score_n']==int(score.sum())
    assert record['parameters']==engine.parameters(P,'xgboost',job['config'])
    for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json','native_sha256')]:assert sha(folder/name)==record[key]
    schema=read(folder/'schema.json');assert schema['features']==job['features'] and job['removed'] not in schema['features']
    a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],engine.META['ID'][score]);assert np.isfinite(a['score']).all() and ((a['score']>=0)&(a['score']<=1)).all()
    native=read(folder/'native_parameters.json')['learner'];tree=native['gradient_booster']['tree_train_param'];expected=record['parameters']
    for key in ['max_depth','reg_lambda','min_child_weight','learning_rate','subsample','colsample_bytree','reg_alpha','gamma']:assert np.isclose(float(tree[key]),float(expected[key]),rtol=1e-6),key
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800
    assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    assert int(native['generic_param']['seed'])==P['seed'] and int(native['generic_param']['nthread'])==4
    return pd.Series(a['score'],index=np.flatnonzero(score)),record

def fit_job(job):
    folder=HERE/'runs'/job['run_id']
    if (folder/'result.json').exists():validate(job);return job['run_id'],'reused'
    started=engine.stamp();tick=time.perf_counter();fit,score=engine.masks(job['spec'])
    frame=pd.DataFrame({c:np.load(P['columns'][c]['path'],mmap_mode='r') for c in job['features']},copy=False)
    f=frame.loc[fit];d=frame.loc[score];schema=engine.schema_for(f,job['features'],P['categorical_features'])
    x=engine.transform(f,schema,'xgboost');xd=engine.transform(d,schema,'xgboost');model=engine.make_model(P,'xgboost',job['config'],job['features'])
    start=time.perf_counter();model.fit(x,engine.META['y'][fit]);training=time.perf_counter()-start
    start=time.perf_counter();prob=model.predict_proba(xd)[:,1].astype('float64');inference=time.perf_counter()-start
    assert model.get_booster().num_boosted_rounds()==800 and model.get_booster().feature_names==job['features']
    np.savez_compressed(folder/'scores.npz',ID=engine.META['ID'][score],score=prob)
    write(folder/'schema.json',schema);write(folder/'native_parameters.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(job=job,parameters=engine.parameters(P,'xgboost',job['config']),fit_n=int(fit.sum()),score_n=int(score.sum()),
        score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native_parameters.json'),
        training_seconds=training,inference_seconds=inference,fold_wall_seconds=time.perf_counter()-tick,started_utc=started,ended_utc=engine.stamp()))
    validate(job);del model,frame,f,d,x,xd;gc.collect();return job['run_id'],'trained'

def progress(stage):write(HERE/'progress.json',dict(stage=stage,completed_fits=len(list((HERE/'runs').glob('*/result.json'))),total_new_fits=35,workers=1,threads=4,updated_utc=engine.stamp()))
def finish():
 check();old=engine.validate;engine.validate=validate;rows=[];times=[]
 try:
  for c in P['candidates']:
   r=engine.policy_result(P['config'],'forward_oof',c['jobs'],c['aliases']);r.update(added=c['added'],features=c['features'],candidate_id=c['id'],jobs=c['jobs'],aliases=c['aliases'],gain=r['pooled']['utility']-P['baseline']['pooled']['utility'],outer_score_gains=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(r['folds'],P['baseline']['folds'])]);rows.append(r)
   for j in c['jobs']:
    _,rec=validate(j);times.append(dict(run_id=j['run_id'],training_seconds=rec['training_seconds'],inference_seconds=rec['inference_seconds']))
 finally:engine.validate=old
 rows.sort(key=lambda r:(-r['pooled']['utility'],r['added']));write(HERE/'results.json',rows);chosen=rows[0] if rows[0]['gain']>0 else P['baseline'];write(HERE/'selected_model.json',dict(model=chosen,production_unchanged=True,no_new_public_score=True));pd.DataFrame(times).to_csv(HERE/'timings.csv',index=False);pd.DataFrame([dict(rank=i+1,added=r['added'],score=r['pooled']['utility'],gain=r['gain'],FP=r['pooled']['FP'],FN=r['pooled']['FN']) for i,r in enumerate(rows)]).to_csv(HERE/'ranking.csv',index=False)
 lines=['# XGBoost30：历史高相关/近常数删除项独立加回','','来源原41→34联合精简删除7项，不是40→36。固定当前公开生产30/fullhistory/d5/800/LR.05/lambda10/child1/seed7406/classweight1，基线260755。没有采用recent12数值+5对照。每项独立加入同一个30基线，成为31项，35新fits+5基线复用。','', '|加回变量|score|增量|逐期增量|FP|FN|','|---|---:|---:|---|---:|---:|']
 for r in rows:lines.append(f"|{r['added']}|{r['pooled']['utility']}|{r['gain']:+}|{r['outer_score_gains']}|{r['pooled']['FP']}|{r['pooled']['FN']}|")
 lines+=['','每候选独立用此前prefix1..k-1概率选阈值，评估共同2024Q4/2025Q1/2025Q2；pooled官方score主排序，记录AP/AUC/precision/recall/F1/FPR/logloss/Brier辅助。单项结果不能机械联合，也不把相关性或近常数当作无信息的证明。','', '只重建2列，5列共享CatBoost40复访原哈希一致重建缓存；新增2列原NPY哈希也完全一致。peer州频率保留原历史行顺序同秒语义，自有历史整秒排除不改。1worker×4线程减少对正在运行CB循环影响，不改变模型超参数。无CatBoost中断、原生权重封存、新特征、HPO、权重、officialtest、预测、Kaggle、push；score仍反复选择本地开发非网站。']
 (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');check();write(HERE/'qa/completion.json',dict(all_passed=True,new_fits=35,candidates=7,baseline_exact=True,all_probability_ID_schema_native_source_hashes=True,prior_only_thresholds=True,no_test=True));progress('complete; awaiting independent audit');print('XGB30_ADD_BACK_COMPLETE',flush=True)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');a=parser.parse_args();prepare();initialize();check()
 if a.prepare_only:return
 fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  pending=[]
  for j in P['jobs']:
   if (HERE/'runs'/j['run_id']/'result.json').exists():validate(j)
   else:pending.append(j)
  progress('training seven independent add-backs')
  with ProcessPoolExecutor(max_workers=1,initializer=initialize) as pool:
   for f in as_completed([pool.submit(fit_job,j) for j in pending]):print('FIT_COMPLETE',*f.result(),flush=True);progress('training seven independent add-backs')
  finish()
 except Exception:write(HERE/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(HERE/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
