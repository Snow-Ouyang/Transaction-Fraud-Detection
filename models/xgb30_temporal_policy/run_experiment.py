from pathlib import Path
import importlib.util,json,os,time,traceback,hashlib,gc,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=ROOT/'models/xgb29_behavior_campaign'
spec=importlib.util.spec_from_file_location('temporal_policy_engine',ROOT/'models/xgb34_training_search/run_search.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
read=e.read;write=e.write_json;sha=e.sha256
P=None;T=None

def initialize():
 global P,T
 P=read(HERE/'protocol.json');e.initialize();T=np.load(HERE/'unix_time.npy',mmap_mode='r')

def split(policy,k):
 fit=e.META['fold']<k;score=e.META['fold']==k
 if policy in ['recent6','recent12']:fit=fit&(e.META['month']>=max(0,3*k-int(policy[6:])))
 return fit,score

def weights(k,fit):
 cutoff=pd.Timestamp('2024-01-01')+pd.DateOffset(months=3*k)
 age=(cutoff.timestamp()-T[fit])/86400.
 assert np.all(age>0)
 w=np.exp2(-age/182.625);return w/w.mean()

def check():
 for path,h in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==h,path

def prepare():
 if (HERE/'manifest.json').exists():check();return
 for p in [HERE/'qa',HERE/'runs',HERE/'curves']:p.mkdir(exist_ok=True,parents=True)
 s=read(SOURCE/'selected_model.json')['model'];original=read(SOURCE/'protocol.json');assert len(s['features'])==30 and s['pooled']['utility']==260755
 p={key:original[key] for key in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns']};p.update(features=s['features'],config=s['config'],baseline=s,source=str(SOURCE),policies=['all','recent6','recent12','decay6'],threshold_rules=['exact','plateau150'],workers=6,threads=4,plateau_tolerance=150,half_life_days=182.625,weight_normalization='mean1 on fit rows',training_window='calendar months before target block start; feature histories remain full strict past',calibration='Each policy uses its own prefix1..k-1 probabilities; threshold labels precede outer k',selection='pooled official score; auxiliary metrics do not veto; no production adoption or test')
 write(HERE/'protocol.json',p);e.initialize()
 raw=pd.read_pickle(ROOT/'models/selected_feature_engineering/feature_cache.pkl');np.testing.assert_array_equal(raw.ID,e.META['ID']);np.testing.assert_array_equal(raw.is_fraud,e.META['y']);np.save(HERE/'unix_time.npy',raw.unix_time.to_numpy(dtype='int64'));initialize()
 jobs=[];aliases={};source_jobs={j['spec']['k']:j for j in s['jobs']};paths=[Path(__file__),HERE/'protocol.json',HERE/'unix_time.npy',SOURCE/'selected_model.json',SOURCE/'protocol.json',ROOT/'models/xgb34_training_search/run_search.py',ROOT/'models/core_baseline/run_core.py',ROOT/'models/capacity_comparison/model_io.py']
 for c in s['features']:paths.append(Path(p['columns'][c]['path']))
 paths += [ROOT/'models/block_feature_selection/columns'/f'{c}.npy' for c in ['ID','y','fold']]+[e.HERE/'month.npy']
 for k,j in source_jobs.items():
  folder=SOURCE/'runs'/j['run_id'];r=read(folder/'result.json');a=np.load(folder/'scores.npz');assert sha(folder/'scores.npz')==r['score_sha256'];np.testing.assert_array_equal(a['ID'],e.META['ID'][e.META['fold']==k]);assert read(folder/'schema.json')['features']==s['features'];paths += [folder/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
  aliases[f'all_{k}']=str(folder)
 for policy in ['recent6','recent12','decay6']:
  for k in range(1,6):
   fit,score=split(policy,k);assert fit.any() and not (fit&score).any();assert np.all(T[fit]<T[score].min())
   if policy!='decay6' and np.array_equal(fit,e.META['fold']<k):aliases[f'{policy}_{k}']=aliases[f'all_{k}'];continue
   rid=f'{policy}_{k}';folder=HERE/'runs'/rid;folder.mkdir(exist_ok=True);probe=folder/'.probe';probe.write_text('ok');probe.unlink();job=dict(run_id=rid,policy=policy,k=k,features=p['features'],config=p['config'],fit_ID_sha256=hashlib.sha256(e.META['ID'][fit].tobytes()).hexdigest(),score_ID_sha256=hashlib.sha256(e.META['ID'][score].tobytes()).hexdigest());jobs.append(job);aliases[rid]=str(folder)
   if policy=='decay6':
    w=weights(k,fit);assert np.isclose(w.mean(),1) and np.all(w>0);order=np.argsort(T[fit]);assert np.all(np.diff(w[order])>=0)
 p.update(jobs=jobs,aliases=aliases);write(HERE/'protocol.json',p)
 paths=list(dict.fromkeys(paths));write(HERE/'manifest.json',dict(hashes={x.relative_to(ROOT).as_posix():sha(x) for x in paths}));write(HERE/'qa/preflight.json',dict(all_passed=True,new_fits=len(jobs),reused_policy_prefixes=20-len(jobs),source_baseline_score=260755,inputs=30,prior_only=True,calendar_windows_verified=True,decay_weights_mean1=True,no_official_test=True));assert len(jobs)==9

def validate(job):
 folder=HERE/'runs'/job['run_id'];r=read(folder/'result.json');assert r['job']==job
 fit,score=split(job['policy'],job['k']);assert r['fit_n']==int(fit.sum()) and r['score_n']==int(score.sum())
 assert r['fit_ID_sha256']==hashlib.sha256(e.META['ID'][fit].tobytes()).hexdigest()==job['fit_ID_sha256']
 assert r['parameters']==e.parameters(P,'xgboost',job['config'])
 for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json','native_sha256')]:assert sha(folder/name)==r[key]
 schema=read(folder/'schema.json');assert schema['features']==P['features']
 fit_frame=pd.DataFrame({c:np.load(P['columns'][c]['path'],mmap_mode='r')[fit] for c in P['features']},copy=False);assert e.schema_for(fit_frame,P['features'],P['categorical_features'])==schema
 a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],e.META['ID'][score]);assert np.isfinite(a['score']).all() and np.all((a['score']>=0)&(a['score']<=1))
 native=read(folder/'native_parameters.json')['learner'];tree=native['gradient_booster']['tree_train_param'];expected=r['parameters']
 for key in ['max_depth','reg_lambda','min_child_weight','learning_rate','subsample','colsample_bytree','reg_alpha','gamma']:assert np.isclose(float(tree[key]),float(expected[key]),rtol=1e-6)
 assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800 and float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
 assert int(native['generic_param']['seed'])==7406 and int(native['generic_param']['nthread'])==4
 if job['policy']=='decay6':assert r['weight_sha256']==hashlib.sha256(weights(job['k'],fit).tobytes()).hexdigest()
 else:assert r['weight_sha256'] is None
 return a['score']

def fit_job(job):
 folder=HERE/'runs'/job['run_id']
 if (folder/'result.json').exists():validate(job);return job['run_id'],'reused'
 tick=time.perf_counter();fit,score=split(job['policy'],job['k']);frame=pd.DataFrame({c:np.load(P['columns'][c]['path'],mmap_mode='r') for c in P['features']},copy=False);f=frame.loc[fit];d=frame.loc[score];schema=e.schema_for(f,P['features'],P['categorical_features']);x=e.transform(f,schema,'xgboost');xd=e.transform(d,schema,'xgboost');model=e.make_model(P,'xgboost',P['config'],P['features']);w=weights(job['k'],fit) if job['policy']=='decay6' else None
 start=time.perf_counter();model.fit(x,e.META['y'][fit],sample_weight=w);secs=time.perf_counter()-start;prob=model.predict_proba(xd)[:,1].astype('float64');np.savez_compressed(folder/'scores.npz',ID=e.META['ID'][score],score=prob);write(folder/'schema.json',schema);write(folder/'native_parameters.json',json.loads(model.get_booster().save_config()));write(folder/'result.json',dict(job=job,fit_n=int(fit.sum()),score_n=int(score.sum()),fit_ID_sha256=job['fit_ID_sha256'],parameters=e.parameters(P,'xgboost',P['config']),score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native_parameters.json'),weight_sha256=hashlib.sha256(w.tobytes()).hexdigest() if w is not None else None,training_seconds=secs,wall_seconds=time.perf_counter()-tick));validate(job);gc.collect();return job['run_id'],'trained'

def curve_choice(y,prob):
 order=np.argsort(-prob,kind='stable');ps=prob[order];ys=y[order];ends=np.r_[np.flatnonzero(ps[:-1]!=ps[1:]),len(ps)-1];counts=np.r_[0,ends+1];gain=np.r_[0,np.cumsum(np.where(ys==1,150,-5),dtype='int64')[ends]];values=-100*int(y.sum())+gain
 thresholds=np.empty(len(counts));thresholds[0]=np.nextafter(1.,np.inf);thresholds[-1]=0
 if len(counts)>2:
  kk=counts[1:-1];thresholds[1:-1]=(ps[kk-1]+ps[kk])/2;thresholds[1:-1]=np.where(thresholds[1:-1]<=ps[kk],ps[kk-1],thresholds[1:-1])
 best=int(np.argmax(values));exact=e.select_threshold(y,prob);assert values[best]==exact['threshold_window_utility'] and thresholds[best]==exact['threshold']
 left=right=best
 while left>0 and values[left-1]>=values[best]-150:left-=1
 while right+1<len(values) and values[right+1]>=values[best]-150:right+=1
 logs=np.log(np.maximum(thresholds[left:right+1],1e-12));mid=(logs[0]+logs[-1])/2;chosen=left+int(np.argmin(np.abs(logs-mid)));t=float(thresholds[chosen]);assert e.evaluate(y,prob,t)['utility']==int(values[chosen]) and values[chosen]>=values[best]-150
 choice=dict(threshold=t,threshold_window_utility=int(values[chosen]),calibration_loss_vs_exact=int(values[best]-values[chosen]),connected_plateau_low=float(thresholds[right]),connected_plateau_high=float(thresholds[left]),connected_plateau_groups=int(right-left+1),fixed_tolerance=150)
 return exact,choice,dict(threshold=thresholds,utility=values,counts=counts)

def toy_qa():
 for y,prob in [(np.array([0,1,0,1]),np.array([.1,.1,.8,.9])),(np.zeros(3,dtype=int),np.array([0.,.5,1.])),(np.ones(3,dtype=int),np.array([0.,.5,1.]))]:
  ex,pl,c=curve_choice(y,prob)
  for t,u in zip(c['threshold'],c['utility']):assert e.evaluate(y,prob,float(t))['utility']==u
 write(HERE/'qa/threshold_toy.json',dict(all_passed=True,ties_extremes_and_all_curve_groups_verified=True))

def load(policy,k):
 folder=Path(P['aliases'][f'{policy}_{k}']);r=read(folder/'result.json');assert sha(folder/'scores.npz')==r['score_sha256'];a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],e.META['ID'][e.META['fold']==k]);return a['score']

def summarize():
 check();toy_qa()
 for j in P['jobs']:validate(j)
 rows=[]
 for policy in P['policies']:
  folds={rule:[] for rule in P['threshold_rules']};decisions={rule:[] for rule in P['threshold_rules']}
  for k in [3,4,5]:
   ci=np.flatnonzero((e.META['fold']>=1)&(e.META['fold']<k));di=np.flatnonzero(e.META['fold']==k);cal=np.concatenate([load(policy,j) for j in range(1,k)]);dev=load(policy,k);assert len(cal)==len(ci) and e.META['fold'][ci].max()<k
   exact,plateau,curve=curve_choice(e.META['y'][ci],cal);np.savez_compressed(HERE/'curves'/f'{policy}_outer{k}.npz',**curve)
   for rule,choice in [('exact',exact),('plateau150',plateau)]:
    m=e.evaluate(e.META['y'][di],dev,choice['threshold']);folds[rule].append(dict(outer_block=k,threshold_choice=choice,metrics=m,calibration_rows=len(ci),calibration_ID_sha256=hashlib.sha256(e.META['ID'][ci].tobytes()).hexdigest(),development_ID_sha256=hashlib.sha256(e.META['ID'][di].tobytes()).hexdigest()));decisions[rule].append(dev>=choice['threshold'])
  outer=e.META['fold']>=3;y=e.META['y'][outer];prob=np.concatenate([load(policy,k) for k in [3,4,5]])
  for rule in P['threshold_rules']:
   pooled=e.evaluate(y,prob,.5);conf=e.evaluate(y,np.concatenate(decisions[rule]).astype(float),.5)
   for key,value in conf.items():
    if key not in ['threshold','average_precision','roc_auc','logloss','brier_score']:pooled[key]=value
   pooled['threshold']=None;assert pooled['utility']==sum(f['metrics']['utility'] for f in folds[rule]);rows.append(dict(training=policy,threshold_rule=rule,folds=folds[rule],pooled=pooled,gain=pooled['utility']-260755,outer_gains=[f['metrics']['utility']-b['metrics']['utility'] for f,b in zip(folds[rule],P['baseline']['folds'])]))
 baseline=next(r for r in rows if r['training']=='all' and r['threshold_rule']=='exact');assert baseline['pooled']==P['baseline']['pooled']
 rows.sort(key=lambda r:(-r['pooled']['utility'],r['training']!='all',r['threshold_rule']!='exact'));write(HERE/'results.json',rows);write(HERE/'selected_model.json',dict(model=rows[0],production_model_unchanged=True,no_new_public_score=True))
 lines=['# 固定30项：训练时效性与阈值稳定性','','3个新训练设置、9次唯一新增拟合；11个流程/前缀组合复用原概率。4训练方式×2阈值规则共8组合。共同2024Q4/2025Q1/2025Q2；所有阈值只看更早prefix概率与标签。','', '|训练|阈值|score|增量|逐期增量|FP|FN|','|---|---|---:|---:|---|---:|---:|']
 for r in rows:lines.append(f"|{r['training']}|{r['threshold_rule']}|{r['pooled']['utility']}|{r['gain']:+}|{r['outer_gains']}|{r['pooled']['FP']}|{r['pooled']['FN']}|")
 lines+=['','plateau150：校准score在最高值−150以内、包含精确最优点的连续阈值区域，选几何中点最近的可实现阈值。不跨越分离高分区，不按外层分数调平台宽度。150为固定校准总分容忍值（等于一次FN→TP收益），不是开发期容忍值。保存全部校准曲线NPZ，不做图。','', 'recent6/recent12只限制fit标签时间，特征历史仍可用严格过去全部无标签交易；早期不足6/12个月则使用已有历史并精确复用。decay6使用182.625天半衰期，以目标块起点为年龄零点、fit权重均值归一至1；不按类别加权。阈值及最终score均未加权。','', '原30生产与public150945保持。这里是反复选择的本地开发结果，非新盲测或网站分数。未使用官方test、生成提交、调参、加特征或自动采用研究赢家。']
 (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');check();write(HERE/'qa/completion.json',dict(all_passed=True,new_fits=9,reused_policy_prefixes=11,comparisons=8,baseline_exactly_reproduced=True,probability_ID_native_schema_hashes_verified=True,fit_only_vocab_recomputed=True,prior_only_thresholds=True,curves_tie_groups_verified=True,no_official_test=True));progress('complete; all QA passed')
 ctx=read(HERE/'execution_context.json');ctx.update(status='complete; all QA passed',completed_utc=e.stamp());write(HERE/'execution_context.json',ctx);print('TEMPORAL_POLICY_COMPLETE',flush=True)

def progress(stage):write(HERE/'progress.json',dict(stage=stage,completed_fits=len(list((HERE/'runs').glob('*/result.json'))),total_new_fits=9,updated_utc=e.stamp()))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args();prepare();initialize();check()
 if args.prepare_only:toy_qa();return
 fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  pending=[j for j in P['jobs'] if not (HERE/'runs'/j['run_id']/'result.json').exists()];progress('training temporal policies')
  with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
   for f in as_completed([pool.submit(fit_job,j) for j in pending]):print('FIT_COMPLETE',*f.result(),flush=True);progress('training temporal policies')
  summarize()
 except Exception:write(HERE/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(HERE/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
