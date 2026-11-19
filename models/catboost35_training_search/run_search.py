from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import importlib.util,json,os,time,hashlib,traceback
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];spec=importlib.util.spec_from_file_location('cb35_engine',ROOT/'models/xgb34_training_search/run_search.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
read=e.read;write=e.write_json;sha=e.sha256;P=None;T=None
def init():
 global P,T
 P=read(HERE/'protocol.json');e.initialize();T=np.load(HERE/'unix_time.npy',mmap_mode='r')
def split(policy,k):
 fit=e.META['fold']<k;score=e.META['fold']==k
 if policy in ['recent6','recent12']:fit=fit&(e.META['month']>=max(0,3*k-int(policy[6:])))
 return fit,score
def weights(k,fit):
 cutoff=pd.Timestamp('2024-01-01')+pd.DateOffset(months=3*k);age=(cutoff.timestamp()-T[fit])/86400.;assert np.all(age>0);w=np.exp2(-age/182.625);return w/w.mean()
def check():
 for p,h in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/p)==h,p
def prepare():
 if (HERE/'manifest.json').exists():init();check();return
 for p in [HERE/'qa',HERE/'runs']:p.mkdir(exist_ok=True,parents=True)
 base=read(HERE/'baseline.json');source=ROOT/'models/catboost_peer_expanded';op=read(source/'protocol.json');assert len(base['features'])==35 and base['pooled']['utility']==259850
 p={k:op[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns']};p.update(features=base['features'],baseline=base,workers=6,threads=4,configs=[],jobs=[],aliases={})
 b=base['config'];changes=[('depth8_800',dict(depth=8,iterations=800)),('depth7_800',dict(depth=7,iterations=800)),('depth8_600',dict(depth=8,iterations=600)),('depth6_600',dict(depth=6,iterations=600)),('l2_10',dict(l2_leaf_reg=10)),('l2_60',dict(l2_leaf_reg=60))]
 p['configs']=[dict(name='baseline',config=b,policy='all')]+[dict(name=name,config={**b,**patch,'id':name},policy='all') for name,patch in changes]+[dict(name=x,config=b,policy=x) for x in ['recent6','recent12','decay6']]
 e.initialize();raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','unix_time','is_fraud']).set_index('ID').loc[e.META['ID']];np.testing.assert_array_equal(raw.is_fraud,e.META['y']);np.save(HERE/'unix_time.npy',raw.unix_time.to_numpy(dtype='int64'))
 np.save(HERE/'dummy.npy',np.array([0]));write(HERE/'protocol.json',p);init()
 for j in base['jobs']:
  k=j['spec']['k'];folder=ROOT/'models/catboost_postprune_additions/runs'/j['run_id'];r=read(folder/'result.json');assert r['job']==j and sha(folder/'scores.npz')==r['score_sha256'];p['aliases'][f'baseline_{k}']=str(folder)
 for c in p['configs'][1:]:
  for k in range(1,6):
   fit,score=split(c['policy'],k);assert fit.any() and not (fit&score).any() and T[fit].max()<T[score].min();key=f"{c['name']}_{k}"
   if c['policy'] in ['recent6','recent12'] and np.array_equal(fit,e.META['fold']<k):p['aliases'][key]=p['aliases'][f'baseline_{k}'];continue
   folder=HERE/'runs'/key;folder.mkdir(exist_ok=True);job=dict(run_id=key,k=k,policy=c['policy'],config=c['config'],fit_ID_sha256=hashlib.sha256(e.META['ID'][fit].tobytes()).hexdigest());p['jobs'].append(job);p['aliases'][key]=str(folder)
 write(HERE/'protocol.json',p);init();paths=[Path(__file__),HERE/'protocol.json',HERE/'baseline.json',HERE/'unix_time.npy',ROOT/'models/xgb34_training_search/run_search.py',ROOT/'models/capacity_comparison/model_io.py']+[Path(p['columns'][c]['path']) for c in p['features']]
 for j in base['jobs']:
  folder=ROOT/'models/catboost_postprune_additions/runs'/j['run_id'];paths += [folder/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
 write(HERE/'manifest.json',dict(hashes={x.relative_to(ROOT).as_posix():sha(x) for x in dict.fromkeys(paths)}));write(HERE/'qa/preflight.json',dict(all_passed=True,inputs=35,baseline_score=259850,new_fits=len(p['jobs']),fit_only_vocab=True,prior_only=True,no_test=True));print('PREPARED',len(p['jobs']),flush=True)
def validate(job):
 f=HERE/'runs'/job['run_id'];r=read(f/'result.json');fit,score=split(job['policy'],job['k']);assert r['job']==job and r['fit_n']==int(fit.sum()) and r['score_n']==int(score.sum()) and r['fit_ID_sha256']==hashlib.sha256(e.META['ID'][fit].tobytes()).hexdigest();assert r['parameters']==e.parameters(P,'catboost',job['config'])
 for n,k in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json','native_sha256')]:assert sha(f/n)==r[k]
 schema=read(f/'schema.json');assert schema['features']==P['features'];a=np.load(f/'scores.npz');np.testing.assert_array_equal(a['ID'],e.META['ID'][score]);assert np.isfinite(a['score']).all() and np.all((a['score']>=0)&(a['score']<=1));n=read(f/'native_parameters.json');cfg=job['config']
 for key in ['depth','iterations','l2_leaf_reg','learning_rate']:assert np.isclose(n[key],cfg[key],rtol=1e-6)
 assert n['random_seed']==7406 and n['boosting_type']=='Plain' and r['tree_count']==cfg['iterations'];assert r['actual_constructor']['thread_count']==4 and r['actual_constructor']['has_time'] is True and r['actual_constructor']['counter_calc_method']=='SkipTest';assert r['weight_sha256']==(hashlib.sha256(weights(job['k'],fit).tobytes()).hexdigest() if job['policy']=='decay6' else None)
 for c,levels in schema['categorical'].items():assert levels==sorted(pd.Series(np.load(P['columns'][c]['path'],mmap_mode='r')[fit]).astype(str).unique().tolist())
 return pd.Series(a['score'],index=np.flatnonzero(score))
def fit_job(job):
 f=HERE/'runs'/job['run_id']
 if (f/'result.json').exists():validate(job);return job['run_id'],'reused'
 fit,score=split(job['policy'],job['k']);frame=pd.DataFrame({c:np.load(P['columns'][c]['path'],mmap_mode='r') for c in P['features']},copy=False);x=frame.loc[fit];d=frame.loc[score];schema=e.schema_for(x,P['features'],P['categorical_features']);x=e.transform(x,schema,'catboost');d=e.transform(d,schema,'catboost');model=e.make_model(P,'catboost',job['config'],P['features']);model.set_params(verbose=False);actual=model.get_params();w=weights(job['k'],fit) if job['policy']=='decay6' else None;t=time.perf_counter();model.fit(x,e.META['y'][fit],sample_weight=w);secs=time.perf_counter()-t;prob=model.predict_proba(d)[:,1].astype('float64');np.savez_compressed(f/'scores.npz',ID=e.META['ID'][score],score=prob);write(f/'schema.json',schema);write(f/'native_parameters.json',model.get_all_params());write(f/'result.json',dict(job=job,fit_n=int(fit.sum()),score_n=int(score.sum()),fit_ID_sha256=job['fit_ID_sha256'],parameters=e.parameters(P,'catboost',job['config']),actual_constructor=actual,tree_count=model.tree_count_,weight_sha256=hashlib.sha256(w.tobytes()).hexdigest() if w is not None else None,score_sha256=sha(f/'scores.npz'),schema_sha256=sha(f/'schema.json'),native_sha256=sha(f/'native_parameters.json'),training_seconds=secs));validate(job);return job['run_id']
def results():
 rows=[];jobs={j['run_id']:j for j in P['jobs']};base=P['baseline']
 for c in P['configs']:
  probs={}
  for k in range(1,6):
   folder=Path(P['aliases'][f"{c['name']}_{k}"]);key=folder.name
   if key in jobs:probs[k]=validate(jobs[key])
   else:
    r=read(folder/'result.json');assert sha(folder/'scores.npz')==r['score_sha256'];a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],e.META['ID'][e.META['fold']==k]);probs[k]=pd.Series(a['score'],index=np.flatnonzero(e.META['fold']==k))
  predictions=[];folds=[]
  for k in [3,4,5]:
   cal=pd.concat([probs[i] for i in range(1,k)]).sort_index();thr=e.select_threshold(e.META['y'][cal.index],cal.to_numpy());v=probs[k];metrics=e.evaluate(e.META['y'][v.index],v.to_numpy(),thr['threshold']);folds.append(dict(k=k,threshold_choice=thr,metrics=metrics));predictions.append((v,thr['threshold']))
  indices=np.concatenate([v.index.to_numpy() for v,t in predictions]);scores=np.concatenate([v.to_numpy() for v,t in predictions]);labels=np.concatenate([(v.to_numpy()>=t).astype(int) for v,t in predictions]);tp=int(((labels==1)&(e.META['y'][indices]==1)).sum());fp=int(((labels==1)&(e.META['y'][indices]==0)).sum());fn=int(((labels==0)&(e.META['y'][indices]==1)).sum());utility=50*tp-100*fn-5*fp;assert utility==sum(f['metrics']['utility'] for f in folds)
  rows.append(dict(name=c['name'],config=c['config'],policy=c['policy'],score=utility,gain=utility-base['pooled']['utility'],TP=tp,FP=fp,FN=fn,folds=folds,period_gains=[x['metrics']['utility']-y['metrics']['utility'] for x,y in zip(folds,base['folds'])]))
 assert rows[0]['score']==base['pooled']['utility'];rows.sort(key=lambda x:-x['score']);return rows
def main():
 prepare();init();check();fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  with ProcessPoolExecutor(max_workers=6,initializer=init) as pool:
   for f in as_completed([pool.submit(fit_job,j) for j in P['jobs']]):
    print('FIT_COMPLETE',f.result(),flush=True);write(HERE/'progress.json',dict(stage='training',completed_fits=len(list((HERE/'runs').glob('*/result.json'))),total_fits=len(P['jobs']),updated_utc=e.stamp()))
  check();rows=results();write(HERE/'results.json',rows);write(HERE/'selected_model.json',dict(model=rows[0],production_unchanged=True));write(HERE/'qa/completion.json',dict(all_passed=True,successful_fits=len(P['jobs']),baseline_exact=True));(HERE/'FINDINGS.md').write_text('# CatBoost35 controlled search\n\n'+json.dumps(rows,ensure_ascii=False,indent=2)+'\nLocal repeated-selection development score, not a website result.\n',encoding='utf-8');write(HERE/'progress.json',dict(stage='complete; awaiting independent audit',completed_fits=len(P['jobs']),total_fits=len(P['jobs']),updated_utc=e.stamp()))
 except Exception:write(HERE/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(HERE/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
