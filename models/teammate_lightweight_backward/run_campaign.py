from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys,json,hashlib,os,time,traceback
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;ROOT=P.parents[1];OLD=ROOT/'models/teammate_exact_lofo';PRIOR=ROOT/'models/teammate_lofo_priority';sys.path.insert(0,str(ROOT/'models/core_baseline/.deps'));from catboost import CatBoostClassifier,Pool
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):
 q=Path(str(p)+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(q,p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
D=None
def init():
 global D
 plan=read(P/'plan.json');orig=read(OLD/'plan.json');fm=read(OLD/'feature_manifest.json');assert sha(OLD/'plan.json')==plan['source_plan_sha256'] and sha(OLD/'feature_manifest.json')==plan['source_feature_manifest_sha256'];assert sha(ROOT/orig['source_notebook'])==orig['source_sha256'];D=dict(plan=plan,orig=orig,fm=fm,ids=np.load(ROOT/'models/block_feature_selection/columns/ID.npy'),y=np.load(ROOT/'models/block_feature_selection/columns/y.npy'),fold=np.load(ROOT/'models/block_feature_selection/columns/fold.npy'))
def folder(job):return Path(job['external']) if job.get('external') else P/'runs'/job['id']
def validate(job):
 f=folder(job);r=read(f/'result.json');score=np.load(f/'scores.npz');valid=D['fold']==job['fold'];np.testing.assert_array_equal(score['ID'],D['ids'][valid]);assert r['score_sha256']==sha(f/'scores.npz') and r['native_sha256']==sha(f/'native_parameters.json') and r['fit_n']==int((~valid).sum()) and r['score_n']==int(valid.sum()) and r['features']==job['features'];assert np.isfinite(score['score']).all() and ((score['score']>=0)&(score['score']<=1)).all();native=read(f/'native_parameters.json');cfg=job['config'];assert native['depth']==cfg['depth'] and native['iterations']==cfg['iterations'] and native['random_seed']==42 and native['l2_leaf_reg']==3 and native.get('class_weights',[]) in [[],[1,1]];return score['score'],r
def fit(job):
 f=folder(job)
 if (f/'result.json').exists():validate(job);return job['id'],'reused'
 features=job['features'];cats=[x for x in D['orig']['categorical'] if x in features];frame=pd.DataFrame({c:np.load(D['fm']['columns'][c]['path'],mmap_mode='r') for c in features},copy=False);valid=D['fold']==job['fold'];params={**D['orig']['model'],'thread_count':4,'depth':job['config']['depth'],'iterations':job['config']['iterations']};model=CatBoostClassifier(**params);t=time.perf_counter();model.fit(Pool(frame.loc[~valid,features],D['y'][~valid],cat_features=cats));seconds=time.perf_counter()-t;prob=model.predict_proba(Pool(frame.loc[valid,features],cat_features=cats))[:,1];f.mkdir(parents=True,exist_ok=True);np.savez_compressed(f/'scores.npz',ID=D['ids'][valid],score=prob);write(f/'native_parameters.json',model.get_all_params());write(f/'result.json',dict(features=features,fold=job['fold'],fit_n=int((~valid).sum()),score_n=int(valid.sum()),score_sha256=sha(f/'scores.npz'),native_sha256=sha(f/'native_parameters.json'),explicit_params=params,constructor=model.get_params(),tree_count=model.tree_count_,training_seconds=seconds));validate(job);return job['id'],'trained'
def make_jobs(prefix,features,cfg):return [dict(id=f'{prefix}_fold{k}',features=features,config=cfg,fold=k) for k in range(6)]
def train(jobs,label):
 pending=[]
 for j in jobs:
  f=folder(j)
  if (f/'result.json').exists():validate(j)
  else:f.mkdir(parents=True,exist_ok=True);pending.append(j)
 write(P/'progress.json',dict(stage=label,total=len(jobs),pending=len(pending),completed=0,workers=3,threads=4))
 with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
  for future in as_completed([pool.submit(fit,j) for j in pending]):
   print('FIT_COMPLETE',*future.result(),flush=True);write(P/'progress.json',dict(stage=label,total=len(jobs),pending=len(pending),completed=len(pending)-sum(not (folder(j)/'result.json').exists() for j in pending),workers=3,threads=4))
def score(jobs):
 nb=read(ROOT/D['orig']['source_notebook']);ns={'np':np};exec(''.join(nb['cells'][3]['source']),ns);prob=np.empty(len(D['ids']));times=[]
 for j in jobs:
  a,r=validate(j);prob[D['fold']==j['fold']]=a;times.append(r['training_seconds'])
 threshold,scan=ns['best_threshold'](D['y'],prob);decision=prob>=threshold;actual=ns['utility'](D['y'],decision);tp=int(((D['y']==1)&decision).sum());fp=int(((D['y']==0)&decision).sum());fn=int(((D['y']==1)&(~decision)).sum());assert actual==50*tp-100*fn-5*fp
 return dict(score=actual,threshold=threshold,scan_score=scan,scan_matches_actual=scan==actual,TP=tp,FP=fp,FN=fn,period_scores=[ns['utility'](D['y'][D['fold']==k],decision[D['fold']==k]) for k in range(6)],fit_seconds=times,median_fit_seconds=float(np.median(times)),jobs=jobs,features=jobs[0]['features'],config=jobs[0]['config'])
def run():
 init();assert read(PRIOR/'qa/post_run_audit.json')['all_passed'];(P/'runs').mkdir(exist_ok=True);(P/'rounds').mkdir(exist_ok=True);(P/'qa').mkdir(exist_ok=True);fd=os.open(P/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  hpo=P/'hpo_results.json'
  if not hpo.exists():
   alljobs=[j for cfg in D['plan']['configs'] for j in make_jobs('hpo_'+cfg['id'],D['plan']['features'],cfg)];train(alljobs,'matched-load lightweight comparison');rows=[]
   for cfg in D['plan']['configs']:
    jobs=[j for j in alljobs if j['config']['id']==cfg['id']];r=score(jobs);r['id']=cfg['id'];rows.append(r)
   original=read(OLD/'partial_ranking_user_pause.json')['baseline'];baseline=rows[0];baseline_equal=[]
   for k,j in enumerate(baseline['jobs']):
    a,_=validate(j);b=np.load(OLD/'runs'/f'candidate00_fold{k}'/'scores.npz');baseline_equal.append(bool(np.array_equal(a,b['score'])))
   write(hpo,dict(rows=rows,baseline_historical_score=original,baseline_probability_exact_by_fold=baseline_equal,threshold_rule='original teammate pooled OOF',matched_concurrency=True))
  h=read(hpo);rows=h['rows'];base=rows[0];eligible=[r for r in rows[1:] if r['score']>=base['score']-D['plan']['score_tolerance'] and r['median_fit_seconds']<=base['median_fit_seconds']*(1-D['plan']['minimum_speedup_fraction'])];selected=min(eligible,key=lambda x:x['median_fit_seconds']) if eligible else base;lock=dict(selected=selected,selection_rule=D['plan']['selection'],eligible=[x['id'] for x in eligible],all_old_baseline_probabilities_exact=all(h['baseline_probability_exact_by_fold']))
  if (P/'model_lock.json').exists():assert read(P/'model_lock.json')==lock
  else:write(P/'model_lock.json',lock)
  statefile=P/'state.json'
  if statefile.exists():state=read(statefile)
  else:state=dict(status='running',round=0,current=selected,best_path=selected,accepted=[],completed_rounds=[]);write(statefile,state)
  while state['status']=='running':
   current=state['current'];features=current['features'];n=state['round']
   if len(features)<=1:state.update(status='complete',stop_reason='ONE_FEATURE_REMAINS');write(statefile,state);break
   path=P/'rounds'/f'round{n:03d}_plan.json'
   if path.exists():roundplan=read(path);assert roundplan['baseline']==current
   else:
    candidates=[]
    for i,c in enumerate(features):
     f=[x for x in features if x!=c];jobs=make_jobs(f'round{n:03d}_drop{i:02d}',f,current['config'])
     # First round at original model may reuse completed prior drops after all six baseline probabilities match.
     if n==0 and current['id']=='baseline_d8_n800' and all(h['baseline_probability_exact_by_fold']):
      oi=D['orig']['features'].index(c)+1
      for j in jobs:
       k=j['fold'];sources=[OLD/'runs'/f'candidate{oi:02d}_fold{k}',PRIOR/'runs'/f'candidate{oi:02d}_fold{k}'];source=next((x for x in sources if (x/'result.json').exists()),None)
       if source:j['external']=str(source)
     candidates.append(dict(drop=c,jobs=jobs))
    roundplan=dict(round=n,baseline=current,candidates=candidates);write(path,roundplan)
   jobs=[j for c in roundplan['candidates'] for j in c['jobs']];train(jobs,f'backward round{n}');rows=[]
   for c in roundplan['candidates']:
    r=score(c['jobs']);r.update(drop=c['drop'],gain=r['score']-current['score']);rows.append(r)
   order={f:i for i,f in enumerate(features)};rows.sort(key=lambda r:(-r['score'],order[r['drop']]));winner=rows[0];accept=winner['gain']>=-200;write(P/'rounds'/f'round{n:03d}_results.json',rows);state['completed_rounds'].append(dict(round=n,baseline=current['score'],best_drop=winner['drop'],gain=winner['gain'],candidate_score=winner['score'],accepted=accept))
   if accept:
    state['current']=winner;state['accepted'].append(dict(round=n,feature=winner['drop'],gain=winner['gain'],score=winner['score'],inputs=len(winner['features'])))
    if winner['score']>state['best_path']['score']:state['best_path']=winner
    state['round']+=1;write(statefile,state)
   else:state.update(status='complete',stop_reason='BEST_DROP_LOSS_EXCEEDS_200');write(statefile,state)
  write(P/'selected_model.json',dict(model=state['current'],best_score_model=state['best_path'],production_unchanged=True));write(P/'qa/completion.json',dict(all_passed=True,stopped_by_rule=True,rounds=len(state['completed_rounds']),accepted=len(state['accepted']),independent_audit_pending=True,no_test=True));write(P/'progress.json',dict(stage='complete; awaiting independent audit'));print('LIGHTWEIGHT_BACKWARD_COMPLETE',flush=True)
 except Exception:write(P/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(P/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':run()
