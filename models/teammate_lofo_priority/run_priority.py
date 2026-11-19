from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys,json,os,hashlib,time,traceback
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;ROOT=P.parents[1];OLD=ROOT/'models/teammate_exact_lofo';sys.path.insert(0,str(ROOT/'models/core_baseline/.deps'));from catboost import CatBoostClassifier,Pool
read=lambda x:json.loads(Path(x).read_text(encoding='utf-8'))
def write(p,x):
 tmp=Path(str(p)+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(tmp,p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for q in iter(lambda:f.read(1024*1024),b''):h.update(q)
 return h.hexdigest()
D=None
def initialize():
 global D
 plan=read(OLD/'plan.json');fm=read(OLD/'feature_manifest.json');screen=read(P/'screen.json');partial=read(OLD/'partial_ranking_user_pause.json');assert read(P/'thread_compatibility.json')['bitwise_equal'];D=dict(plan=plan,fm=fm,screen=screen,partial=partial,ids=np.load(ROOT/'models/block_feature_selection/columns/ID.npy'),y=np.load(ROOT/'models/block_feature_selection/columns/y.npy'),fold=np.load(ROOT/'models/block_feature_selection/columns/fold.npy'))
def folder_for(feature,k):
 i=D['plan']['features'].index(feature)+1;old=OLD/'runs'/f'candidate{i:02d}_fold{k}'
 return old if (old/'result.json').exists() else P/'runs'/f'candidate{i:02d}_fold{k}'
def validate(feature,k,folder):
 r=read(folder/'result.json');expected=[c for c in D['plan']['features'] if c!=feature];assert r['drop']==feature and r['fold']==k and r['features']==expected and r['fit_n']==int((D['fold']!=k).sum()) and r['score_n']==int((D['fold']==k).sum());assert r['score_sha256']==sha(folder/'scores.npz') and r['native_sha256']==sha(folder/'native_parameters.json');a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],D['ids'][D['fold']==k]);assert np.isfinite(a['score']).all() and ((a['score']>=0)&(a['score']<=1)).all();n=read(folder/'native_parameters.json');assert n['depth']==8 and n['iterations']==800 and n['random_seed']==42 and n['l2_leaf_reg']==3;return a['score']
def fit(task):
 feature,k=task;folder=folder_for(feature,k)
 if (folder/'result.json').exists():validate(feature,k,folder);return feature,k,'reused'
 features=[c for c in D['plan']['features'] if c!=feature];cats=[c for c in D['plan']['categorical'] if c in features];frame=pd.DataFrame({c:np.load(D['fm']['columns'][c]['path'],mmap_mode='r') for c in features},copy=False);fit=D['fold']!=k;valid=D['fold']==k;params={**D['plan']['model'],'thread_count':4};model=CatBoostClassifier(**params);t=time.perf_counter();model.fit(Pool(frame.loc[fit,features],D['y'][fit],cat_features=cats));seconds=time.perf_counter()-t;prob=model.predict_proba(Pool(frame.loc[valid,features],cat_features=cats))[:,1];folder.mkdir(exist_ok=True,parents=True);np.savez_compressed(folder/'scores.npz',ID=D['ids'][valid],score=prob);write(folder/'native_parameters.json',model.get_all_params());write(folder/'result.json',dict(drop=feature,fold=k,features=features,categorical=cats,fit_n=int(fit.sum()),score_n=int(valid.sum()),score_sha256=sha(folder/'scores.npz'),native_sha256=sha(folder/'native_parameters.json'),constructor=model.get_params(),explicit_thread_count=4,training_seconds=seconds));validate(feature,k,folder);return feature,k,'trained'
def main():
 initialize();selected=D['screen']['untested_priority'];assert not set(selected)&{r['drop'] for r in D['partial']['ranking']};(P/'runs').mkdir(exist_ok=True);tasks=[(c,k) for c in selected for k in range(6)];pending=[]
 for task in tasks:
  f=folder_for(*task)
  if (f/'result.json').exists():validate(*task,f)
  else:pending.append(task)
 for c,k in pending:
  i=D['plan']['features'].index(c)+1;(P/'runs'/f'candidate{i:02d}_fold{k}').mkdir(exist_ok=True)
 fd=os.open(P/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  write(P/'progress.json',dict(stage='priority single deletion',total_new_fits=len(pending),completed_new_fits=0,reused_folds=len(tasks)-len(pending),variables=len(selected),workers=3,threads_per_model=4))
  with ProcessPoolExecutor(max_workers=3,initializer=initialize) as pool:
   for future in as_completed([pool.submit(fit,x) for x in pending]):
    c,k,kind=future.result();print('FIT_COMPLETE',c,k,kind,flush=True);write(P/'progress.json',dict(stage='priority single deletion',total_new_fits=len(pending),completed_new_fits=len(list((P/'runs').glob('*/result.json'))),reused_folds=len(tasks)-len(pending),variables=len(selected),workers=3,threads_per_model=4))
  src=ROOT/D['plan']['source_notebook'];assert sha(src)==D['plan']['source_sha256'];nb=read(src);ns={'np':np};exec(''.join(nb['cells'][3]['source']),ns);rows=[]
  for c in selected:
   prob=np.empty(len(D['ids']))
   for k in range(6):prob[D['fold']==k]=validate(c,k,folder_for(c,k))
   threshold,scan=ns['best_threshold'](D['y'],prob);pred=(prob>=threshold).astype(int);score=ns['utility'](D['y'],pred);rows.append(dict(drop=c,score=score,gain=score-D['partial']['baseline'],threshold=threshold,scan_score=scan,scan_matches_actual=score==scan,period_scores=[ns['utility'](D['y'][D['fold']==k],pred[D['fold']==k]) for k in range(6)]))
  ranking=sorted(D['partial']['ranking']+rows,key=lambda r:(-r['score'],D['plan']['features'].index(r['drop'])));write(P/'results.json',dict(baseline=D['partial']['baseline'],new_priority=rows,combined_tested_ranking=ranking,remaining_untested=[c for c in D['plan']['features'] if c not in {r['drop'] for r in ranking}],no_automatic_deletion=True));write(P/'qa_completion.json',dict(all_passed=True,new_fits=len(pending),reused_folds=len(tasks)-len(pending),selected_variables=selected,thread_compatibility_bitwise=True,independent_audit_pending=True));write(P/'progress.json',dict(stage='complete awaiting independent audit',total_new_fits=len(pending),completed_new_fits=len(pending),variables=len(selected)));print('PRIORITY_TRAINING_COMPLETE',flush=True)
 except Exception:write(P/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(P/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
