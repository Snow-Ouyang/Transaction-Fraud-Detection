from pathlib import Path
import json,os,time,hashlib,traceback
import numpy as np,pandas as pd
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core_baseline/.deps'))
from catboost import CatBoostClassifier,Pool
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):
 q=Path(str(p)+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(q,p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 plan=read(HERE/'plan.json');fm=read(HERE/'feature_manifest.json');assert read(HERE/'qa/features.json')['all_passed'] and len(plan['features'])==50;source=ROOT/plan['source_notebook'];assert sha(source)==plan['source_sha256'];notebook=read(source);ns={'np':np};exec(''.join(notebook['cells'][3]['source']),ns);best_threshold=ns['best_threshold'];utility=ns['utility']
 ids=np.load(ROOT/'models/block_feature_selection/columns/ID.npy');y=np.load(ROOT/'models/block_feature_selection/columns/y.npy');fold=np.load(ROOT/'models/block_feature_selection/columns/fold.npy');assert len(ids)==1402996 and set(fold)==set(range(6))
 paths={c:Path(fm['columns'][c]['path']) for c in plan['features']};hashes={c:sha(x) for c,x in paths.items()};assert all(hashes[r['feature']]==r['sha256'] for r in fm['records'])
 inputs=pd.DataFrame({c:np.load(paths[c],mmap_mode='r') for c in plan['features']},copy=False);candidates=[None]+plan['features'];(HERE/'runs').mkdir(exist_ok=True);fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  for i,drop in enumerate(candidates):
   features=[c for c in plan['features'] if c!=drop];cats=[c for c in plan['categorical'] if c in features];assert len(features)==50-(drop is not None)
   for k in range(6):
    folder=HERE/'runs'/f'candidate{i:02d}_fold{k}';folder.mkdir(exist_ok=True);fit=fold!=k;valid=fold==k
    if (folder/'result.json').exists():
     r=read(folder/'result.json');assert r['drop']==drop and r['fold']==k and r['features']==features and r['score_sha256']==sha(folder/'scores.npz');a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],ids[valid]);continue
    model=CatBoostClassifier(**plan['model']);assert plan['model']['thread_count']==-1 and all(model.get_params().get(c)==v for c,v in plan['model'].items() if c!='thread_count');t=time.perf_counter();model.fit(Pool(inputs.loc[fit,features],y[fit],cat_features=cats));training=time.perf_counter()-t;prob=model.predict_proba(Pool(inputs.loc[valid,features],cat_features=cats))[:,1];assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all() and model.tree_count_==800 and list(model.feature_names_)==features;np.savez_compressed(folder/'scores.npz',ID=ids[valid],score=prob);write(folder/'native_parameters.json',model.get_all_params());write(folder/'result.json',dict(drop=drop,fold=k,features=features,categorical=cats,fit_n=int(fit.sum()),score_n=int(valid.sum()),score_sha256=sha(folder/'scores.npz'),native_sha256=sha(folder/'native_parameters.json'),constructor=model.get_params(),training_seconds=training));write(HERE/'progress.json',dict(stage='original teammate sixfold independent single deletion',completed_fits=len(list((HERE/'runs').glob('*/result.json'))),total_fits=306,candidate_index=i,fold=k,updated_utc=pd.Timestamp.now(tz='UTC').isoformat()));print('FIT_COMPLETE',i,k,flush=True)
  rows=[]
  for i,drop in enumerate(candidates):
   prob=np.empty(len(ids));times=[]
   for k in range(6):
    folder=HERE/'runs'/f'candidate{i:02d}_fold{k}';r=read(folder/'result.json');a=np.load(folder/'scores.npz');assert sha(folder/'scores.npz')==r['score_sha256'] and sha(folder/'native_parameters.json')==r['native_sha256'];np.testing.assert_array_equal(a['ID'],ids[fold==k]);prob[fold==k]=a['score'];times.append(r['training_seconds'])
   threshold,scan=best_threshold(y,prob);decision=(prob>=threshold).astype(int);actual=utility(y,decision);period=[utility(y[fold==k],decision[fold==k]) for k in range(6)];tp=int(((y==1)&(decision==1)).sum());fp=int(((y==0)&(decision==1)).sum());fn=int(((y==1)&(decision==0)).sum());assert actual==50*tp-100*fn-5*fp and actual==sum(period);rows.append(dict(drop=drop,score=actual,original_scan_score=scan,threshold=threshold,scan_matches_actual=scan==actual,TP=tp,FP=fp,FN=fn,period_scores=period,fit_seconds=times))
  base=rows[0]
  for r in rows:r['gain_vs_baseline']=r['score']-base['score'];r['period_gains']=[x-z for x,z in zip(r['period_scores'],base['period_scores'])]
  ranking=sorted(rows[1:],key=lambda r:(-r['score'],plan['features'].index(r['drop'])));write(HERE/'results.json',dict(baseline=base,ranking=ranking));write(HERE/'selected_model.json',dict(baseline=base,best_tested=ranking[0],no_automatic_combination=True));write(HERE/'qa/completion.json',dict(all_passed=True,fits=306,candidates=51,source_notebook_hash=plan['source_sha256'],historical_50_column_hashes_verified=True,actual_utility_recomputed=True,original_scan_tie_discrepancies=[r['drop'] for r in rows if not r['scan_matches_actual']],no_test=True));write(HERE/'progress.json',dict(stage='complete, awaiting independent audit',completed_fits=306,total_fits=306));print('TEAMMATE_LOFO_TRAINING_COMPLETE',flush=True)
 except Exception:write(HERE/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(HERE/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
