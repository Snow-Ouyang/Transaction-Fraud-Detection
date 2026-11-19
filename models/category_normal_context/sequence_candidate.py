"""One predeclared conditional sequence candidate, five prefixes."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import time, json
import numpy as np
import pandas as pd
import run_experiment as e

def prepare():
    folder=e.HERE/'sequence'
    folder.mkdir(exist_ok=True)
    if (folder/'protocol.json').exists():
        return
    meta=e.metadata();p=e.read(e.HERE/'protocol.json')
    probabilities=np.full(len(meta['ID']),np.nan)
    thresholds=np.full(len(meta['ID']),np.nan)
    for job in p['baseline']['jobs']:
        k=job['spec']['k']
        probabilities[meta['fold']==k]=np.load(e.ROOT/'models/xgb29_behavior_campaign/runs'/job['run_id']/'scores.npz')['score']
    for k in range(2,6):
        mask=(meta['fold']>=1)&(meta['fold']<k)
        thresholds[meta['fold']==k]=e.select_threshold(meta['y'][mask],probabilities[mask])['threshold']
    raw=pd.read_csv(e.ROOT/'fraudTrain.csv',usecols=['ID','unix_time','cc_num'],dtype={'cc_num':'string'})
    raw=raw.set_index('ID').loc[meta['ID']].reset_index()
    times=raw.unix_time.to_numpy();flags=(probabilities>=thresholds).astype('int8')
    known=np.isfinite(probabilities)&np.isfinite(thresholds)
    values=np.full(len(raw),np.nan,dtype='float32')
    # Search left boundaries exclude every event in the current second.
    for indices in raw.groupby('cc_num',sort=False).indices.values():
        order=np.asarray(indices)[np.argsort(times[indices],kind='stable')]
        ts=times[order]
        end=np.searchsorted(ts,ts,side='left')
        start=np.maximum(np.searchsorted(ts,ts-86400,side='left'),end-10)
        counts=np.r_[0,np.cumsum(flags[order])]
        observed=np.r_[0,np.cumsum(known[order])]
        available=observed[end]-observed[start]
        values[order]=np.where(available>0,counts[end]-counts[start],np.nan)
    np.save(folder/'feature.npy',values)
    for k in range(1,6):(folder/f'prefix{k}').mkdir(exist_ok=True)
    e.write(folder/'protocol.json',dict(candidate='Count flags among last10 strictly earlier transactions within24h; missing if no past transaction has an available historical forward decision',feature_sha256=e.sha(folder/'feature.npy'),source_diagnostic_sha256=e.sha(e.HERE/'sequence_diagnostic.json'),source_sha256=e.sha(__file__),prefixes=5,new_fits=5,parameters='unchanged XGB30',thresholds='each branch prior-only pool',conditional_basis='8/10 FN have preceding forward flags vs0/50 matched controls',limitations='posthoc-generated hypothesis on repeatedly inspected local development'))

def fit(k):
    p=e.read(e.HERE/'protocol.json');meta=e.metadata();folder=e.HERE/'sequence'/f'prefix{k}'
    if (folder/'result.json').exists():
        result=e.read(folder/'result.json');assert e.sha(folder/'scores.npz')==result['score_sha256'];return k
    frame=pd.DataFrame({name:np.load(p['columns'][name]['path'],mmap_mode='r') for name in p['features']},copy=False)
    frame['prior_forward_flags10_24h']=np.load(e.HERE/'sequence/feature.npy')
    features=[*p['features'],'prior_forward_flags10_24h'];mask=meta['fold']<k;target=meta['fold']==k
    schema=e.schema_for(frame.loc[mask],features,p['categorical_features'])
    model=e.make_model(p,'xgboost',p['config'],features);start=time.perf_counter()
    model.fit(e.transform(frame.loc[mask],schema,'xgboost'),meta['y'][mask])
    seconds=time.perf_counter()-start
    score=model.predict_proba(e.transform(frame.loc[target],schema,'xgboost'))[:,1].astype('float64')
    np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target],score=score)
    e.write(folder/'schema.json',schema);e.write(folder/'native.json',json.loads(model.get_booster().save_config()))
    e.write(folder/'result.json',dict(k=k,fit_n=int(mask.sum()),parameters=e.parameters(p,'xgboost',p['config']),fit_seconds=seconds,score_sha256=e.sha(folder/'scores.npz'),schema_sha256=e.sha(folder/'schema.json'),native_sha256=e.sha(folder/'native.json')))
    return k

def summarize():
    meta=e.metadata();probabilities={}
    protocol=e.read(e.HERE/'sequence/protocol.json')
    assert e.sha(e.HERE/'sequence/feature.npy')==protocol['feature_sha256']
    for k in range(1,6):
        folder=e.HERE/'sequence'/f'prefix{k}';r=e.read(folder/'result.json')
        for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert e.sha(folder/name)==r[key]
        scores=np.load(folder/'scores.npz');np.testing.assert_array_equal(scores['ID'],meta['ID'][meta['fold']==k]);probabilities[k]=scores['score']
    folds=[]
    for k in [2,3,4,5]:
        mask=(meta['fold']>=1)&(meta['fold']<k)
        choice=e.select_threshold(meta['y'][mask],np.concatenate([probabilities[j] for j in range(1,k)]))
        metrics=e.evaluate(meta['y'][meta['fold']==k],probabilities[k],choice['threshold'])
        folds.append(dict(k=k,choice=choice,metrics=metrics))
    primary={key:sum(f['metrics'][key] for f in folds if f['k']>=3) for key in ['TP','FP','FN','utility']}
    e.write(e.HERE/'sequence/results.json',dict(primary=primary,gain=primary['utility']-260755,folds=folds))
    print('SEQUENCE_COMPLETE',primary,flush=True)

def main():
    prepare()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(fit,k) for k in range(1,6)]):print('SEQUENCE_FIT',future.result(),flush=True)
    summarize()
if __name__=='__main__':
    main()
