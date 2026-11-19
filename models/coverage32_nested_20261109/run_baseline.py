"""Own public32 baseline under frozen purged coverage splits, nested teachers."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import importlib.util,os,json,time
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent;R=H.parents[1];SPLITS=R/'models/evaluation_reset_20261109'
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
e=load('nested32_core',R/'models/category_normal_context/run_experiment.py')
a=load('nested32_history',R/'models/data_mechanism_audit_20261109/run_audit.py')
read=e.read;write=e.write;sha=e.sha

def roles(outer):return np.load(SPLITS/'splits'/f'coverage_{outer}.npz')
def frame_for(p,outer=None):
    f=pd.DataFrame({n:np.load(p['columns'][n]['path'],mmap_mode='r') for n in p['features']},copy=False)
    if outer is not None:
        seq=np.load(H/'risks'/f'outer{outer}.npy',mmap_mode='r')
        for i,n in enumerate(p['sequence_names']):f[n]=seq[:,i]
    return f

def prepare():
    if (H/'manifest.json').exists():check();return
    for n in ['runs','risks','qa']:(H/n).mkdir(exist_ok=True)
    old=read(R/'models/sequence32_parameters/protocol.json');p={k:old[k] for k in ['seed','categorical_features','xgboost_fixed','catboost_fixed','columns','features','sequence_names']}
    p['teacher']=read(R/'models/category_normal_context/protocol.json')['config'];p['stage2']=read(R/'models/sequence32_parameters/selected_model.json')['config']
    p.update(user_baseline='Public champion own32(151190 user-reported), preserved architecture/parameters/history/calibration; new nesting changes evaluation fits, not production model.',workers=5,threads=4,new_fits=30,teacher_fits=25,stage2_fits=5,
        group_protocol=str((SPLITS/'evaluation_protocol.json').relative_to(R)),
        authorization='User explicitly continued with32 as baseline. This extension supersedes the single-stage-only restriction only by fully regenerating outer-specific supervised risk inputs; original splits/purges unchanged.',
        teacher_fit='outer.fit AND chronological fold<k. Every teacher and its threshold excludes ALL outer calibration/score labels; scores generated for all records in chronological quarter k, k=1..5.',
        teacher_threshold='For each history quarter k>=2 use own nested teacher probabilities on outer.fit AND1<=fold<k only. fold0 probabilities missing; fold1 threshold missing, matching original warmup.',
        history='Static customer key, last10 events in24h with entire equal-second group excluded. Earlier unlabeled calibration/score events may appear in histories, but their labels never enter teacher fitting/calibration.',
        stage2_fit='Original raw30+2 regenerated risk columns, fit outer.fit, stage2 threshold only outer.calibration; final score outer.score.',
        outputs='One coverage baseline, not a search; report all5folds/all18months and fixed warmup/mature slices. Original forward261195 remains distinct.',
        limitations='Retrospective coverage stage2 training may use calendar labels after held-out events; NOT forward or independent blind validation. Nested teachers remain strictly earlier. Existing labels repeatedly inspected. Different training size from full production baseline.',
        selection='No new model selection or weighted combination of old/public/coverage scores. No HPO, class weights, feature changes, test reading/predictions/Kaggle/push/native weights.')
    write(H/'protocol.json',p)
    meta=e.metadata();cols=['ID','unix_time','first','last','street','zip','dob','category'];types={n:'string' for n in cols if n not in ['ID','unix_time']}
    raw=pd.read_csv(R/'fraudTrain.csv',usecols=cols,dtype=types).set_index('ID').loc[meta['ID']].reset_index()
    birth=pd.to_datetime(raw.dob,format='mixed');identity=raw[['first','last','street','zip']].copy();identity['zip']=identity.zip.str.zfill(5);identity['dob_iso']=birth.dt.strftime('%Y-%m-%d')
    key=pd.util.hash_pandas_object(identity,index=False).to_numpy(dtype='uint64');assert identity.drop_duplicates().shape[0]==len(np.unique(key))
    np.save(H/'customer_key.npy',key);np.save(H/'unix_time.npy',raw.unix_time.to_numpy());np.save(H/'category.npy',raw.category.to_numpy(dtype='str'))
    np.testing.assert_array_equal(pd.to_datetime(raw.unix_time,unit='s').dt.month.to_numpy()+12*(pd.to_datetime(raw.unix_time,unit='s').dt.year.to_numpy()-2024)-1,np.load(R/'models/xgb34_training_search/month.npy'))
    # Replay unrestricted teacher history solely to verify exact baseline feature semantics.
    prob=np.full(len(raw),np.nan);th=prob.copy();paths=[Path(__file__),H/'protocol.json',R/'fraudTrain.csv',SPLITS/'evaluation_protocol.json',SPLITS/'qa/independent_final_audit.json',R/'models/category_normal_context/run_experiment.py',R/'models/data_mechanism_audit_20261109/run_audit.py',R/'models/capacity_comparison/model_io.py',R/'models/core_baseline/run_core.py']
    for k in range(1,6):
        folder=R/'models/xgb29_behavior_campaign/runs'/f'r002_c025__prefix{k}';r=read(folder/'result.json');assert sha(folder/'scores.npz')==r['score_sha256'];z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][meta['fold']==k]);prob[meta['fold']==k]=z['score'];paths += [folder/'result.json',folder/'scores.npz']
    for k in range(2,6):
        m=(meta['fold']>=1)&(meta['fold']<k);th[meta['fold']==k]=e.select_threshold(meta['y'][m],prob[m])['threshold']
    replay=np.full((len(raw),2),np.nan,dtype='float32');tt=raw.unix_time.to_numpy()
    for ix in pd.Series(key).groupby(key,sort=False).indices.values():replay[ix]=a.aggregate(tt[ix],prob[ix],th[ix])
    np.testing.assert_array_equal(replay,np.load(R/'models/sequence_strength_recency/features.npy'))
    for outer in range(5):
        sp=SPLITS/'splits'/f'coverage_{outer}.npz';assert sha(sp)==read(SPLITS/'evaluation_protocol.json')['splits'][outer]['sha256'];paths.append(sp)
        for stage,k in [('teacher',k) for k in range(1,6)]+[('stage2',0)]:(H/'runs'/f'{stage}_{outer}_{k}').mkdir(exist_ok=True)
    paths += [Path(p['columns'][n]['path']) for n in p['features']]
    paths += [R/'models/block_feature_selection/columns'/f'{n}.npy' for n in ['ID','y','fold']]
    paths += [H/f'{n}.npy' for n in ['customer_key','unix_time','category']]
    paths += [R/'models/xgb34_training_search/month.npy',R/'models/sequence_strength_recency/features.npy']
    write(H/'manifest.json',dict(hashes={str(x.relative_to(R)):sha(x) for x in paths}))
    write(H/'qa/preflight.json',dict(all_passed=True,original_risk_features_exact=True,outer_splits_frozen=True,new_fits=30,no_test_read=True))

def check():
    for path,d in read(H/'manifest.json')['hashes'].items():assert sha(R/path)==d,path

def masks(stage,outer,k,meta):
    r=roles(outer)
    if stage=='teacher':return r['fit']&(meta['fold']<k),meta['fold']==k
    return r['fit'],r['calibration']|r['score']

def validate(stage,outer,k):
    p=read(H/'protocol.json');meta=e.metadata();folder=H/'runs'/f'{stage}_{outer}_{k}';r=read(folder/'result.json');config=p['teacher'] if stage=='teacher' else p['stage2'];fit,target=masks(stage,outer,k,meta)
    for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/name)==r[key]
    assert r['parameters']==e.parameters(p,'xgboost',config) and r['fit_n']==int(fit.sum())
    assert r['fit_ID_sha256']==__import__('hashlib').sha256(np.asarray(meta['ID'][fit],dtype='int64').tobytes()).hexdigest()
    assert not (fit&roles(outer)['calibration']).any() and not (fit&roles(outer)['score']).any()
    names=p['features']+([] if stage=='teacher' else p['sequence_names']);assert read(folder/'schema.json')['features']==names
    native=read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
    for n in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:assert np.isclose(float(tree[n]),float(r['parameters'][n]),rtol=1e-6)
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800 and int(native['generic_param']['seed'])==7406 and int(native['generic_param']['nthread'])==4
    assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][target]);assert np.isfinite(z['score']).all() and ((z['score']>=0)&(z['score']<=1)).all()
    return z['score']

def fit(stage,outer,k):
    folder=H/'runs'/f'{stage}_{outer}_{k}'
    if (folder/'result.json').exists():validate(stage,outer,k);return stage,outer,k,'reused'
    p=read(H/'protocol.json');meta=e.metadata();frame=frame_for(p,None if stage=='teacher' else outer);fitmask,target=masks(stage,outer,k,meta);config=p['teacher'] if stage=='teacher' else p['stage2'];names=list(frame.columns)
    assert not (fitmask&(roles(outer)['score']|roles(outer)['calibration'])).any()
    schema=e.schema_for(frame.loc[fitmask],names,p['categorical_features']);model=e.make_model(p,'xgboost',config,names);start=time.perf_counter()
    model.fit(e.transform(frame.loc[fitmask],schema,'xgboost'),meta['y'][fitmask]);seconds=time.perf_counter()-start
    score=model.predict_proba(e.transform(frame.loc[target],schema,'xgboost'))[:,1].astype('float64')
    np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target],score=score);write(folder/'schema.json',schema);write(folder/'native.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(stage=stage,outer=outer,k=k,fit_n=int(fitmask.sum()),score_n=int(target.sum()),fit_ID_sha256=__import__('hashlib').sha256(np.asarray(meta['ID'][fitmask],dtype='int64').tobytes()).hexdigest(),parameters=e.parameters(p,'xgboost',config),fit_seconds=seconds,score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native.json')))
    validate(stage,outer,k);return stage,outer,k,'trained'

def risks():
    p=read(H/'protocol.json');meta=e.metadata();keys=np.load(H/'customer_key.npy');times=np.load(H/'unix_time.npy');groups=pd.Series(keys).groupby(keys,sort=False).indices;reports=[]
    for outer in range(5):
        F=roles(outer)['fit'];prob=np.full(len(keys),np.nan);th=prob.copy();choices={}
        for k in range(1,6):prob[meta['fold']==k]=validate('teacher',outer,k)
        for k in range(2,6):
            cal=F&(meta['fold']>=1)&(meta['fold']<k);assert not (cal&(roles(outer)['calibration']|roles(outer)['score'])).any()
            choice=e.select_threshold(meta['y'][cal],prob[cal]);choices[k]=dict(**choice,calibration_n=int(cal.sum()),calibration_ID_sha256=__import__('hashlib').sha256(np.asarray(meta['ID'][cal],dtype='int64').tobytes()).hexdigest());th[meta['fold']==k]=choice['threshold']
        matrix=np.full((len(keys),2),np.nan,dtype='float32')
        for ix in groups.values():matrix[ix]=a.aggregate(times[ix],prob[ix],th[ix])
        # Independent literal reference including score/calibration histories.
        sample=np.random.default_rng(7406+outer).choice(len(keys),160,replace=False)
        for i in sample:
            ix=groups[keys[i]];prior=ix[times[ix]<times[i]][-10:];prior=prior[times[prior]>=times[i]-86400];prior=prior[np.isfinite(prob[prior])&np.isfinite(th[prior])]
            s=max([np.log1p(prob[j]/th[j]) for j in prior],default=np.nan);age=min([np.log1p(times[i]-times[j]) for j in prior if prob[j]>=th[j]],default=np.nan)
            np.testing.assert_allclose(matrix[i],[s,age],rtol=1e-6,atol=1e-6,equal_nan=True)
        np.save(H/'risks'/f'outer{outer}.npy',matrix);reports.append(dict(outer=outer,thresholds=choices,literal_histories=160,sha256=sha(H/'risks'/f'outer{outer}.npy'),warmup_original=True))
    write(H/'qa/nested_risk_features.json',dict(all_passed=True,outer_risks=reports,excluded_score_and_calibration_labels=True,literal_histories=800))

def summarize():
    check();p=read(H/'protocol.json');meta=e.metadata();allscore=np.full(len(meta['ID']),np.nan);allflag=np.zeros(len(meta['ID']),bool);rows=[];months=np.load(R/'models/xgb34_training_search/month.npy');cats=np.load(H/'category.npy')
    for outer in range(5):
        r=roles(outer);target=r['calibration']|r['score'];probs=validate('stage2',outer,0);full=np.full(len(meta['ID']),np.nan);full[target]=probs;choice=e.select_threshold(meta['y'][r['calibration']],full[r['calibration']]);t=choice['threshold']
        metrics=e.evaluate(meta['y'][r['score']],full[r['score']],t);rows.append(dict(outer=outer,choice=choice,metrics=metrics));allscore[r['score']]=full[r['score']];allflag[r['score']]=full[r['score']]>=t
    assert np.isfinite(allscore).all();total=a.metric(meta['y'],allflag)
    assert total['score']==sum(r['metrics']['utility'] for r in rows)
    tables=[]
    for m in range(18):
        mask=months==m;tables.append(dict(month=m,**a.metric(meta['y'][mask],allflag[mask])))
    pd.DataFrame(tables).to_csv(H/'monthly.csv',index=False)
    category=[]
    for c in np.unique(cats):
        mask=cats==c;category.append(dict(category=c,**a.metric(meta['y'][mask],allflag[mask])))
    pd.DataFrame(category).to_csv(H/'category_metrics.csv',index=False)
    slices={}
    for name,mask in [('warmup_quarters0_1',meta['fold']<2),('mature_quarters2_5',meta['fold']>=2),('original_primary_months',meta['fold']>=3)]:slices[name]=a.metric(meta['y'][mask],allflag[mask])
    np.savez_compressed(H/'coverage_predictions.npz',ID=meta['ID'],score=allscore,flag=allflag.astype('int8'))
    write(H/'results.json',dict(status='complete',baseline='own32_nested',coverage_total=total,coverage_score_per10000=total['score']/len(meta['ID'])*10000,outer=rows,slices=slices,original_forward_score=261195,original_forward_rows=720005,public_champion_user_reported=151190,new_fits=30,production_adoption=False,source_hashes_verified=True,predictions_sha256=sha(H/'coverage_predictions.npz')))
    write(H/'progress.json',dict(status='complete',completed=30,total=30));print('COMPLETE',json.dumps(dict(total=total,slices=slices)),flush=True)

def main():
    prepare();check();lock=H/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        done=0
        for stage in ['teacher','stage2']:
            if stage=='stage2':risks()
            jobs=[(stage,o,k) for o in range(5) for k in (range(1,6) if stage=='teacher' else [0])]
            with ProcessPoolExecutor(max_workers=5) as pool:
                fs=[pool.submit(fit,*job) for job in jobs]
                for f in as_completed(fs):
                    result=f.result();done+=1;write(H/'progress.json',dict(status=stage,completed=done,total=30));print('FIT_COMPLETE',*result,flush=True)
        summarize()
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
