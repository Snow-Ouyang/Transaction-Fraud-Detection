"""One bounded conditional relationship experiment on the joint32 baseline."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util, sys, os, time, json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'models/sequence_strength_recency'
spec=importlib.util.spec_from_file_location('sequence_core',ROOT/'models/category_normal_context/run_experiment.py')
engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
read=engine.read;write=engine.write;sha=engine.sha

def first_stage():
    p=read(SOURCE/'protocol.json');meta=engine.metadata()
    probability=np.full(len(meta['ID']),np.nan);threshold=np.full(len(meta['ID']),np.nan)
    for job in p['baseline']['jobs']:
        k=job['spec']['k'];folder=ROOT/'models/xgb29_behavior_campaign/runs'/job['run_id']
        result=read(folder/'result.json');assert sha(folder/'scores.npz')==result['score_sha256']
        scores=np.load(folder/'scores.npz');np.testing.assert_array_equal(scores['ID'],meta['ID'][meta['fold']==k])
        probability[meta['fold']==k]=scores['score']
    for k in range(2,6):
        mask=(meta['fold']>=1)&(meta['fold']<k)
        threshold[meta['fold']==k]=engine.select_threshold(meta['y'][mask],probability[mask])['threshold']
    return p,meta,probability,threshold

def aggregate(times,amount,category,probability,threshold):
    end=np.searchsorted(times,times,side='left')
    start=np.maximum(np.searchsorted(times,times-86400,side='left'),end-10)
    available=np.zeros(len(times),dtype='int32')
    count=np.zeros(len(times),dtype='float32');same=np.zeros(len(times),dtype='float32')
    change=np.full(len(times),np.nan,dtype='float32')
    for offset in range(1,11):
        prior=end-offset;current=np.flatnonzero(prior>=start);prior=prior[current]
        known=np.isfinite(probability[prior])&np.isfinite(threshold[prior])
        current=current[known];prior=prior[known];available[current]+=1
        flagged=probability[prior]>=threshold[prior];current=current[flagged];prior=prior[flagged]
        count[current]+=1;same[current]+=(category[current]==category[prior])
        latest=np.isnan(change[current])
        selected=current[latest];previous=prior[latest]
        change[selected]=np.log1p(amount[selected])-np.log1p(amount[previous])
    count[available==0]=np.nan;same[available==0]=np.nan
    return np.column_stack([count,same,change]).astype('float32')

def prepare():
    HERE.mkdir(exist_ok=True)
    for name in ['runs','qa']:(HERE/name).mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():check();return
    assert read(SOURCE/'qa/post_run_audit.json')['all_passed']
    p,meta,probability,threshold=first_stage()
    p.update(branches={'count':[0],'same_category':[1],'amount_change':[2],'joint':[0,1,2]},
        added_names=['prior_flag_count10_24h','prior_same_category_flags10_24h','log_amount_change_from_last_flag10_24h'],
        baseline_features=['prior_max_log_score_ratio10_24h','prior_flag_log_age10_24h'],
        source_baseline_score=261020,original30_score=260755,new_fits=20,workers=5,
        design='Four independent branches from joint32. Fixed original XGB params and prior-only calibration. No merging single-add winners.',
        formulas=['Prior flag count','Count prior flagged events matching current category','log1p current amount minus log1p most recent flagged amount'],
        history='last10 strictly earlier transactions within24h, entire same second excluded',
        missing='counts missing if no historical forward decision; amount change missing if no prior flag',
        selection='pooled official score on2024Q4/2025Q1/2025Q2 includingjoint32;2024Q3 stress separate')
    write(HERE/'protocol.json',p)
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','cc_num','unix_time','amt','category'],dtype={'cc_num':'string'})
    raw=raw.set_index('ID').loc[meta['ID']].reset_index()
    times=raw.unix_time.to_numpy();amount=raw.amt.to_numpy();category=raw.category.to_numpy()
    values=np.full((len(raw),3),np.nan,dtype='float32')
    for indices in raw.groupby('cc_num',sort=False).indices.values():
        order=np.asarray(indices)[np.argsort(times[indices],kind='stable')]
        values[order]=aggregate(times[order],amount[order],category[order],probability[order],threshold[order])
    np.save(HERE/'features.npy',values)
    old=np.load(ROOT/'models/category_normal_context/sequence/feature.npy')
    np.testing.assert_array_equal(values[:,0],old)
    # Literal replay against existing case/control histories, independent of vectorization.
    positions={int(identifier):i for i,identifier in enumerate(meta['ID'])}
    records=read(ROOT/'models/category_normal_context/sequence_diagnostic.json')['records']
    for record in records:
        index=positions[record['ID']]
        prior=[positions[r['ID']] for r in record['prior_transactions'] if r['seconds_before']<=86400]
        known=[j for j in prior if np.isfinite(probability[j]) and np.isfinite(threshold[j])]
        flagged=[j for j in known if probability[j]>=threshold[j]]
        count=len(flagged) if known else np.nan
        same=sum(category[j]==category[index] for j in flagged) if known else np.nan
        latest=max(flagged,key=lambda j:times[j]) if flagged else None
        change=np.log1p(amount[index])-np.log1p(amount[latest]) if latest is not None else np.nan
        np.testing.assert_allclose(values[index],[count,same,change],rtol=1e-6,atol=1e-6,equal_nan=True)
    paths=[Path(__file__),HERE/'protocol.json',HERE/'features.npy',SOURCE/'features.npy',SOURCE/'protocol.json',SOURCE/'qa/post_run_audit.json',ROOT/'models/category_normal_context/run_experiment.py',ROOT/'fraudTrain.csv']
    paths += [Path(p['columns'][name]['path']) for name in p['features']]
    for k in range(1,6):
        paths += [SOURCE/'runs'/f'joint_{k}'/name for name in ['result.json','scores.npz','schema.json','native.json']]
    for branch in p['branches']:
        for k in range(1,6):(HERE/'runs'/f'{branch}_{k}').mkdir(exist_ok=True)
    write(HERE/'manifest.json',dict(hashes={str(path.relative_to(ROOT)):sha(path) for path in paths}))
    write(HERE/'qa/preflight.json',dict(all_passed=True,new_fits=20,reused_baseline_fits=5,count_exact_previous_feature=True,literal_history_records=60))

def check():
    for path,digest in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==digest,path

def validate(branch,k):
    folder=HERE/'runs'/f'{branch}_{k}';p=read(HERE/'protocol.json');meta=engine.metadata();r=read(folder/'result.json')
    for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/name)==r[key]
    assert r['parameters']==engine.parameters(p,'xgboost',p['config']) and r['fit_n']==int((meta['fold']<k).sum())
    schema=read(folder/'schema.json')
    assert schema['features']==p['features']+p['baseline_features']+[p['added_names'][i] for i in p['branches'][branch]]
    native=read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
    for name in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:
        assert np.isclose(float(tree[name]),float(r['parameters'][name]),rtol=1e-6)
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800
    assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    assert int(native['generic_param']['seed'])==7406 and int(native['generic_param']['nthread'])==4
    scores=np.load(folder/'scores.npz');np.testing.assert_array_equal(scores['ID'],meta['ID'][meta['fold']==k]);assert np.isfinite(scores['score']).all() and np.all((scores['score']>=0)&(scores['score']<=1))
    return scores['score']

def fit(branch,k):
    folder=HERE/'runs'/f'{branch}_{k}'
    if (folder/'result.json').exists():validate(branch,k);return branch,k,'reused'
    p=read(HERE/'protocol.json');meta=engine.metadata()
    frame=pd.DataFrame({name:np.load(p['columns'][name]['path'],mmap_mode='r') for name in p['features']},copy=False)
    base=np.load(SOURCE/'features.npy',mmap_mode='r');values=np.load(HERE/'features.npy',mmap_mode='r')
    for i,name in enumerate(p['baseline_features']):frame[name]=base[:,i]
    for i in p['branches'][branch]:frame[p['added_names'][i]]=values[:,i]
    features=list(frame.columns);mask=meta['fold']<k;target=meta['fold']==k
    schema=engine.schema_for(frame.loc[mask],features,p['categorical_features']);model=engine.make_model(p,'xgboost',p['config'],features)
    start=time.perf_counter();model.fit(engine.transform(frame.loc[mask],schema,'xgboost'),meta['y'][mask]);seconds=time.perf_counter()-start
    probability=model.predict_proba(engine.transform(frame.loc[target],schema,'xgboost'))[:,1].astype('float64')
    np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target],score=probability)
    write(folder/'schema.json',schema);write(folder/'native.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(branch=branch,k=k,fit_n=int(mask.sum()),fit_seconds=seconds,parameters=engine.parameters(p,'xgboost',p['config']),score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native.json')))
    validate(branch,k);return branch,k,'trained'

def summarize():
    check();p=read(HERE/'protocol.json');meta=engine.metadata();rows=[]
    for branch in ['baseline32',*p['branches']]:
        predictions={}
        for k in range(1,6):
            if branch=='baseline32':
                folder=SOURCE/'runs'/f'joint_{k}';scores=np.load(folder/'scores.npz');np.testing.assert_array_equal(scores['ID'],meta['ID'][meta['fold']==k]);predictions[k]=scores['score']
            else:predictions[k]=validate(branch,k)
        folds=[]
        for k in [2,3,4,5]:
            mask=(meta['fold']>=1)&(meta['fold']<k);cal=np.concatenate([predictions[j] for j in range(1,k)]);cy=meta['y'][mask]
            choice=engine.select_threshold(cy,cal)
            unique,inverse=np.unique(cal,return_inverse=True);gain=np.bincount(inverse,weights=np.where(cy==1,150,-5),minlength=len(unique))
            assert choice['threshold_window_utility']==-100*int(cy.sum())+max(0,int(np.cumsum(gain[::-1]).max()))
            metric=engine.evaluate(meta['y'][meta['fold']==k],predictions[k],choice['threshold']);folds.append(dict(k=k,choice=choice,metrics=metric))
        pooled={key:sum(f['metrics'][key] for f in folds if f['k']>=3) for key in ['TP','FP','FN','utility']}
        rows.append(dict(branch=branch,primary=pooled,folds=folds,gain=pooled['utility']-261020,gain_vs_original30=pooled['utility']-260755))
    assert rows[0]['primary']['utility']==261020
    for row in rows:row['period_gains']=[f['metrics']['utility']-b['metrics']['utility'] for f,b in zip(row['folds'][1:],rows[0]['folds'][1:])]
    write(HERE/'results.json',rows);winner=max(rows,key=lambda r:r['primary']['utility'])
    write(HERE/'selected_model.json',dict(research_winner=winner['branch'],score=winner['primary']['utility'],gain=winner['gain'],gain_vs_original30=winner['gain_vs_original30'],production_adoption=False))
    lines=['# 联合32项模型的序列关系增量','', '|方案|score|相对32项|逐期增量|FP|FN|2024Q3|','|---|---:|---:|---|---:|---:|---:|']
    for row in rows:
        v=row['primary'];lines.append(f"|{row['branch']}|{v['utility']}|{row['gain']:+d}|{row['period_gains']}|{v['FP']}|{v['FN']}|{row['folds'][0]['metrics']['utility']}|")
    lines+=['','所有分支从已测联合32项出发，参数和前推阈值规则固定。新特征为此前异常笔数、同类别异常笔数，以及当前与最近异常交易的log1p金额差。三个单加与全部联合独立测试。','','历史窗口固定此前24小时最近10笔，整组同秒事件排除。第一阶段预测及阈值使用各历史时点已知数据。缺乏历史决策的计数缺失，无此前异常的金额差缺失。','','这些时期与假设已经被反复用于研发，本轮为条件开发证据。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,new_fits=20,reused_fits=5,threshold_curves=20,baseline32_exact=True,source_hashes=True))
    print('COMPLETE',json.dumps([{key:r[key] for key in ['branch','primary','gain','period_gains']} for r in rows]),flush=True)

def main():
    prepare();check();lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        with ProcessPoolExecutor(max_workers=5) as pool:
            futures=[pool.submit(fit,branch,k) for branch in ['count','same_category','amount_change','joint'] for k in range(1,6)]
            for future in as_completed(futures):print('FIT_COMPLETE',*future.result(),flush=True)
        summarize()
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
