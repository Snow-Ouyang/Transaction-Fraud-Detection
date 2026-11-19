"""Three fixed sequence representations, independent XGB30 additions."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys, json, os, time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'models/category_normal_context'))
import run_experiment as engine
read=engine.read
write=engine.write
sha=engine.sha

def aggregate(times, probability, thresholds):
    """Arrays sorted by time. Entire equal-time groups excluded."""
    end=np.searchsorted(times,times,side='left')
    start=np.maximum(np.searchsorted(times,times-86400,side='left'),end-10)
    strength=np.full(len(times),np.nan)
    age=np.full(len(times),np.nan)
    for offset in range(1,11):
        previous=end-offset
        valid=previous>=start
        current=np.flatnonzero(valid)
        prior=previous[valid]
        known=np.isfinite(probability[prior])&np.isfinite(thresholds[prior])
        current=current[known];prior=prior[known]
        values=np.log1p(probability[prior]/thresholds[prior])
        strength[current]=np.fmax(strength[current],values)
        flagged=probability[prior]>=thresholds[prior]
        current=current[flagged];prior=prior[flagged]
        age[current]=np.fmin(age[current],np.log1p(times[current]-times[prior]))
    return np.column_stack([strength,age]).astype('float32')

def base_predictions():
    p=read(ROOT/'models/category_normal_context/protocol.json')
    meta=engine.metadata()
    probabilities=np.full(len(meta['ID']),np.nan)
    thresholds=np.full(len(meta['ID']),np.nan)
    for job in p['baseline']['jobs']:
        k=job['spec']['k'];folder=ROOT/'models/xgb29_behavior_campaign/runs'/job['run_id']
        result=read(folder/'result.json')
        assert sha(folder/'scores.npz')==result['score_sha256']
        scores=np.load(folder/'scores.npz')
        np.testing.assert_array_equal(scores['ID'],meta['ID'][meta['fold']==k])
        probabilities[meta['fold']==k]=scores['score']
    for k in range(2,6):
        mask=(meta['fold']>=1)&(meta['fold']<k)
        thresholds[meta['fold']==k]=engine.select_threshold(meta['y'][mask],probabilities[mask])['threshold']
    return p,meta,probabilities,thresholds

def prepare():
    HERE.mkdir(exist_ok=True)
    for name in ['runs','qa']:(HERE/name).mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():
        check()
        return
    p,meta,probabilities,thresholds=base_predictions()
    p={**p,'branches':{'strength':[0],'recency':[1],'joint':[0,1]},'feature_names':['prior_max_log_score_ratio10_24h','prior_flag_log_age10_24h'],
       'new_fits':15,'workers':5,'formulas':['max log1p(p/threshold) of available previous forward decisions','log1p seconds since most recent previously flagged transaction'],
       'history':'last10 strictly earlier events within24h, entire same-second group excluded',
       'missing':'strength missing if no historical decision available, recency missing if no previous flag',
       'selection':'highest pooled official score on fixed2024Q4/2025Q1/2025Q2 including baseline; early2024Q3 stress separate',
       'limitations':'adaptive historical development. Original XGB30 is a frozen first-stage scorer. No current-event or future labels enter sequence features; no automatic promotion or additional grid.'}
    write(HERE/'protocol.json',p)
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','unix_time','cc_num'],dtype={'cc_num':'string'})
    raw=raw.set_index('ID').loc[meta['ID']].reset_index()
    times=raw.unix_time.to_numpy()
    values=np.full((len(raw),2),np.nan,dtype='float32')
    for indices in raw.groupby('cc_num',sort=False).indices.values():
        order=np.asarray(indices)[np.argsort(times[indices],kind='stable')]
        values[order]=aggregate(times[order],probabilities[order],thresholds[order])
    np.save(HERE/'features.npy',values)
    # Independent literal replay of 60 case/control histories from preceding diagnostic.
    positions={int(identifier):i for i,identifier in enumerate(meta['ID'])}
    records=read(ROOT/'models/category_normal_context/sequence_diagnostic.json')['records']
    for record in records:
        prior=[positions[row['ID']] for row in record['prior_transactions'] if row['seconds_before']<=86400]
        prior=[i for i in prior if np.isfinite(probabilities[i]) and np.isfinite(thresholds[i])]
        index=positions[record['ID']]
        strength=max([np.log1p(probabilities[i]/thresholds[i]) for i in prior],default=np.nan)
        age=min([np.log1p(times[index]-times[i]) for i in prior if probabilities[i]>=thresholds[i]],default=np.nan)
        np.testing.assert_allclose(values[index],[strength,age],rtol=1e-6,atol=1e-6,equal_nan=True)
    # Literal boundary checks, including current-second and >24h exclusion.
    ts=np.array([0,0,1,86401,86402]);pr=np.array([.9,.1,.8,.7,.6]);th=np.full(5,.5)
    actual=aggregate(ts,pr,th)
    np.testing.assert_allclose(actual[0],[np.nan,np.nan],equal_nan=True)
    np.testing.assert_allclose(actual[2],[np.log1p(1.8),np.log1p(1)],rtol=1e-6)
    np.testing.assert_allclose(actual[3],[np.log1p(1.6),np.log1p(86400)],rtol=1e-6)
    paths=[Path(__file__),HERE/'protocol.json',HERE/'features.npy',ROOT/'fraudTrain.csv',ROOT/'models/category_normal_context/run_experiment.py',ROOT/'models/category_normal_context/protocol.json']
    paths += [Path(p['columns'][name]['path']) for name in p['features']]
    paths += [ROOT/'models/block_feature_selection/columns'/f'{name}.npy' for name in ['ID','y','fold']]
    for job in p['baseline']['jobs']:
        paths += [ROOT/'models/xgb29_behavior_campaign/runs'/job['run_id']/name for name in ['result.json','scores.npz','schema.json','native_parameters.json']]
    for branch in p['branches']:
        for k in range(1,6):(HERE/'runs'/f'{branch}_{k}').mkdir(exist_ok=True)
    write(HERE/'manifest.json',dict(hashes={str(path.relative_to(ROOT)):sha(path) for path in paths}))
    write(HERE/'qa/preflight.json',dict(all_passed=True,causal_history_replays=60,same_second_and24h_boundaries=True,new_fits=15,baseline_reuse=5))

def check():
    for path,digest in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==digest,path

def validate(branch,k):
    p=read(HERE/'protocol.json');meta=engine.metadata();folder=HERE/'runs'/f'{branch}_{k}'
    result=read(folder/'result.json')
    for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/name)==result[key]
    assert result['parameters']==engine.parameters(p,'xgboost',p['config'])
    assert result['fit_n']==int((meta['fold']<k).sum())
    features=p['features']+[p['feature_names'][i] for i in p['branches'][branch]]
    assert read(folder/'schema.json')['features']==features
    native=read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
    for name in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:
        assert np.isclose(float(tree[name]),float(result['parameters'][name]),rtol=1e-6)
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800
    assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    assert int(native['generic_param']['seed'])==7406
    scores=np.load(folder/'scores.npz');np.testing.assert_array_equal(scores['ID'],meta['ID'][meta['fold']==k])
    assert np.isfinite(scores['score']).all() and np.all((scores['score']>=0)&(scores['score']<=1))
    return scores['score']

def fit(branch,k):
    folder=HERE/'runs'/f'{branch}_{k}'
    if (folder/'result.json').exists():validate(branch,k);return branch,k,'reused'
    p=read(HERE/'protocol.json');meta=engine.metadata()
    frame=pd.DataFrame({name:np.load(p['columns'][name]['path'],mmap_mode='r') for name in p['features']},copy=False)
    values=np.load(HERE/'features.npy',mmap_mode='r')
    features=list(p['features'])
    for i in p['branches'][branch]:
        features.append(p['feature_names'][i]);frame[p['feature_names'][i]]=values[:,i]
    mask=meta['fold']<k;target=meta['fold']==k
    schema=engine.schema_for(frame.loc[mask],features,p['categorical_features'])
    model=engine.make_model(p,'xgboost',p['config'],features);start=time.perf_counter()
    model.fit(engine.transform(frame.loc[mask],schema,'xgboost'),meta['y'][mask]);seconds=time.perf_counter()-start
    probability=model.predict_proba(engine.transform(frame.loc[target],schema,'xgboost'))[:,1].astype('float64')
    np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target],score=probability)
    write(folder/'schema.json',schema);write(folder/'native.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(branch=branch,k=k,fit_n=int(mask.sum()),fit_seconds=seconds,parameters=engine.parameters(p,'xgboost',p['config']),score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native.json')))
    validate(branch,k);return branch,k,'trained'

def summarize():
    check();p,meta,base_prob,base_t=base_predictions();protocol=read(HERE/'protocol.json');rows=[]
    for branch in ['baseline',*protocol['branches']]:
        predictions={k:base_prob[meta['fold']==k] if branch=='baseline' else validate(branch,k) for k in range(1,6)}
        folds=[]
        for k in [2,3,4,5]:
            mask=(meta['fold']>=1)&(meta['fold']<k);cal=np.concatenate([predictions[j] for j in range(1,k)]);cy=meta['y'][mask]
            choice=engine.select_threshold(cy,cal)
            # Independent unique-value cost scan.
            unique,inverse=np.unique(cal,return_inverse=True);gains=np.bincount(inverse,weights=np.where(cy==1,150,-5),minlength=len(unique))
            assert choice['threshold_window_utility']==-100*int(cy.sum())+max(0,int(np.cumsum(gains[::-1]).max()))
            metrics=engine.evaluate(meta['y'][meta['fold']==k],predictions[k],choice['threshold'])
            folds.append(dict(k=k,choice=choice,metrics=metrics))
        pooled={name:sum(f['metrics'][name] for f in folds if f['k']>=3) for name in ['TP','FP','FN','utility']}
        rows.append(dict(branch=branch,primary=pooled,gain=pooled['utility']-260755,folds=folds))
    assert rows[0]['primary']['utility']==260755
    for row in rows:row['period_gains']=[f['metrics']['utility']-base['metrics']['utility'] for f,base in zip(row['folds'][1:],rows[0]['folds'][1:])]
    write(HERE/'results.json',rows)
    winner=max(rows,key=lambda row:row['primary']['utility'])
    write(HERE/'selected_model.json',dict(research_winner=winner['branch'],score=winner['primary']['utility'],gain=winner['gain'],production_adoption=False))
    lines=['# 连续异常强度和时间间隔序列实验','', '|方案|score|增量|逐期增量|FP|FN|2024Q3|','|---|---:|---:|---|---:|---:|---:|']
    for row in rows:
        v=row['primary'];lines.append(f"|{row['branch']}|{v['utility']}|{row['gain']:+d}|{row['period_gains']}|{v['FP']}|{v['FN']}|{row['folds'][0]['metrics']['utility']}|")
    lines += ['', 'strength为此前24小时最近10笔的最大log1p(p/当时阈值)。recency为其中最近一次历史异常标记距今秒数的log1p。两个单加和联合各自从原XGB30起点训练。', '', '前推概率来自冻结的第一阶段XGB30，各历史阈值只看此前季度。当前事件和同秒事件全部排除。训练前期缺少历史模型决策，按缺失值处理。将来若生成正式预测，需要复现第一阶段打分与第二阶段序列流程。', '', '新增15拟合，基线5预测复用。完成60条历史回放、合成同秒/24h边界、ID/schema/native参数/源文件与概率哈希以及16条独立阈值成本扫描。', '', '这些时期和序列假设经过反复研究，结果属于本地开发证据。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,new_fits=15,reused_fits=5,independent_threshold_curves=16,baseline_exact=True,winner=winner['branch'],gain=winner['gain']))
    print('COMPLETE',json.dumps([{key:row[key] for key in ['branch','primary','gain','period_gains']} for row in rows]),flush=True)

def main():
    prepare();check();lock=HERE/'pipeline.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        with ProcessPoolExecutor(max_workers=5) as pool:
            futures=[pool.submit(fit,branch,k) for branch in ['strength','recency','joint'] for k in range(1,6)]
            for future in as_completed(futures):print('FIT_COMPLETE',*future.result(),flush=True)
        summarize()
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
