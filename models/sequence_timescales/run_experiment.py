"""Six bounded time/decay/persistence alternatives to public joint32/lambda5."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util, json, os, time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'models/sequence_strength_recency'
BASE=ROOT/'models/sequence32_parameters'
spec=importlib.util.spec_from_file_location('timescale_core',ROOT/'models/category_normal_context/run_experiment.py')
engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
read=engine.read;write=engine.write;sha=engine.sha

def aggregate(times,probability,threshold,window,count):
    """Entire current second excluded; four strictly-past sequence summaries."""
    end=np.searchsorted(times,times,side='left')
    start=np.maximum(np.searchsorted(times,times-window,side='left'),end-count)
    strength=np.full(len(times),np.nan);age=strength.copy();first=strength.copy();last=strength.copy();decayed=strength.copy()
    for offset in range(1,count+1):
        previous=end-offset;current=np.flatnonzero(previous>=start);prior=previous[current]
        available=np.isfinite(probability[prior])&np.isfinite(threshold[prior])
        current=current[available];prior=prior[available]
        values=np.log1p(probability[prior]/threshold[prior])
        strength[current]=np.fmax(strength[current],values)
        weighted=values*np.exp2(-(times[current]-times[prior])/21600.)
        decayed[current]=np.fmax(decayed[current],weighted)
        flags=probability[prior]>=threshold[prior];current=current[flags];prior=prior[flags]
        age[current]=np.fmin(age[current],np.log1p(times[current]-times[prior]))
        first[current]=np.fmin(first[current],times[prior]);last[current]=np.fmax(last[current],times[prior])
    return np.column_stack([strength,age,np.log1p(last-first),decayed]).astype('float32')

def first_stage():
    original=read(ROOT/'models/category_normal_context/protocol.json');meta=engine.metadata()
    probability=np.full(len(meta['ID']),np.nan);threshold=probability.copy();paths=[]
    for job in original['baseline']['jobs']:
        k=job['spec']['k'];folder=ROOT/'models/xgb29_behavior_campaign/runs'/job['run_id'];r=read(folder/'result.json')
        assert sha(folder/'scores.npz')==r['score_sha256'];a=np.load(folder/'scores.npz')
        np.testing.assert_array_equal(a['ID'],meta['ID'][meta['fold']==k]);probability[meta['fold']==k]=a['score']
        paths += [folder/name for name in ['result.json','scores.npz','schema.json','native_parameters.json']]
    for k in range(2,6):
        mask=(meta['fold']>=1)&(meta['fold']<k)
        threshold[meta['fold']==k]=engine.select_threshold(meta['y'][mask],probability[mask])['threshold']
    return meta,probability,threshold,paths

def prepare():
    HERE.mkdir(exist_ok=True)
    for name in ['runs','qa']:(HERE/name).mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():check();return
    assert read(BASE/'qa/post_run_audit.json')['all_passed']
    old=read(BASE/'protocol.json');selected=read(BASE/'selected_model.json')
    p={key:old[key] for key in ['seed','categorical_features','xgboost_fixed','catboost_fixed','columns','features','sequence_names']}
    p.update(config=selected['config'],baseline_score=261195,first_stage='Frozen original XGB30 forward scores and earlier-only thresholds',workers=5,new_fits=30,reused_fits=5,
        formulas={'span':'log1p(last flagged timestamp minus first flagged timestamp), last10 strictly earlier events within24h; one flag gives0, no flags givesNaN',
                  'decay':'max log1p(p/threshold)*2**(-age_seconds/21600), last10 within24h'},
        branches={
          'short6h':[dict(name='risk_max10_6h',column=1),dict(name='risk_age10_6h',column=2)],
          'long48h':[dict(name='risk_max10_48h',column=3),dict(name='risk_age10_48h',column=4)],
          'last5':[dict(name='risk_max5_24h',column=5),dict(name='risk_age5_24h',column=6)],
          'decay6h':[dict(name='risk_decay6h10_24h',column=7),dict(name=old['sequence_names'][1],base_column=1)],
          'span':[dict(name=old['sequence_names'][0],base_column=0),dict(name=old['sequence_names'][1],base_column=1),dict(name='risk_flag_log_span10_24h',column=0)],
          'decay_span':[dict(name='risk_decay6h10_24h',column=7),dict(name=old['sequence_names'][1],base_column=1),dict(name='risk_flag_log_span10_24h',column=0)]},
        primary='pooled official score on2024Q4/2025Q1/2025Q2 including original32lambda5',
        calibration='Each candidate independently pools earlier forward prefixes; outer2 stress separate',
        limitation='Repeated development, one fixed second-stage seed7406. Full-row/full-column sampling. No automatic combination of independent gains or expansion.')
    write(HERE/'protocol.json',p)
    meta,probability,threshold,paths=first_stage()
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','cc_num','unix_time'],dtype={'cc_num':'string'})
    raw=raw.set_index('ID').loc[meta['ID']].reset_index();times=raw.unix_time.to_numpy()
    values=np.full((len(raw),8),np.nan,dtype='float32');baseline=np.load(SOURCE/'features.npy',mmap_mode='r')
    for indices in raw.groupby('cc_num',sort=False).indices.values():
        order=np.asarray(indices)[np.argsort(times[indices],kind='stable')];tt=times[order];pr=probability[order];th=threshold[order]
        full=aggregate(tt,pr,th,86400,10)
        np.testing.assert_array_equal(full[:,:2],baseline[order])
        values[order,0]=full[:,2];values[order,7]=full[:,3]
        values[order,1:3]=aggregate(tt,pr,th,21600,10)[:,:2]
        values[order,3:5]=aggregate(tt,pr,th,172800,10)[:,:2]
        values[order,5:7]=aggregate(tt,pr,th,86400,5)[:,:2]
    np.save(HERE/'features.npy',values)
    # Independent literal windows for 60 prior case/control records, using raw histories.
    positions={int(identifier):i for i,identifier in enumerate(meta['ID'])}
    groups={key:np.asarray(indices) for key,indices in raw.groupby('cc_num',sort=False).groups.items()}
    def literal(indices,i):
        known=[j for j in indices if np.isfinite(probability[j]) and np.isfinite(threshold[j])]
        maximum=max([np.log1p(probability[j]/threshold[j]) for j in known],default=np.nan)
        flags=[j for j in known if probability[j]>=threshold[j]]
        age=min([np.log1p(times[i]-times[j]) for j in flags],default=np.nan)
        span=np.log1p(max(times[j] for j in flags)-min(times[j] for j in flags)) if flags else np.nan
        decay=max([np.log1p(probability[j]/threshold[j])*2**(-(times[i]-times[j])/21600.) for j in known],default=np.nan)
        return [maximum,age,span,decay]
    records=read(ROOT/'models/category_normal_context/sequence_diagnostic.json')['records']
    for record in records:
        i=positions[record['ID']];group=groups[raw.cc_num.iloc[i]];previous=group[times[group]<times[i]];previous=previous[np.argsort(times[previous],kind='stable')]
        expected={}
        for window,count,name in [(86400,10,'full'),(21600,10,'short'),(172800,10,'long'),(86400,5,'five')]:
            prior=previous[-count:];prior=prior[times[prior]>=times[i]-window];expected[name]=literal(prior,i)
        row=[expected['full'][2],*expected['short'][:2],*expected['long'][:2],*expected['five'][:2],expected['full'][3]]
        np.testing.assert_allclose(values[i],row,rtol=1e-6,atol=1e-6,equal_nan=True)
    # Synthetic equal-second, 24h,48h, last-N boundaries verified against literals.
    toy_t=np.array([0,0,1,10,20,30,40,50,60,70,80,90,86401,172802])
    toy_p=np.linspace(.1,.9,len(toy_t));toy_th=np.full(len(toy_t),.5)
    for window,count in [(21600,10),(86400,5),(86400,10),(172800,10)]:
        actual=aggregate(toy_t,toy_p,toy_th,window,count)
        for i in range(len(toy_t)):
            prior=np.flatnonzero(toy_t<toy_t[i])[-count:];prior=prior[toy_t[prior]>=toy_t[i]-window]
            flagged=prior[toy_p[prior]>=.5]
            expected=[max([np.log1p(toy_p[j]/.5) for j in prior],default=np.nan),min([np.log1p(toy_t[i]-toy_t[j]) for j in flagged],default=np.nan),np.log1p(toy_t[flagged].max()-toy_t[flagged].min()) if len(flagged) else np.nan,max([np.log1p(toy_p[j]/.5)*2**(-(toy_t[i]-toy_t[j])/21600.) for j in prior],default=np.nan)]
            np.testing.assert_allclose(actual[i],expected,rtol=1e-6,atol=1e-6,equal_nan=True)
    paths += [Path(__file__),HERE/'protocol.json',HERE/'features.npy',SOURCE/'features.npy',BASE/'selected_model.json',BASE/'qa/post_run_audit.json',ROOT/'models/category_normal_context/run_experiment.py',ROOT/'fraudTrain.csv']
    paths += [Path(p['columns'][name]['path']) for name in p['features']]
    paths += [ROOT/'models/block_feature_selection/columns'/f'{name}.npy' for name in ['ID','y','fold']]
    for k in range(1,6):paths += [BASE/'runs'/f'lambda5_{k}'/name for name in ['result.json','scores.npz','schema.json','native.json']]
    for name in p['branches']:
        for k in range(1,6):(HERE/'runs'/f'{name}_{k}').mkdir(exist_ok=True)
    write(HERE/'manifest.json',dict(hashes={str(path.relative_to(ROOT)):sha(path) for path in paths}))
    write(HERE/'qa/preflight.json',dict(all_passed=True,baseline_sequence_bitwise_exact=True,independent_history_records=60,synthetic_boundary_rows=56,new_fits=30,reused_baseline=5))

def check():
    for path,digest in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==digest,path

def features_for(p,name):return p['features']+[field['name'] for field in p['branches'][name]]

def validate(name,k):
    p=read(HERE/'protocol.json');meta=engine.metadata();folder=HERE/'runs'/f'{name}_{k}';r=read(folder/'result.json')
    for filename,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/filename)==r[key]
    assert r['parameters']==engine.parameters(p,'xgboost',p['config']) and r['fit_n']==int((meta['fold']<k).sum())
    assert read(folder/'schema.json')['features']==features_for(p,name)
    native=read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
    for key in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:
        assert np.isclose(float(tree[key]),float(r['parameters'][key]),rtol=1e-6)
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800
    assert int(native['generic_param']['seed'])==7406 and int(native['generic_param']['nthread'])==4
    assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],meta['ID'][meta['fold']==k]);assert np.isfinite(a['score']).all() and np.all((a['score']>=0)&(a['score']<=1))
    return a['score']

def fit(name,k):
    folder=HERE/'runs'/f'{name}_{k}'
    if (folder/'result.json').exists():validate(name,k);return name,k,'reused'
    p=read(HERE/'protocol.json');meta=engine.metadata()
    frame=pd.DataFrame({field:np.load(p['columns'][field]['path'],mmap_mode='r') for field in p['features']},copy=False)
    baseline=np.load(SOURCE/'features.npy',mmap_mode='r');values=np.load(HERE/'features.npy',mmap_mode='r')
    for field in p['branches'][name]:frame[field['name']]=baseline[:,field['base_column']] if 'base_column' in field else values[:,field['column']]
    mask=meta['fold']<k;target=meta['fold']==k;features=features_for(p,name)
    schema=engine.schema_for(frame.loc[mask],features,p['categorical_features']);model=engine.make_model(p,'xgboost',p['config'],features)
    start=time.perf_counter();model.fit(engine.transform(frame.loc[mask],schema,'xgboost'),meta['y'][mask]);seconds=time.perf_counter()-start
    probability=model.predict_proba(engine.transform(frame.loc[target],schema,'xgboost'))[:,1].astype('float64')
    np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target],score=probability);write(folder/'schema.json',schema);write(folder/'native.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(name=name,k=k,fit_n=int(mask.sum()),fit_seconds=seconds,parameters=engine.parameters(p,'xgboost',p['config']),score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native.json')))
    validate(name,k);return name,k,'trained'

def summarize():
    check();p=read(HERE/'protocol.json');meta=engine.metadata();rows=[];decisions={}
    for name in ['baseline',*p['branches']]:
        probabilities={k:np.load(BASE/'runs'/f'lambda5_{k}'/'scores.npz')['score'] if name=='baseline' else validate(name,k) for k in range(1,6)}
        folds=[];flags=[]
        for k in [2,3,4,5]:
            mask=(meta['fold']>=1)&(meta['fold']<k);cy=meta['y'][mask];cal=np.concatenate([probabilities[j] for j in range(1,k)])
            choice=engine.select_threshold(cy,cal);unique,inverse=np.unique(cal,return_inverse=True);gains=np.bincount(inverse,weights=np.where(cy==1,150,-5),minlength=len(unique))
            assert choice['threshold_window_utility']==-100*int(cy.sum())+max(0,int(np.cumsum(gains[::-1]).max()))
            y=meta['y'][meta['fold']==k];flag=probabilities[k]>=choice['threshold'];metrics=engine.evaluate(y,probabilities[k],choice['threshold'])
            assert int(np.where(y==1,np.where(flag,50,-100),np.where(flag,-5,0)).sum())==metrics['utility']
            folds.append(dict(k=k,choice=choice,metrics=metrics))
            if k>=3:flags.append(flag)
        primary={key:sum(f['metrics'][key] for f in folds if f['k']>=3) for key in ['TP','FP','FN','utility']}
        decisions[name]=np.concatenate(flags);rows.append(dict(name=name,primary=primary,gain=primary['utility']-261195,folds=folds))
    assert rows[0]['primary']['utility']==261195
    for row in rows:row['period_gains']=[f['metrics']['utility']-b['metrics']['utility'] for f,b in zip(row['folds'][1:],rows[0]['folds'][1:])]
    write(HERE/'results.json',rows);winner=max(rows,key=lambda row:row['primary']['utility'])
    write(HERE/'selected_model.json',dict(research_winner=winner['name'],score=winner['primary']['utility'],gain=winner['gain'],gain_vs_original30=winner['primary']['utility']-260755,production_adoption=False))
    y=meta['y'][meta['fold']>=3];old=decisions['baseline'];current=decisions[winner['name']]
    shifts=dict(fraud_recovered=int(np.sum((y==1)&~old&current)),new_fraud_misses=int(np.sum((y==1)&old&~current)),false_alarms_removed=int(np.sum((y==0)&old&~current)),new_false_alarms=int(np.sum((y==0)&~old&current)))
    assert 150*(shifts['fraud_recovered']-shifts['new_fraud_misses'])+5*(shifts['false_alarms_removed']-shifts['new_false_alarms'])==winner['gain']
    write(HERE/'winner_error_changes.json',shifts)
    lines=['# 风险序列时间尺度、衰减和持续性','', '|方案|score|相对基线|逐期增量|FP|FN|2024Q3|','|---|---:|---:|---|---:|---:|---:|']
    for row in rows:
        v=row['primary'];lines.append(f"|{row['name']}|{v['utility']}|{row['gain']:+d}|{row['period_gains']}|{v['FP']}|{v['FN']}|{row['folds'][0]['metrics']['utility']}|")
    lines+=['','原基线为32项/L2=5、最近10笔/24小时的最大风险强度与异常距今时间。short6h、long48h只改时间窗，last5只改笔数，decay6h将最大强度改为6小时半衰期加权最大值并保留原异常距今时间。span在原32项上加入异常标记时间跨度，decay_span联合替换强度并加入跨度。','','第一阶段原XGB30历史打分冻结，第二阶段7406/depth5/800/LR.05/L2=5/child1/未加权、全行全列采样固定。各候选独立以前推历史概率选阈值。','','历史月份与假设已被反复使用，结果属于条件开发证据。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,new_fits=30,reused_baseline=5,threshold_curves=28,baseline_exact=True,source_hashes=True,winner=winner['name'],gain=winner['gain']))
    print('COMPLETE',json.dumps([{key:r[key] for key in ['name','primary','gain','period_gains']} for r in rows]),flush=True)

def main():
    prepare();check();lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        p=read(HERE/'protocol.json')
        with ProcessPoolExecutor(max_workers=5) as pool:
            futures=[pool.submit(fit,name,k) for name in p['branches'] for k in range(1,6)]
            for future in as_completed(futures):print('FIT_COMPLETE',*future.result(),flush=True)
        summarize()
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
