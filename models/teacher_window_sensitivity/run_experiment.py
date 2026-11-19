"""Frozen XGB32; first-stage labeled training horizon sensitivity."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util, json, os, time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('own_teacher_core',ROOT/'models/category_normal_context/run_experiment.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
read=e.read;write=e.write;sha=e.sha

def baseline(k):
    return ROOT/'models/xgb29_behavior_campaign/runs'/f'r002_c025__prefix{k}'

def prepare():
    if (HERE/'manifest.json').exists():check();return
    p0=read(ROOT/'models/sequence32_parameters/protocol.json')
    p={key:p0[key] for key in ['seed','categorical_features','xgboost_fixed','catboost_fixed','columns','features','sequence_names']}
    p['stage2']=read(ROOT/'models/sequence32_parameters/selected_model.json')['config']
    teacher=read(ROOT/'models/category_normal_context/protocol.json')['config']
    p['teachers']={f'recent{months}':teacher for months in [3,9,12]}
    p.update(new_teacher_fits=7,new_stage2_fits=7,reused_teacher_fits=8,reused_stage2_fits=8,workers=5,
        primary_outer=[3,4,5],stress_outer=[2],baseline_score=261195,
        selection='Highest pooled official score on folds3/4/5 including baseline; other diagnostics descriptive only.',
        design='Only first-stage labeled training horizon changes (3/9/12 months, existing6 months comparator). Fixed second-stage32 schema/config, refit per candidate. Each stage uses own earlier-only forward calibration.',
        history='Same cc_num, last10 strictly earlier events within24h; whole equal-second group excluded. Training window changes teacher label fit only, not raw feature histories.',
        limitations='Repeatedly inspected development periods, not independent validation. No official test, public score, uploads, model weights or automatic expansion.')
    write(HERE/'protocol.json',p)
    for name in ['qa','features','runs']:(HERE/name).mkdir(exist_ok=True)
    for name in p['teachers']:
        for stage in ['teacher','stage2']:
            for k in range(1,6):(HERE/'runs'/f'{stage}_{name}_{k}').mkdir(exist_ok=True)
    paths=[Path(__file__),HERE/'protocol.json',ROOT/'models/category_normal_context/run_experiment.py',ROOT/'fraudTrain.csv',ROOT/'models/xgb34_training_search/month.npy',ROOT/'models/sequence_strength_recency/features.npy']
    paths += [ROOT/'models/own_teacher_risk/results.json',ROOT/'models/own_teacher_risk/qa/independent_final_audit.json']
    paths += [Path(p['columns'][n]['path']) for n in p['features']]
    paths += [ROOT/'models/block_feature_selection/columns'/f'{n}.npy' for n in ['ID','y','fold']]
    for k in range(1,6):
        paths += [baseline(k)/n for n in ['scores.npz','result.json','schema.json','native_parameters.json']]
        paths += [ROOT/'models/sequence32_parameters/runs'/f'lambda5_{k}'/n for n in ['scores.npz','result.json','schema.json','native.json']]
    write(HERE/'manifest.json',dict(hashes={str(x.relative_to(ROOT)):sha(x) for x in paths}))
    write(HERE/'qa/preflight.json',dict(all_passed=True,new_fits=14,second_stage_lambda=5,teacher_baseline_lambda=10))

def check():
    for path,digest in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==digest,path

def fit_mask(stage,name,k,meta):
    mask=meta['fold']<k
    if stage=='teacher' and name.startswith('recent'):
        month=np.load(ROOT/'models/xgb34_training_search/month.npy',mmap_mode='r')
        mask=mask&(month>=max(0,3*k-int(name[6:])))
    return mask

def is_reused(stage,name,k):
    return 3*k<=int(name[6:])

def folder_for(stage,name,k):
    if is_reused(stage,name,k):
        return baseline(k) if stage=='teacher' else ROOT/'models/sequence32_parameters/runs'/f'lambda5_{k}'
    return HERE/'runs'/f'{stage}_{name}_{k}'

def validate(stage,name,k):
    p=read(HERE/'protocol.json');meta=e.metadata();folder=folder_for(stage,name,k);r=read(folder/'result.json')
    reused=is_reused(stage,name,k) and stage=='teacher'
    for fn,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json' if reused else 'native.json','native_sha256')]:assert sha(folder/fn)==r[key]
    config=p['teachers'][name] if stage=='teacher' else p['stage2']
    assert r['parameters']==e.parameters(p,'xgboost',config)
    assert r['fit_n']==int(fit_mask(stage,name,k,meta).sum())
    features=p['features']+([] if stage=='teacher' else p['sequence_names'])
    assert read(folder/'schema.json')['features']==features
    native=read(folder/('native_parameters.json' if reused else 'native.json'))['learner']
    tree=native['gradient_booster']['tree_train_param']
    for key in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:
        assert np.isclose(float(tree[key]),float(r['parameters'][key]),rtol=1e-6)
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800
    assert int(native['generic_param']['seed'])==7406
    assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][meta['fold']==k])
    assert np.isfinite(z['score']).all() and ((z['score']>=0)&(z['score']<=1)).all()
    return z['score']

def fit(stage,name,k):
    folder=folder_for(stage,name,k)
    if (folder/'result.json').exists():validate(stage,name,k);return stage,name,k,'reused'
    p=read(HERE/'protocol.json');meta=e.metadata()
    frame=pd.DataFrame({n:np.load(p['columns'][n]['path'],mmap_mode='r') for n in p['features']},copy=False)
    if stage=='stage2':
        seq=np.load(HERE/'features'/f'{name}.npy',mmap_mode='r')
        for i,n in enumerate(p['sequence_names']):frame[n]=seq[:,i]
    mask=fit_mask(stage,name,k,meta);target=meta['fold']==k;features=list(frame.columns)
    config=p['teachers'][name] if stage=='teacher' else p['stage2']
    schema=e.schema_for(frame.loc[mask],features,p['categorical_features'])
    model=e.make_model(p,'xgboost',config,features);start=time.perf_counter()
    model.fit(e.transform(frame.loc[mask],schema,'xgboost'),meta['y'][mask]);seconds=time.perf_counter()-start
    score=model.predict_proba(e.transform(frame.loc[target],schema,'xgboost'))[:,1].astype('float64')
    np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target],score=score)
    write(folder/'schema.json',schema);write(folder/'native.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(stage=stage,name=name,k=k,fit_n=int(mask.sum()),fit_seconds=seconds,parameters=e.parameters(p,'xgboost',config),score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native.json')))
    validate(stage,name,k);return stage,name,k,'trained'

def aggregate(times,prob,threshold):
    end=np.searchsorted(times,times,'left');start=np.maximum(np.searchsorted(times,times-86400,'left'),end-10)
    strength=np.full(len(times),np.nan);age=np.full(len(times),np.nan)
    for offset in range(1,11):
        prior=end-offset;cur=np.flatnonzero(prior>=start);prev=prior[cur]
        known=np.isfinite(prob[prev])&np.isfinite(threshold[prev]);cur=cur[known];prev=prev[known]
        strength[cur]=np.fmax(strength[cur],np.log1p(prob[prev]/threshold[prev]))
        flagged=prob[prev]>=threshold[prev];cur=cur[flagged];prev=prev[flagged]
        age[cur]=np.fmin(age[cur],np.log1p(times[cur]-times[prev]))
    return np.column_stack([strength,age]).astype('float32')

def threshold(cy,cal):
    choice=e.select_threshold(cy,cal)
    u,inv=np.unique(cal,return_inverse=True);g=np.bincount(inv,weights=np.where(cy==1,150,-5),minlength=len(u))
    assert choice['threshold_window_utility']==-100*int(cy.sum())+max(0,int(np.cumsum(g[::-1]).max()))
    return choice

def build_features():
    p=read(HERE/'protocol.json');meta=e.metadata()
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','unix_time','cc_num'],dtype={'cc_num':'string'}).set_index('ID').loc[meta['ID']].reset_index()
    times=raw.unix_time.to_numpy();groups=[np.asarray(ix)[np.argsort(times[ix],kind='stable')] for ix in raw.groupby('cc_num',sort=False).indices.values()]
    audit={}
    for name in ['baseline',*p['teachers']]:
        prob=np.full(len(raw),np.nan);th=np.full(len(raw),np.nan);choices={}
        for k in range(1,6):
            if name=='baseline':
                z=np.load(baseline(k)/'scores.npz');v=z['score'];np.testing.assert_array_equal(z['ID'],meta['ID'][meta['fold']==k])
            else:v=validate('teacher',name,k)
            prob[meta['fold']==k]=v
        for k in range(2,6):
            mask=(meta['fold']>=1)&(meta['fold']<k);choices[k]=threshold(meta['y'][mask],prob[mask]);th[meta['fold']==k]=choices[k]['threshold']
        values=np.full((len(raw),2),np.nan,dtype='float32');checks=0
        rng=np.random.default_rng(7406)
        for order in groups:
            values[order]=aggregate(times[order],prob[order],th[order])
            for idx in rng.choice(len(order),min(3,len(order)),replace=False):
                current=order[idx];prior=order[times[order]<times[current]][-10:];prior=prior[times[prior]>=times[current]-86400]
                prior=prior[np.isfinite(prob[prior])&np.isfinite(th[prior])]
                a=max([np.log1p(prob[i]/th[i]) for i in prior],default=np.nan)
                b=min([np.log1p(times[current]-times[i]) for i in prior if prob[i]>=th[i]],default=np.nan)
                np.testing.assert_allclose(values[current],[a,b],rtol=1e-6,atol=1e-6,equal_nan=True);checks+=1
        if name=='baseline':np.testing.assert_array_equal(values,np.load(ROOT/'models/sequence_strength_recency/features.npy'))
        else:
            horizon=int(name[6:]);known=meta['fold']<=horizon//3
            np.testing.assert_array_equal(values[known],np.load(ROOT/'models/sequence_strength_recency/features.npy',mmap_mode='r')[known])
            np.save(HERE/'features'/f'{name}.npy',values)
        audit[name]=dict(literal_histories=checks,thresholds=choices,baseline_exact=name=='baseline')
    ts=np.array([0,0,1,86401,86402]);v=aggregate(ts,np.array([.9,.1,.8,.7,.6]),np.full(5,.5))
    np.testing.assert_allclose(v[0],[np.nan,np.nan],equal_nan=True)
    np.testing.assert_allclose(v[2],[np.log1p(1.8),np.log1p(1)],rtol=1e-6)
    np.testing.assert_allclose(v[3],[np.log1p(1.6),np.log1p(86400)],rtol=1e-6)
    write(HERE/'qa/features.json',dict(all_passed=True,same_second_24h=True,candidates=audit,hashes={n:sha(HERE/'features'/f'{n}.npy') for n in p['teachers']}))

def summarize():
    check();p=read(HERE/'protocol.json');meta=e.metadata();month=np.load(ROOT/'models/xgb34_training_search/month.npy');rows=[];decisions={}
    category=np.load(p['columns']['category_history_count']['path'],mmap_mode='r')
    for name in ['baseline',*p['teachers']]:
        prob={k:np.load(ROOT/'models/sequence32_parameters/runs'/f'lambda5_{k}'/'scores.npz')['score'] if name=='baseline' else validate('stage2',name,k) for k in range(1,6)}
        folds=[];flagall=np.zeros(len(meta['ID']),dtype=bool)
        for k in range(2,6):
            mask=(meta['fold']>=1)&(meta['fold']<k);cal=np.concatenate([prob[j] for j in range(1,k)])
            choice=threshold(meta['y'][mask],cal);target=meta['fold']==k;flagall[target]=prob[k]>=choice['threshold']
            metrics=e.evaluate(meta['y'][target],prob[k],choice['threshold']);folds.append(dict(k=k,choice=choice,metrics=metrics))
        primary={key:sum(f['metrics'][key] for f in folds[1:]) for key in ['TP','FP','FN','utility']}
        loss=np.where(meta['y']==1,np.where(flagall,50,-100),np.where(flagall,-5,0));assert int(loss[meta['fold']>=3].sum())==primary['utility']
        months={str(m):int(loss[month==m].sum()) for m in range(9,18)}
        support={label:int(loss[(meta['fold']>=3)&mask].sum()) for label,mask in [('history_lt5',category<5),('history_ge5',category>=5)]}
        rows.append(dict(name=name,primary=primary,gain=primary['utility']-261195,folds=folds,months=months,category_support=support));decisions[name]=flagall
    prior=next(r for r in read(ROOT/'models/own_teacher_risk/results.json') if r['name']=='recent6')
    rows.append(prior)
    decisions['recent6']=np.zeros(len(meta['ID']),dtype=bool)
    for record in prior['folds']:
        k=record['k'];z=np.load(ROOT/'models/own_teacher_risk/runs'/f'stage2_recent6_{k}'/'scores.npz')
        np.testing.assert_array_equal(z['ID'],meta['ID'][meta['fold']==k])
        decisions['recent6'][meta['fold']==k]=z['score']>=record['choice']['threshold']
    assert rows[0]['primary']==dict(TP=5259,FP=151,FN=10,utility=261195)
    for row in rows:
        row['period_gains']=[f['metrics']['utility']-b['metrics']['utility'] for f,b in zip(row['folds'][1:],rows[0]['folds'][1:])]
        row['month_gains']={m:v-rows[0]['months'][m] for m,v in row['months'].items()}
        mask=meta['fold']>=3;y=meta['y'];a=decisions['baseline'];b=decisions[row['name']]
        changes={key:int((mask&cond).sum()) for key,cond in [('fraud_recovered',(y==1)&~a&b),('new_misses',(y==1)&a&~b),('false_alarms_removed',(y==0)&a&~b),('new_false_alarms',(y==0)&~a&b)]}
        assert 150*(changes['fraud_recovered']-changes['new_misses'])+5*(changes['false_alarms_removed']-changes['new_false_alarms'])==row['gain'];row['error_changes']=changes
    write(HERE/'results.json',rows);winner=max(rows,key=lambda r:r['primary']['utility'])
    write(HERE/'selected_model.json',dict(research_winner=winner['name'],score=winner['primary']['utility'],gain=winner['gain'],stage2=p['stage2'],public_champion=151190,production_adoption=False))
    lines=['# 第一阶段训练窗口敏感性对照','','第二阶段固定151190版本的32项结构和lambda5参数；仅更改自身XGBoost第一阶段。各候选独立前推校准。','', '|第一阶段|本地score|增量|Q4/Q1/Q2增量|FP|FN|早期Q3|','|---|---:|---:|---|---:|---:|---:|']
    for r in rows:
        v=r['primary'];lines.append(f"|{r['name']}|{v['utility']}|{r['gain']:+d}|{r['period_gains']}|{v['FP']}|{v['FN']}|{r['folds'][0]['metrics']['utility']}|")
    lines += ['',f"本地最高：{winner['name']}，增量{winner['gain']:+d}。公开最优仍为151190，未生成或提交新test预测。",'', '14次新增拟合（第一阶段7、第二阶段7），复用16次等价前缀。阶段二复用前对实际使用的风险输入逐值核对；不修改历史记录。', '', '每月分数、类别历史支持分组及错误切换见results.json；辅助诊断未成为额外选择门槛。历史时期反复用于研发，不能将本地增益解释为独立验证或公开增益。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,new_fits=14,baseline_exact=True,source_hashes=True,features_sha256=read(HERE/'qa/features.json')['hashes'],winner=winner['name']))
    write(HERE/'progress.json',dict(status='complete',new_fits=14))
    print('COMPLETE',json.dumps([{k:r[k] for k in ['name','primary','gain','period_gains','month_gains']} for r in rows]),flush=True)

def main():
    prepare();check();lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        p=read(HERE/'protocol.json');done=0
        for stage in ['teacher','stage2']:
            if stage=='stage2':build_features()
            with ProcessPoolExecutor(max_workers=5) as pool:
                fs=[pool.submit(fit,stage,n,k) for n in p['teachers'] for k in range(1,6)]
                for future in as_completed(fs):
                    result=future.result();done+=result[-1]=='trained';write(HERE/'progress.json',dict(status=stage,new_fits_completed=done));print('FIT_COMPLETE',*result,flush=True)
        summarize()
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
