"""Finite tests of own historical-risk use; no target-label calibration."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util, json, os, time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sp=importlib.util.spec_from_file_location('stage2_risk_core',ROOT/'models/category_normal_context/run_experiment.py')
e=importlib.util.module_from_spec(sp);sp.loader.exec_module(e)
read=e.read;write=e.write;sha=e.sha
RISK=ROOT/'models/sequence_strength_recency/features.npy'
BASE=ROOT/'models/sequence32_parameters/runs'

def source(k):return ROOT/'models/xgb29_behavior_campaign/runs'/f'r002_c025__prefix{k}'

def prepare():
    if (HERE/'manifest.json').exists():check();return
    for n in ['runs','qa']:(HERE/n).mkdir(exist_ok=True)
    old=read(ROOT/'models/sequence32_parameters/protocol.json')
    p={k:old[k] for k in ['seed','categorical_features','xgboost_fixed','catboost_fixed','columns','features','sequence_names']}
    config=read(ROOT/'models/sequence32_parameters/selected_model.json')['config']
    strength,age=p['sequence_names']
    p['configs']={'monotone_strength':{**config,'monotone_constraints':{strength:1}},'monotone_both':{**config,'monotone_constraints':{strength:1,age:-1}},'current_score':config}
    p.update(config=config,workers=5,new_fits=18,candidate_fits=15,diagnostic_replays=3,primary_outer=[3,4,5],stress_outer=[2],baseline_score=261195,
        selection='Highest pooled official score on fixed folds3/4/5 including baseline; diagnostics do not veto ranking.',
        design='Frozen full-history own XGB30 teacher and last10/24h history. Only stage2 monotone constraints or one current-teacher-score feature changes. No combinations or grid expansion.',
        current_feature='current_teacher_logit: clip first-stage expanding-prefix probability to[1e-6,1-1e-6], then logit; fold0 unavailable. No current-label or future fit.',
        calibration='Each candidate uses only its own earlier forward probabilities and labels.',
        interpretation='Misses with historical flags do not establish ignored signals. SHAP and missing-risk interventions are model diagnostics, not causal effects; monotone models are hypotheses, not a known correct rule.',
        limitations='Adaptive development. Historical models generated same-quarter event scores using only earlier-quarter labels; no public/test/holdout claim.')
    meta=e.metadata();cur=np.full(len(meta['ID']),np.nan,dtype='float32')
    paths=[Path(__file__),HERE/'protocol.json',RISK,ROOT/'fraudTrain.csv',ROOT/'models/category_normal_context/run_experiment.py',ROOT/'models/capacity_comparison/model_io.py',ROOT/'models/core_baseline/run_core.py']
    for k in range(1,6):
        folder=source(k);r=read(folder/'result.json');assert sha(folder/'scores.npz')==r['score_sha256']
        z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][meta['fold']==k])
        prob=np.clip(z['score'],1e-6,1-1e-6);cur[meta['fold']==k]=np.log(prob/(1-prob)).astype('float32')
        paths += [folder/'scores.npz',folder/'result.json']
        paths += [BASE/f'lambda5_{k}'/n for n in ['scores.npz','schema.json','native.json','result.json']]
    assert np.isnan(cur[meta['fold']==0]).all() and np.isfinite(cur[meta['fold']>=1]).all()
    np.save(HERE/'current_teacher_logit.npy',cur)
    write(HERE/'protocol.json',p)
    paths += [HERE/'current_teacher_logit.npy',ROOT/'models/sequence32_parameters/results.json',ROOT/'models/teacher_window_sensitivity/residual_diagnostic.json']
    paths += [Path(p['columns'][n]['path']) for n in p['features']]
    paths += [ROOT/'models/block_feature_selection/columns'/f'{n}.npy' for n in ['ID','y','fold']]
    for name in [*p['configs'],'diagnostic']:
        for k in ([3,4,5] if name=='diagnostic' else range(1,6)):(HERE/'runs'/f'{name}_{k}').mkdir(exist_ok=True)
    write(HERE/'manifest.json',dict(hashes={str(x.relative_to(ROOT)):sha(x) for x in paths}))
    write(HERE/'qa/preflight.json',dict(all_passed=True,new_fits=18,current_score_strictly_forward=True,baseline_stage2_lambda=5))

def check():
    for path,d in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==d,path

def frame_for(p,name):
    f=pd.DataFrame({n:np.load(p['columns'][n]['path'],mmap_mode='r') for n in p['features']},copy=False)
    seq=np.load(RISK,mmap_mode='r')
    for i,n in enumerate(p['sequence_names']):f[n]=seq[:,i]
    if name=='current_score':f['current_teacher_logit']=np.load(HERE/'current_teacher_logit.npy',mmap_mode='r')
    return f

def validate(name,k):
    p=read(HERE/'protocol.json');meta=e.metadata();folder=HERE/'runs'/f'{name}_{k}';r=read(folder/'result.json')
    for fn,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/fn)==r[key]
    assert r['fit_n']==int((meta['fold']<k).sum()) and r['parameters']==e.parameters(p,'xgboost',p['configs'][name])
    features=p['features']+p['sequence_names']+(['current_teacher_logit'] if name=='current_score' else [])
    assert read(folder/'schema.json')['features']==features
    native=read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
    for key in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:assert np.isclose(float(tree[key]),float(r['parameters'][key]),rtol=1e-6)
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800
    assert int(native['generic_param']['seed'])==7406 and int(native['generic_param']['nthread'])==4
    assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    actual=[int(v.strip()) for v in tree['monotone_constraints'].strip('()').split(',') if v.strip()]
    constraints=p['configs'][name].get('monotone_constraints',{})
    assert actual==[constraints.get(n,0) for n in features] if constraints else not actual or not any(actual)
    z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][meta['fold']==k])
    assert np.isfinite(z['score']).all() and ((z['score']>=0)&(z['score']<=1)).all()
    return z['score']

def fit(name,k):
    folder=HERE/'runs'/f'{name}_{k}'
    if (folder/'result.json').exists():
        if name!='diagnostic':validate(name,k)
        return name,k,'reused'
    p=read(HERE/'protocol.json');meta=e.metadata();frame=frame_for(p,name);features=list(frame.columns)
    mask=meta['fold']<k;target=meta['fold']==k;config=p['config'] if name=='diagnostic' else p['configs'][name]
    schema=e.schema_for(frame.loc[mask],features,p['categorical_features']);model=e.make_model(p,'xgboost',config,features)
    xfit=e.transform(frame.loc[mask],schema,'xgboost');xt=e.transform(frame.loc[target],schema,'xgboost')
    start=time.perf_counter();model.fit(xfit,meta['y'][mask]);seconds=time.perf_counter()-start
    score=model.predict_proba(xt)[:,1].astype('float64')
    if name=='diagnostic':
        original=np.load(BASE/f'lambda5_{k}'/'scores.npz');np.testing.assert_array_equal(original['ID'],meta['ID'][target]);np.testing.assert_array_equal(score,original['score'])
        diagnose(model,xt,k,score,meta,p,folder)
    else:
        # Check monotonicity at fixed other inputs on arbitrary target controls.
        tests={}
        for col,direction in config.get('monotone_constraints',{}).items():
            small=xt.iloc[np.linspace(0,len(xt)-1,128,dtype=int)].copy();pred=[]
            for value in ([0.,1.,2.,4.] if direction==1 else [0.,4.,8.,12.]):
                small[col]=value;pred.append(model.predict_proba(small)[:,1])
            assert (direction*np.diff(np.array(pred),axis=0)>=-1e-7).all();tests[col]=dict(direction=direction,rows=128,grid=4)
        write(folder/'behavior_checks.json',tests)
    np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target],score=score)
    write(folder/'schema.json',schema);write(folder/'native.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(name=name,k=k,fit_n=int(mask.sum()),fit_seconds=seconds,parameters=e.parameters(p,'xgboost',config),score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native.json')))
    if name!='diagnostic':validate(name,k)
    return name,k,'trained'

def diagnose(model,xt,k,score,meta,p,folder):
    from xgboost import DMatrix
    base=next(r for r in read(ROOT/'models/sequence32_parameters/results.json') if r['name']=='lambda5')
    t=next(f['choice']['threshold'] for f in base['folds'] if f['k']==k)
    y=meta['y'][meta['fold']==k];ids=meta['ID'][meta['fold']==k];flag=score>=t
    rng=np.random.default_rng(7406);groups={'FN':(y==1)&~flag,'TP':(y==1)&flag,'FP':(y==0)&flag,'TN':(y==0)&~flag};chosen=[];labels=[]
    for label,mask in groups.items():
        ix=np.flatnonzero(mask);ix=ix if label=='FN' else rng.choice(ix,min(20,len(ix)),replace=False)
        chosen.extend(ix.tolist());labels.extend([label]*len(ix))
    chosen=np.array(chosen);dm=DMatrix(xt.iloc[chosen],enable_categorical=True)
    contributions=model.get_booster().predict(dm,pred_contribs=True);margin=model.get_booster().predict(dm,output_margin=True)
    np.testing.assert_allclose(contributions.sum(axis=1),margin,rtol=1e-5,atol=3e-5)
    ablated=xt.copy();ablated[p['sequence_names']]=np.nan;without=model.predict_proba(ablated)[:,1]
    records=[]
    for j,ix in enumerate(chosen):
        part={n:float(contributions[j,c]) for c,n in enumerate(xt.columns)}
        records.append(dict(ID=int(ids[ix]),kind=labels[j],score=float(score[ix]),threshold=t,score_without_risk=float(without[ix]),risk_values={n:None if pd.isna(xt.iloc[ix][n]) else float(xt.iloc[ix][n]) for n in p['sequence_names']},risk_margin_contribution=sum(part[n] for n in p['sequence_names']),top_negative=sorted(part.items(),key=lambda x:x[1])[:5],risk_contributions={n:part[n] for n in p['sequence_names']},margin=float(margin[j]),bias=float(contributions[j,-1])))
    cohorts={}
    priorflag=xt[p['sequence_names'][1]].notna().to_numpy()
    for label,mask in [('prior_flag',priorflag),('no_prior_flag',~priorflag)]:
        cohorts[label]=dict(n=int(mask.sum()),fraud=int(y[mask].sum()),baseline_FN=int(((y==1)&~flag&mask).sum()),baseline_FP=int(((y==0)&flag&mask).sum()),force_flag_score=int(np.where(y[mask]==1,50,-5).sum()))
    write(folder/'diagnostic.json',dict(k=k,baseline_probability_exact=True,shap_sum_passed=True,threshold=t,baseline_metrics=e.evaluate(y,score,t),missing_risk_metrics=e.evaluate(y,without,t),cohorts=cohorts,records=records,limitation='SHAP explains fitted margin; replacing risk with missing is a distribution-shift sensitivity probe, not causal attribution. Labels only select diagnostic cases; no ID-specific feature or decision rule.'))

def choice(cy,cal):
    c=e.select_threshold(cy,cal);u,ix=np.unique(cal,return_inverse=True);g=np.bincount(ix,weights=np.where(cy==1,150,-5),minlength=len(u))
    assert c['threshold_window_utility']==-100*int(cy.sum())+max(0,int(np.cumsum(g[::-1]).max()))
    return c

def summarize():
    check();p=read(HERE/'protocol.json');meta=e.metadata();rows=[]
    month=np.load(ROOT/'models/xgb34_training_search/month.npy',mmap_mode='r');decisions={}
    for name in ['baseline',*p['configs']]:
        pr={k:np.load(BASE/f'lambda5_{k}'/'scores.npz')['score'] if name=='baseline' else validate(name,k) for k in range(1,6)}
        folds=[];flags=np.zeros(len(meta['ID']),dtype=bool)
        for k in range(2,6):
            mask=(meta['fold']>=1)&(meta['fold']<k);c=choice(meta['y'][mask],np.concatenate([pr[j] for j in range(1,k)]));target=meta['fold']==k
            flags[target]=pr[k]>=c['threshold'];folds.append(dict(k=k,choice=c,metrics=e.evaluate(meta['y'][target],pr[k],c['threshold'])))
        primary={key:sum(f['metrics'][key] for f in folds[1:]) for key in ['TP','FP','FN','utility']}
        cost=np.where(meta['y']==1,np.where(flags,50,-100),np.where(flags,-5,0));assert int(cost[meta['fold']>=3].sum())==primary['utility']
        rows.append(dict(name=name,primary=primary,gain=primary['utility']-261195,folds=folds,months={str(m):int(cost[month==m].sum()) for m in range(9,18)}));decisions[name]=flags
    assert rows[0]['primary']==dict(TP=5259,FP=151,FN=10,utility=261195)
    for r in rows:
        r['period_gains']=[f['metrics']['utility']-b['metrics']['utility'] for f,b in zip(r['folds'][1:],rows[0]['folds'][1:])]
        r['month_gains']={m:v-rows[0]['months'][m] for m,v in r['months'].items()}
        mask=meta['fold']>=3;y=meta['y'];a=decisions['baseline'];b=decisions[r['name']]
        change={key:int((mask&v).sum()) for key,v in [('fraud_recovered',(y==1)&~a&b),('new_misses',(y==1)&a&~b),('false_alarms_removed',(y==0)&a&~b),('new_false_alarms',(y==0)&~a&b)]}
        assert 150*(change['fraud_recovered']-change['new_misses'])+5*(change['false_alarms_removed']-change['new_false_alarms'])==r['gain'];r['error_changes']=change
    write(HERE/'results.json',rows);winner=max(rows,key=lambda r:r['primary']['utility'])
    write(HERE/'selected_model.json',dict(research_winner=winner['name'],score=winner['primary']['utility'],gain=winner['gain'],production_adoption=False,public_champion=151190))
    lines=['# 第二阶段风险使用对照','','原第一阶段、24h最近10笔定义、第二阶段depth5/800/LR.05/lambda5/seed7406均固定。monotone_strength仅限制强度正向；monotone_both增加异常年龄负向；current_score只加入当前第一阶段严格前推logit。每方案独立使用更早概率校准。','','|方案|本地score|增量|季度增量|FP|FN|早期Q3|','|---|---:|---:|---|---:|---:|---:|']
    for r in rows:
        v=r['primary'];lines.append(f"|{r['name']}|{v['utility']}|{r['gain']:+d}|{r['period_gains']}|{v['FP']}|{v['FN']}|{r['folds'][0]['metrics']['utility']}|")
    lines += ['',f"本地最高{winner['name']}，增量{winner['gain']:+d}。公开冠军仍151190。本轮15候选拟合+3基线诊断重建；未读取officialtest或生成新提交。",'', '诊断详见runs/diagnostic_{3,4,5}/diagnostic.json。SHAP不是因果证据；将风险改为缺失只检验已拟合模型的敏感性。monotone假设可能增加误报，不预设其正确。历史时期已反复研发，本地分数并非独立验证。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,new_fits=18,baseline_exact=True,threshold_curves=16,source_hashes=True))
    write(HERE/'progress.json',dict(status='complete',new_fits=18))
    print('COMPLETE',json.dumps([{k:r[k] for k in ['name','primary','gain','period_gains','month_gains']} for r in rows]),flush=True)

def main():
    prepare();check();lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        p=read(HERE/'protocol.json');jobs=[(n,k) for n in p['configs'] for k in range(1,6)]+[('diagnostic',k) for k in [3,4,5]];done=0
        with ProcessPoolExecutor(max_workers=5) as pool:
            futures=[pool.submit(fit,n,k) for n,k in jobs]
            for f in as_completed(futures):
                result=f.result();done+=1;write(HERE/'progress.json',dict(status='fitting',completed=done,total=18));print('FIT_COMPLETE',*result,flush=True)
        summarize()
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
