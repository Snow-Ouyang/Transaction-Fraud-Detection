"""Six fixed second-stage parameter directions with frozen joint32 inputs."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util, os, time, json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'models/sequence_strength_recency'
spec=importlib.util.spec_from_file_location('sequence_parameter_core',ROOT/'models/category_normal_context/run_experiment.py')
engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
read=engine.read;write=engine.write;sha=engine.sha

def prepare():
    HERE.mkdir(exist_ok=True)
    for name in ['runs','qa']:(HERE/name).mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():check();return
    assert read(SOURCE/'qa/post_run_audit.json')['all_passed']
    original=read(SOURCE/'protocol.json')
    p={key:original[key] for key in ['seed','categorical_features','xgboost_fixed','catboost_fixed','columns','features','config']}
    p['sequence_names']=['prior_max_log_score_ratio10_24h','prior_flag_log_age10_24h']
    patches={'depth4':{'max_depth':4},'depth6':{'max_depth':6},'lambda5':{'reg_lambda':5},'lambda20':{'reg_lambda':20},'slower1200':{'n_estimators':1200,'learning_rate':.05*800/1200},'weight2':{'scale_pos_weight':2}}
    p['configs']={name:{**p['config'],**patch,'id':name} for name,patch in patches.items()}
    p.update(new_fits=30,reused_fits=5,workers=5,threads=4,
        baseline_score=261020,primary_outer=[3,4,5],stress_outer=[2],
        design='Six independent one-direction parameter changes on frozen joint32. First-stage originalXGB30 probabilities and historical thresholds unchanged. Each second-stage config selects its own earlier-only thresholds.',
        selection='pooled official score on2024Q4/2025Q1/2025Q2 including baseline; no auxiliary veto',
        limitation='Repeated local development, no independent holdout or public result. Six directions are finite, no automatic combinations or grid expansion.')
    write(HERE/'protocol.json',p)
    paths=[Path(__file__),HERE/'protocol.json',ROOT/'models/category_normal_context/run_experiment.py',SOURCE/'features.npy',SOURCE/'protocol.json',SOURCE/'qa/post_run_audit.json']
    paths += [Path(p['columns'][name]['path']) for name in p['features']]
    paths += [ROOT/'models/block_feature_selection/columns'/f'{name}.npy' for name in ['ID','y','fold']]
    for k in range(1,6):paths += [SOURCE/'runs'/f'joint_{k}'/name for name in ['result.json','scores.npz','schema.json','native.json']]
    for name in patches:
        for k in range(1,6):(HERE/'runs'/f'{name}_{k}').mkdir(exist_ok=True)
    write(HERE/'manifest.json',dict(hashes={str(path.relative_to(ROOT)):sha(path) for path in paths}))
    write(HERE/'qa/preflight.json',dict(all_passed=True,second_stage_only=True,inputs=32,new_fits=30,reused_baseline=5))

def check():
    for path,digest in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==digest,path

def frame_for(p):
    frame=pd.DataFrame({name:np.load(p['columns'][name]['path'],mmap_mode='r') for name in p['features']},copy=False)
    sequence=np.load(SOURCE/'features.npy',mmap_mode='r')
    for i,name in enumerate(p['sequence_names']):frame[name]=sequence[:,i]
    return frame

def validate(name,k):
    p=read(HERE/'protocol.json');config=p['configs'][name];meta=engine.metadata();folder=HERE/'runs'/f'{name}_{k}';r=read(folder/'result.json')
    for filename,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/filename)==r[key]
    assert r['parameters']==engine.parameters(p,'xgboost',config)
    assert r['fit_n']==int((meta['fold']<k).sum())
    schema=read(folder/'schema.json');assert schema['features']==p['features']+p['sequence_names']
    native=read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
    for key in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:
        assert np.isclose(float(tree[key]),float(r['parameters'][key]),rtol=1e-6)
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==config['n_estimators']
    assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==r['parameters']['scale_pos_weight']
    assert int(native['generic_param']['seed'])==7406 and int(native['generic_param']['nthread'])==4
    scores=np.load(folder/'scores.npz');np.testing.assert_array_equal(scores['ID'],meta['ID'][meta['fold']==k])
    assert np.isfinite(scores['score']).all() and np.all((scores['score']>=0)&(scores['score']<=1))
    return scores['score']

def fit(name,k):
    folder=HERE/'runs'/f'{name}_{k}'
    if (folder/'result.json').exists():validate(name,k);return name,k,'reused'
    p=read(HERE/'protocol.json');meta=engine.metadata();config=p['configs'][name];frame=frame_for(p)
    mask=meta['fold']<k;target=meta['fold']==k;features=list(frame.columns)
    schema=engine.schema_for(frame.loc[mask],features,p['categorical_features'])
    model=engine.make_model(p,'xgboost',config,features);start=time.perf_counter()
    model.fit(engine.transform(frame.loc[mask],schema,'xgboost'),meta['y'][mask]);seconds=time.perf_counter()-start
    probability=model.predict_proba(engine.transform(frame.loc[target],schema,'xgboost'))[:,1].astype('float64')
    np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target],score=probability)
    write(folder/'schema.json',schema);write(folder/'native.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(name=name,k=k,fit_n=int(mask.sum()),parameters=engine.parameters(p,'xgboost',config),fit_seconds=seconds,score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native.json')))
    validate(name,k);return name,k,'trained'

def summarize():
    check();p=read(HERE/'protocol.json');meta=engine.metadata();rows=[];decisions={}
    for name in ['baseline',*p['configs']]:
        probabilities={}
        for k in range(1,6):
            if name=='baseline':
                scores=np.load(SOURCE/'runs'/f'joint_{k}'/'scores.npz');np.testing.assert_array_equal(scores['ID'],meta['ID'][meta['fold']==k]);probabilities[k]=scores['score']
            else:probabilities[k]=validate(name,k)
        folds=[];flags=[]
        for k in [2,3,4,5]:
            mask=(meta['fold']>=1)&(meta['fold']<k);cy=meta['y'][mask];cal=np.concatenate([probabilities[j] for j in range(1,k)])
            choice=engine.select_threshold(cy,cal)
            unique,inverse=np.unique(cal,return_inverse=True);gains=np.bincount(inverse,weights=np.where(cy==1,150,-5),minlength=len(unique))
            assert choice['threshold_window_utility']==-100*int(cy.sum())+max(0,int(np.cumsum(gains[::-1]).max()))
            y=meta['y'][meta['fold']==k];flag=probabilities[k]>=choice['threshold']
            metric=engine.evaluate(y,probabilities[k],choice['threshold'])
            assert int(np.where(y==1,np.where(flag,50,-100),np.where(flag,-5,0)).sum())==metric['utility']
            folds.append(dict(k=k,choice=choice,metrics=metric))
            if k>=3:flags.append(flag)
        decisions[name]=np.concatenate(flags)
        primary={key:sum(f['metrics'][key] for f in folds if f['k']>=3) for key in ['TP','FP','FN','utility']}
        rows.append(dict(name=name,config=p['config'] if name=='baseline' else p['configs'][name],primary=primary,folds=folds,gain=primary['utility']-261020,gain_vs_original30=primary['utility']-260755))
    assert rows[0]['primary']['utility']==261020
    for row in rows:row['period_gains']=[f['metrics']['utility']-b['metrics']['utility'] for f,b in zip(row['folds'][1:],rows[0]['folds'][1:])]
    write(HERE/'results.json',rows)
    winner=max(rows,key=lambda row:row['primary']['utility'])
    write(HERE/'selected_model.json',dict(research_winner=winner['name'],config=winner['config'],score=winner['primary']['utility'],gain=winner['gain'],gain_vs_original30=winner['gain_vs_original30'],production_adoption=False))
    y=meta['y'][meta['fold']>=3];old=decisions['baseline'];current=decisions[winner['name']]
    shifts=dict(fraud_recovered=int(np.sum((y==1)&~old&current)),new_fraud_misses=int(np.sum((y==1)&old&~current)),false_alarms_removed=int(np.sum((y==0)&old&~current)),new_false_alarms=int(np.sum((y==0)&~old&current)))
    assert 150*(shifts['fraud_recovered']-shifts['new_fraud_misses'])+5*(shifts['false_alarms_removed']-shifts['new_false_alarms'])==winner['gain']
    write(HERE/'winner_error_changes.json',shifts)
    lines=['# 固定序列32项的第二阶段参数对照','', '|配置|score|相对基线|逐期增量|FP|FN|2024Q3|','|---|---:|---:|---|---:|---:|---:|']
    for row in rows:
        v=row['primary'];lines.append(f"|{row['name']}|{v['utility']}|{row['gain']:+d}|{row['period_gains']}|{v['FP']}|{v['FN']}|{row['folds'][0]['metrics']['utility']}|")
    lines += ['', '固定30项原始输入和2项序列输入。第一阶段原XGB30打分与历史阈值保持冻结，六方向只修改第二阶段模型。每个候选独立使用此前季度概率重新选择比赛score阈值。', '', 'slower1200使用1200树、学习率0.03333333333333333。weight2只设置正类权重2，阈值优化和评价使用原比赛成本。', '', '本轮30新增拟合，复用5基线概率。历史月份被反复用于研发，结果为本地开发证据。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,new_fits=30,reused_fits=5,independent_threshold_curves=28,baseline_exact=True,source_hashes=True,winner=winner['name'],gain=winner['gain']))
    print('COMPLETE',json.dumps([{key:r[key] for key in ['name','primary','gain','period_gains']} for r in rows]),flush=True)

def main():
    prepare();check();lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        p=read(HERE/'protocol.json')
        with ProcessPoolExecutor(max_workers=5) as pool:
            futures=[pool.submit(fit,name,k) for name in p['configs'] for k in range(1,6)]
            for future in as_completed(futures):print('FIT_COMPLETE',*future.result(),flush=True)
        summarize()
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
