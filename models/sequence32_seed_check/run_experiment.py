"""Paired four-cell second-stage seed/row-sampling check, first stage frozen."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util, json, time, os
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'models/sequence_strength_recency'
spec=importlib.util.spec_from_file_location('paired_seed_core',ROOT/'models/category_normal_context/run_experiment.py')
engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
read=engine.read;write=engine.write;sha=engine.sha
CELLS={'f30_l10':(30,10),'f30_l5':(30,5),'f32_l10':(32,10),'f32_l5':(32,5)}

def prepare():
    HERE.mkdir(exist_ok=True)
    for name in ['runs','qa']:(HERE/name).mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():check();return
    assert read(ROOT/'models/sequence32_parameters/qa/post_run_audit.json')['all_passed']
    p=read(ROOT/'models/sequence32_parameters/protocol.json')
    p.update(cells=CELLS,seeds=[7407,7408],workers=5,first_stage='Original7406 XGB30 forward probabilities fixed',
        sentinel='seed7407, prefix3, f30_l10 and f32_l5, otherwise unchanged',
        adaptation='If BOTH sentinel probabilities bitwise equal originals, stop seed-only repetitions and use common subsample0.9/colsample1 for all four cells at both seeds; otherwise unchanged subsample1 for40 main fits',
        primary='All paired official-score increments by seed and period, interaction difference. No auxiliary veto or automatic production adoption.',
        new_fits_budget='2 sentinel +40 main maximum; identical checkpoint jobs reused',
        limitations='Repeated development; active row sampling is a changed training condition, not independent replicated performance of original public151190 pipeline.')
    write(HERE/'protocol.json',p)
    for seed in p['seeds']:
        for cell in CELLS:
            for k in range(1,6):(HERE/'runs'/f'main_s{seed}_{cell}_p{k}').mkdir(exist_ok=True)
    for cell in ['f30_l10','f32_l5']:(HERE/'runs'/f'sentinel_s7407_{cell}_p3').mkdir(exist_ok=True)
    paths=[Path(__file__),HERE/'protocol.json',SOURCE/'features.npy',SOURCE/'qa/post_run_audit.json',ROOT/'models/category_normal_context/run_experiment.py',ROOT/'models/sequence32_parameters/protocol.json']
    paths += [Path(p['columns'][name]['path']) for name in p['features']]
    paths += [ROOT/'models/block_feature_selection/columns'/f'{name}.npy' for name in ['ID','y','fold']]
    for folder in [ROOT/'models/xgb29_behavior_campaign/runs/r002_c025__prefix3',ROOT/'models/sequence32_parameters/runs/lambda5_3']:
        paths += [folder/name for name in ['result.json','scores.npz','schema.json']]
    write(HERE/'manifest.json',dict(hashes={str(path.relative_to(ROOT)):sha(path) for path in paths}))
    write(HERE/'qa/preflight.json',dict(all_passed=True,first_stage_frozen=True,sentinel_fits=2,main_fits_maximum=40,features_shared_no_cache_copy=True))

def check():
    for path,digest in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==digest,path

def job(stage,seed,cell,k,sampling):
    return dict(stage=stage,seed=seed,cell=cell,k=k,sampling=sampling,id=f'{stage}_s{seed}_{cell}_p{k}')

def params(j,p):
    local=dict(p,seed=j['seed']);config={**p['config'],'reg_lambda':CELLS[j['cell']][1],'subsample':j['sampling'],'colsample_bytree':1.0}
    return local,config

def validate(j):
    p=read(HERE/'protocol.json');meta=engine.metadata();folder=HERE/'runs'/j['id'];r=read(folder/'result.json')
    assert r['job']==j
    for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/name)==r[key]
    local,config=params(j,p);expected=engine.parameters(local,'xgboost',config);assert r['parameters']==expected
    assert r['fit_n']==int((meta['fold']<j['k']).sum())
    features=p['features']+(p['sequence_names'] if CELLS[j['cell']][0]==32 else [])
    assert read(folder/'schema.json')['features']==features
    native=read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
    for name in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:
        assert np.isclose(float(tree[name]),float(expected[name]),rtol=1e-6)
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800
    assert int(native['generic_param']['seed'])==j['seed'] and int(native['generic_param']['nthread'])==4
    assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    scores=np.load(folder/'scores.npz');np.testing.assert_array_equal(scores['ID'],meta['ID'][meta['fold']==j['k']])
    assert np.isfinite(scores['score']).all() and np.all((scores['score']>=0)&(scores['score']<=1))
    return scores['score']

def fit(j):
    folder=HERE/'runs'/j['id']
    if (folder/'result.json').exists():validate(j);return j['id'],'reused'
    p=read(HERE/'protocol.json');meta=engine.metadata();local,config=params(j,p)
    frame=pd.DataFrame({name:np.load(p['columns'][name]['path'],mmap_mode='r') for name in p['features']},copy=False)
    if CELLS[j['cell']][0]==32:
        sequence=np.load(SOURCE/'features.npy',mmap_mode='r')
        for i,name in enumerate(p['sequence_names']):frame[name]=sequence[:,i]
    features=list(frame.columns);mask=meta['fold']<j['k'];target=meta['fold']==j['k']
    schema=engine.schema_for(frame.loc[mask],features,p['categorical_features']);model=engine.make_model(local,'xgboost',config,features)
    start=time.perf_counter();model.fit(engine.transform(frame.loc[mask],schema,'xgboost'),meta['y'][mask]);seconds=time.perf_counter()-start
    probability=model.predict_proba(engine.transform(frame.loc[target],schema,'xgboost'))[:,1].astype('float64')
    np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target],score=probability)
    write(folder/'schema.json',schema);write(folder/'native.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(job=j,fit_n=int(mask.sum()),fit_seconds=seconds,parameters=engine.parameters(local,'xgboost',config),score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native.json')))
    validate(j);return j['id'],'trained'

def train(jobs):
    with ProcessPoolExecutor(max_workers=5) as pool:
        for future in as_completed([pool.submit(fit,j) for j in jobs]):print('FIT_COMPLETE',*future.result(),flush=True)

def sentinel():
    path=HERE/'qa/seed_effect.json'
    if path.exists():return read(path)['main_subsample']
    jobs=[job('sentinel',7407,cell,3,1.0) for cell in ['f30_l10','f32_l5']];train(jobs)
    folders={'f30_l10':ROOT/'models/xgb29_behavior_campaign/runs/r002_c025__prefix3','f32_l5':ROOT/'models/sequence32_parameters/runs/lambda5_3'}
    rows=[]
    for j in jobs:
        current=validate(j);old=np.load(folders[j['cell']]/'scores.npz')['score']
        rows.append(dict(cell=j['cell'],bitwise_equal=bool(np.array_equal(current,old)),maximum_difference=float(np.max(np.abs(current-old))),n=len(old)))
    same=all(row['bitwise_equal'] for row in rows);sampling=.9 if same else 1.0
    write(path,dict(rows=rows,main_subsample=sampling,interpretation='No observed seed effect in both representative unchanged fits; activate common90percent row sampling for paired stress' if same else 'Observed seed effect; retain original full-row training'))
    print('SEED_EFFECT',sampling,rows,flush=True)
    return sampling

def summarize(sampling):
    check();p=read(HERE/'protocol.json');meta=engine.metadata();rows=[]
    for seed in p['seeds']:
        for cell in CELLS:
            probabilities={k:validate(job('main',seed,cell,k,sampling)) for k in range(1,6)};folds=[]
            for k in [2,3,4,5]:
                mask=(meta['fold']>=1)&(meta['fold']<k);cy=meta['y'][mask];cal=np.concatenate([probabilities[j] for j in range(1,k)])
                choice=engine.select_threshold(cy,cal)
                unique,inverse=np.unique(cal,return_inverse=True);gains=np.bincount(inverse,weights=np.where(cy==1,150,-5),minlength=len(unique))
                assert choice['threshold_window_utility']==-100*int(cy.sum())+max(0,int(np.cumsum(gains[::-1]).max()))
                y=meta['y'][meta['fold']==k];d=probabilities[k]>=choice['threshold'];metrics=engine.evaluate(y,probabilities[k],choice['threshold'])
                assert int(np.where(y==1,np.where(d,50,-100),np.where(d,-5,0)).sum())==metrics['utility']
                folds.append(dict(k=k,choice=choice,metrics=metrics))
            primary={key:sum(f['metrics'][key] for f in folds if f['k']>=3) for key in ['TP','FP','FN','utility']}
            rows.append(dict(seed=seed,cell=cell,subsample=sampling,primary=primary,folds=folds))
    contrasts=[]
    for seed in p['seeds']:
        selected={row['cell']:row for row in rows if row['seed']==seed};score={key:row['primary']['utility'] for key,row in selected.items()}
        contrasts.append(dict(seed=seed,sequence_gain_l10=score['f32_l10']-score['f30_l10'],sequence_gain_l5=score['f32_l5']-score['f30_l5'],l2_gain_f30=score['f30_l5']-score['f30_l10'],l2_gain_f32=score['f32_l5']-score['f32_l10'],interaction=(score['f32_l5']-score['f32_l10'])-(score['f30_l5']-score['f30_l10']),full_pipeline_gain=score['f32_l5']-score['f30_l10']))
    differences=[]
    for cell in CELLS:
        for k in range(1,6):
            a=validate(job('main',p['seeds'][0],cell,k,sampling));b=validate(job('main',p['seeds'][1],cell,k,sampling))
            differences.append(dict(cell=cell,k=k,bitwise_equal=bool(np.array_equal(a,b)),maximum_difference=float(np.max(np.abs(a-b)))))
    write(HERE/'results.json',dict(rows=rows,contrasts=contrasts,main_subsample=sampling,seed_probability_differences=differences))
    lines=['# 序列×L2的种子与行采样成对检查','',f'先执行2个原参数种子预检，随后主实验统一subsample={sampling}、colsample=1。第一阶段7406模型的历史打分保持冻结。','', '|种子|输入/L2|score|FP|FN|','|---:|---|---:|---:|---:|']
    for row in rows:
        v=row['primary'];lines.append(f"|{row['seed']}|{row['cell']}|{v['utility']}|{v['FP']}|{v['FN']}|")
    lines+=['','|种子|序列增量L2=10|序列增量L2=5|降低L2增量30项|降低L2增量32项|条件作用差异|完整方案增量|','|---:|---:|---:|---:|---:|---:|---:|']
    for c in contrasts:lines.append('|'+ '|'.join(str(c[key]) for key in ['seed','sequence_gain_l10','sequence_gain_l5','l2_gain_f30','l2_gain_f32','interaction','full_pipeline_gain'])+'|')
    lines+=['','各候选独立用更早前推概率选阈值，共同后期为2024Q4/2025Q1/2025Q2，2024Q3压力结果另见results.json。','',p['limitations'],'','当前公开最佳151190仍为原始全行采样的32项/L2=5方案。主实验如启用90%行采样，则结论对应这个共同训练扰动条件；没有给原方案增加独立重复验证次数。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,sentinel_fits=2,main_fits=40,main_subsample=sampling,source_hashes=True,independent_threshold_curves=32,first_stage_frozen=True))
    print('COMPLETE',contrasts,flush=True)

def main():
    prepare();check();lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        sampling=sentinel();p=read(HERE/'protocol.json')
        jobs=[job('main',seed,cell,k,sampling) for seed in p['seeds'] for cell in CELLS for k in range(1,6)]
        # If original training is stochastic, reuse exact matching sentinel jobs.
        if sampling==1.0:
            for cell in ['f30_l10','f32_l5']:
                original=HERE/'runs'/job('sentinel',7407,cell,3,1.0)['id'];target=HERE/'runs'/job('main',7407,cell,3,1.0)['id']
                if not (target/'result.json').exists():
                    import shutil
                    for name in ['scores.npz','schema.json','native.json']:shutil.copy2(original/name,target/name)
                    r=read(original/'result.json');r['job']=job('main',7407,cell,3,1.0);write(target/'result.json',r)
        train(jobs);summarize(sampling)
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
