"""Frozen XGB34 single removals, five expanding-prefix fits per candidate."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,gc,importlib.util,json,os,time,traceback
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('frozen_xgb34_policy_engine',ROOT/'models/xgb34_training_search/run_search.py')
engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
read=engine.read;write=engine.write_json;sha=engine.sha256
P=None

def initialize():
    global P
    P=read(HERE/'protocol.json');engine.initialize()

def check():
    for path,h in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==h,path

def prepare():
    HERE.mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():check();return
    engine.check();engine.initialize()
    source=engine.HERE;assert read(source/'qa/completion.json')['all_passed']
    original=read(source/'protocol.json');selected=read(source/'selected_model.json')['model']
    assert selected['policy']=='forward_oof' and selected['pooled']['utility']==255225
    config=selected['config'];assert config==dict(id='lr05_n800',max_depth=5,n_estimators=800,reg_lambda=10,min_child_weight=1,learning_rate=.05)
    lock=read(source/'parameter_lock.json');baseline_jobs=[j for j in lock['jobs'] if j['config']==config]
    baseline=engine.policy_result(config,'forward_oof',baseline_jobs,lock['aliases'][config['id']])
    assert baseline['folds']==selected['folds'] and baseline['pooled']==selected['pooled']
    features=original['features'];assert len(features)==34 and len(set(features))==34
    jobs=[];candidates=[]
    for i,column in enumerate(features):
        cid=f'drop{i:02d}';kept=[c for c in features if c!=column];candidate_jobs=[];aliases={}
        assert len(kept)==33
        for k in range(1,6):
            split=dict(kind='prefix',k=k);fit,score=engine.masks(split)
            assert (engine.META['fold'][fit]<k).all() and (engine.META['fold'][score]==k).all() and not (fit&score).any()
            job=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=column,features=kept,config=config,spec=split,split_sha256=engine.split_key(split))
            candidate_jobs.append(job);aliases[json.dumps(split,sort_keys=True)]=job['run_id']
            folder=HERE/'runs'/job['run_id'];folder.mkdir(exist_ok=True);probe=folder/'.probe';probe.write_text('ok');probe.unlink()
        jobs+=candidate_jobs;candidates.append(dict(id=cid,removed=column,features=kept,jobs=candidate_jobs,aliases=aliases))
    p={k:original[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns']}
    p.update(features=features,config=config,baseline=baseline,candidates=candidates,jobs=jobs,workers=6,threads=4,
        policy='forward_oof',outer_blocks=[3,4,5],selection='Highest pooled official score on common future blocks, baseline included; no automatic combined deletion or additional stages.',
        calibration='For outer k, pool strictly expanding-prefix scores blocks1..k-1; score k with prefix k. Each candidate recalibrates its own thresholds using earlier labels only.',
        limits='Repeated feature/method selection on historically viewed months; not an untouched holdout. No official test or submission, no HPO, no weighting, no native weights.')
    write(HERE/'protocol.json',p)
    paths=[Path(__file__),source/'run_search.py',source/'protocol.json',source/'selected_model.json',source/'parameter_lock.json',source/'qa/completion.json',ROOT/'models/capacity_comparison/model_io.py',ROOT/'models/core_baseline/run_core.py']
    paths += [Path(original['columns'][c]['path']) for c in features]
    paths += [ROOT/'models/block_feature_selection/columns'/f'{c}.npy' for c in ['ID','y','fold']]
    for j in baseline_jobs:
        paths += [engine.folder_for(j)/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    write(HERE/'manifest.json',dict(hashes={x.relative_to(ROOT).as_posix():sha(x) for x in paths}))
    write(HERE/'qa/preflight.json',dict(all_passed=True,baseline_score_exact=255225,inputs=34,single_drop_inputs=33,candidates=34,new_fits=170,
        prior_only_calibration=True,exact_common_outer_IDs=True,fixed_parameters=True,source_baseline_fits_reused=5,all_output_directories_probed=True))

def validate(job):
    folder=HERE/'runs'/job['run_id'];record=read(folder/'result.json');assert record['job']==job
    fit,score=engine.masks(job['spec']);assert record['fit_n']==int(fit.sum()) and record['score_n']==int(score.sum())
    assert record['parameters']==engine.parameters(P,'xgboost',job['config'])
    for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json','native_sha256')]:assert sha(folder/name)==record[key]
    schema=read(folder/'schema.json');assert schema['features']==job['features'] and job['removed'] not in schema['features']
    a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],engine.META['ID'][score]);assert np.isfinite(a['score']).all() and ((a['score']>=0)&(a['score']<=1)).all()
    native=read(folder/'native_parameters.json')['learner'];tree=native['gradient_booster']['tree_train_param'];expected=record['parameters']
    for key in ['max_depth','reg_lambda','min_child_weight','learning_rate','subsample','colsample_bytree','reg_alpha','gamma']:assert np.isclose(float(tree[key]),float(expected[key]),rtol=1e-6),key
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800
    assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    assert int(native['generic_param']['seed'])==P['seed'] and int(native['generic_param']['nthread'])==4
    return pd.Series(a['score'],index=np.flatnonzero(score)),record

def fit_job(job):
    folder=HERE/'runs'/job['run_id']
    if (folder/'result.json').exists():validate(job);return job['run_id'],'reused'
    started=engine.stamp();tick=time.perf_counter();fit,score=engine.masks(job['spec'])
    frame=pd.DataFrame({c:np.load(P['columns'][c]['path'],mmap_mode='r') for c in job['features']},copy=False)
    f=frame.loc[fit];d=frame.loc[score];schema=engine.schema_for(f,job['features'],P['categorical_features'])
    x=engine.transform(f,schema,'xgboost');xd=engine.transform(d,schema,'xgboost');model=engine.make_model(P,'xgboost',job['config'],job['features'])
    start=time.perf_counter();model.fit(x,engine.META['y'][fit]);training=time.perf_counter()-start
    start=time.perf_counter();prob=model.predict_proba(xd)[:,1].astype('float64');inference=time.perf_counter()-start
    assert model.get_booster().num_boosted_rounds()==800 and model.get_booster().feature_names==job['features']
    np.savez_compressed(folder/'scores.npz',ID=engine.META['ID'][score],score=prob)
    write(folder/'schema.json',schema);write(folder/'native_parameters.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(job=job,parameters=engine.parameters(P,'xgboost',job['config']),fit_n=int(fit.sum()),score_n=int(score.sum()),
        score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native_parameters.json'),
        training_seconds=training,inference_seconds=inference,fold_wall_seconds=time.perf_counter()-tick,started_utc=started,ended_utc=engine.stamp()))
    validate(job);del model,frame,f,d,x,xd;gc.collect();return job['run_id'],'trained'

def progress(stage):write(HERE/'progress.json',dict(stage=stage,completed_fits=len(list((HERE/'runs').glob('*/result.json'))),total_fits=170,updated_utc=engine.stamp()))

def finish():
    check();rows=[];timings=[];original_validate=engine.validate
    engine.validate=validate
    try:
        for candidate in P['candidates']:
            row=engine.policy_result(P['config'],'forward_oof',candidate['jobs'],candidate['aliases'])
            row.update(removed=candidate['removed'],features=candidate['features'],candidate_id=candidate['id'],gain=row['pooled']['utility']-P['baseline']['pooled']['utility'],
                outer_score_gains=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(row['folds'],P['baseline']['folds'])])
            rows.append(row)
            for job in candidate['jobs']:
                _,r=validate(job);timings.append(dict(run_id=job['run_id'],removed=job['removed'],training_seconds=r['training_seconds'],inference_seconds=r['inference_seconds'],fold_wall_seconds=r['fold_wall_seconds']))
    finally:engine.validate=original_validate
    rows.sort(key=lambda r:(-r['pooled']['utility'],r['removed']))
    write(HERE/'results.json',rows);pd.DataFrame(timings).to_csv(HERE/'timings.csv',index=False)
    winner=rows[0] if rows[0]['gain']>0 else P['baseline']
    write(HERE/'selected_model.json',dict(model=winner,baseline_retained=rows[0]['gain']<=0,selection=P['selection'],no_new_public_score=True))
    lines=['# XGB34 固定参数单删结果','','基准255225；固定depth5/800树/LR.05/lambda10/child1、未加权，使用共同2024Q4/2025Q1/2025Q2，严格前推校准。各候选只删一列，不累加。','',
        '|删除变量|pooled score|增量|三个时间块增量|','|---|---:|---:|---|']
    for r in rows:lines.append(f"|{r['removed']}|{r['pooled']['utility']}|{r['gain']:+}|{r['outer_score_gains']}|")
    lines+=['','主排序为pooled官方score；逐块、误报漏报、AP/AUC等辅助指标见results.json。未作统计等价或显著性声明，不机械合并单删提分项。这些月份与特征经过反复选择，本轮也依其选择候选，仍非独立盲测。无新官方test预测或公开分数。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,candidates=34,new_fits=170,fixed_parameters_verified=True,all_probability_and_native_hashes_verified=True,common_outer_IDs_verified=True,threshold_labels_strictly_prior=True,no_official_test=True))
    progress('complete; all QA passed');ctx=read(HERE/'execution_context.json');ctx.update(status='complete; all QA passed',completed_utc=engine.stamp());write(HERE/'execution_context.json',ctx)
    note='\n\nXGB34 forward single-drop COMPLETE: 170 fits and QA passed. models/xgb34_forward_single_drop/FINDINGS.md and selected_model.json record local candidates; no automatic combined deletion, predictions or submission.\n'
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
        with path.open('a',encoding='utf-8') as f:f.write(note)
    print('ALL_COMPLETE; QA passed',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        prepare();initialize();check();pending=[]
        for job in P['jobs']:
            if (HERE/'runs'/job['run_id']/'result.json').exists():validate(job)
            else:pending.append(job)
        progress('running fixed-parameter single drops')
        with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
            for future in as_completed([pool.submit(fit_job,j) for j in pending]):
                print('FIT_COMPLETE',*future.result(),flush=True);progress('running fixed-parameter single drops')
        finish()
    except Exception:
        write(HERE/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True,time_utc=engine.stamp()));progress('failed; see failure.json');raise
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
