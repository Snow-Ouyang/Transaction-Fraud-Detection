"""Thirteen fixed-input, forward-calibrated configurations; twelve new/60fits."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,importlib.util,json,os,sys,traceback
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=ROOT/'models/xgb29_behavior_campaign'
spec=importlib.util.spec_from_file_location('current30_retune_fit_engine',HERE/'fit_engine.py');core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core)
read=core.read;write=core.write;sha=core.sha
REUSED=read(SOURCE/'selected_model.json')['model'];REUSE_IDS={j['run_id'] for j in REUSED['jobs']};original_validate=core.validate

def validate(job):
    old=core.HERE
    try:
        if job['run_id'] in REUSE_IDS:core.HERE=SOURCE
        return original_validate(job)
    finally:core.HERE=old

core.validate=validate

def progress(stage):
    write(HERE/'progress.json',dict(stage=stage,completed_new_fits=len(list((HERE/'runs').glob('*/result.json'))),total_new_fits=60,candidates=13,updated_utc=core.engine.stamp()))

def prepare():
    for x in ['runs','qa']:(HERE/x).mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():core.check();return
    assert read(SOURCE/'qa/post_run_audit.json')['all_passed'] and len(REUSED['features'])==30 and REUSED['pooled']['utility']==260755
    p0=read(SOURCE/'protocol.json');core.P=p0;core.engine.initialize();old=core.engine.validate;core.engine.validate=validate
    try:
        actual=core.engine.policy_result(REUSED['config'],'forward_oof',REUSED['jobs'],REUSED['aliases'])
        assert actual['folds']==REUSED['folds'] and actual['pooled']==REUSED['pooled']
    finally:core.engine.validate=old
    baseline=dict(id='baseline',config=REUSED['config'],jobs=REUSED['jobs'],aliases=REUSED['aliases'],reused=True)
    configs=[]
    for depth in [4,5,6]:
        for l2 in [5,10,20]:
            if depth==5 and l2==10:continue
            configs.append(dict(**{k:v for k,v in REUSED['config'].items() if k not in ['id','max_depth','reg_lambda']},id=f'd{depth}_lambda{l2}',max_depth=depth,reg_lambda=l2))
    for ident,changes in [('n600_lr06',dict(n_estimators=600,learning_rate=.06)),('n1000_lr04',dict(n_estimators=1000,learning_rate=.04)),('child3',dict(min_child_weight=3)),('sample90',dict(subsample=.9,colsample_bytree=.9))]:
        configs.append({**REUSED['config'],**changes,'id':ident})
    assert len(configs)==12;candidates=[baseline];jobs=[]
    for i,cfg in enumerate(configs):
        cid=f'opt{i:02d}';js=[];aliases={}
        for k in range(1,6):
            split=dict(kind='prefix',k=k);j=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=None,features=REUSED['features'],config=cfg,spec=split,split_sha256=core.engine.split_key(split))
            js.append(j);aliases[json.dumps(split,sort_keys=True)]=j['run_id'];folder=HERE/'runs'/j['run_id'];folder.mkdir(exist_ok=True);probe=folder/'.probe';probe.write_text('ok');probe.unlink()
        jobs+=js;candidates.append(dict(id=cfg['id'],config=cfg,jobs=js,aliases=aliases,reused=False))
    p={k:p0[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns']}
    p.update(features=REUSED['features'],baseline=REUSED,candidates=candidates,jobs=jobs,workers=6,threads=4,selection='Pooled common-future official utility,baseline included;keep baseline on tie;no hidden auxiliary veto. Timing separately recorded.',
        evaluation='Fixed30 inputs. Original five expanding prefix fits; prior-only pooled calibration,outer2024Q4/2025Q1/2025Q2. No new feature/threshold-window/method/weight search.',
        motivation='Prior depth10-12 expansion did not improve;depth5 lightweight and lr05/800 won later forward screen. Local depth4-6/L2 neighborhood plus bounded tree-LR,child,sampling probes.',
        limitations='These development months/features/thresholds repeatedly selected;not independent holdout or website evidence. Reused baseline timings differ in machine load,not isolated speed benchmark.')
    write(HERE/'protocol.json',p);hashes=dict(read(SOURCE/'manifest.json')['hashes'])
    for target in SOURCE.glob('batch*'):
        if (target/'feature_manifest.json').exists():hashes.update(read(target/'feature_manifest.json')['hashes'])
    paths=[Path(__file__),HERE/'fit_engine.py',HERE/'protocol.json',HERE/'audit_completion.py',SOURCE/'selected_model.json',SOURCE/'qa/post_run_audit.json',ROOT/'models/xgb34_training_search/FINDINGS.md',ROOT/'models/block_lightweight_fine/FINDINGS.md']
    for j in REUSED['jobs']:paths += [SOURCE/'runs'/j['run_id']/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    hashes.update({x.relative_to(ROOT).as_posix():sha(x) for x in paths});write(HERE/'manifest.json',dict(hashes=hashes));core.check()
    write(HERE/'qa/preflight.json',dict(all_passed=True,inputs=30,candidates=13,new_fits=60,baseline5_fits_reused=True,baseline_exact_score=260755,baseline_folds_exact=True,fixed_features=True,prior_only_thresholds=True,no_official_test=True))

def evaluate_all():
    core.check();p=core.P;rows=[];timings=[];old=core.engine.validate;core.engine.validate=validate
    try:
        for candidate in p['candidates']:
            result=core.engine.policy_result(candidate['config'],'forward_oof',candidate['jobs'],candidate['aliases']);base=p['baseline']
            result.update(candidate_id=candidate['id'],features=p['features'],jobs=candidate['jobs'],aliases=candidate['aliases'],reused=candidate['reused'],gain=result['pooled']['utility']-base['pooled']['utility'],outer_score_gains=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(result['folds'],base['folds'])])
            times=[]
            for job in candidate['jobs']:
                _,r=validate(job);times.append(r['training_seconds']);timings.append(dict(candidate_id=candidate['id'],run_id=job['run_id'],reused=candidate['reused'],training_seconds=r['training_seconds'],inference_seconds=r['inference_seconds'],fold_wall_seconds=r['fold_wall_seconds']))
            result['mean_training_seconds']=sum(times)/len(times);result['total_training_seconds']=sum(times);rows.append(result)
    finally:core.engine.validate=old
    rows.sort(key=lambda r:(-r['pooled']['utility'],not r['reused'],r['candidate_id']))
    return rows,timings

def finish():
    rows,timings=evaluate_all();write(HERE/'results.json',rows);pd.DataFrame(timings).to_csv(HERE/'timings.csv',index=False)
    chosen=rows[0];write(HERE/'selected_model.json',dict(model=chosen,baseline_retained=chosen['reused'],baseline_score=260755,local_gain=chosen['gain'],no_new_public_score=True))
    pd.DataFrame([dict(rank=i+1,id=r['candidate_id'],score=r['pooled']['utility'],gain=r['gain'],period_gains=r['outer_score_gains'],mean_fit_seconds=r['mean_training_seconds'],**r['config']) for i,r in enumerate(rows)]).to_csv(HERE/'ranking.csv',index=False)
    lines=['# 当前30项小范围参数优化','','固定新30项与原前推验证；基线260755。13组含复用基线，新增60拟合。按pooled官方score排序，耗时为6进程×4线程负载下每折纯fit。','',
        '|排名|配置|score|增益|逐期增益|平均fit秒|','|---:|---|---:|---:|---|---:|']
    for i,r in enumerate(rows):lines.append(f"|{i+1}|{r['candidate_id']}|{r['pooled']['utility']}|{r['gain']:+}|{r['outer_score_gains']}|{r['mean_training_seconds']:.2f}|")
    lines += ['',f"最高已测配置：{chosen['config']}；score{chosen['pooled']['utility']}，增益{chosen['gain']:+}。",'', '既有基线耗时来自先前运行，负载不同，不能声称严格隔离加速比。无特征/权重/验证方法变更，未用官方test，未生成预测或上传。反复筛选本地分数不代表独立验证、网站或隐藏表现。原公开35项150005保持。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,candidates=13,new_fits=60,reused_fits=5,inputs=30,all_native_parameters_ID_probability_schema_hashes_verified=True,prior_only_thresholds=True,no_official_test=True))
    progress('complete; awaiting independent audit')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        prepare();core.initialize();core.check();pending=[]
        for job in core.P['jobs']:
            if (HERE/'runs'/job['run_id']/'result.json').exists():validate(job)
            else:pending.append(job)
        progress('running fixed30 parameter optimization')
        with ProcessPoolExecutor(max_workers=6,initializer=core.initialize) as pool:
            for future in as_completed([pool.submit(core.fit_job,j) for j in pending]):print('FIT_COMPLETE',*future.result(),flush=True);progress('running fixed30 parameter optimization')
        finish()
    except Exception:
        write(HERE/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
    finally:(HERE/'pipeline.lock').unlink(missing_ok=True)

if __name__=='__main__':main()
