"""Six conditional single removals after fixing removal of personal_amt_rank."""
from pathlib import Path
import importlib.util,json,sys
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SOURCE=ROOT/'models/xgb34_forward_single_drop'
spec=importlib.util.spec_from_file_location('conditional_drop_frozen_engine',SOURCE/'run_drop.py')
core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core)
core.HERE=HERE
read=core.read;write=core.write;sha=core.sha
CANDIDATES=['peer__lcnt_category_7d','hour_cos','global_state_share_1d','personal_amt_z','personal_night_share','past_count']

def progress(stage):
    write(HERE/'progress.json',dict(stage=stage,completed_fits=len(list((HERE/'runs').glob('*/result.json'))),total_fits=30,updated_utc=core.engine.stamp()))

def prepare():
    HERE.mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():core.check();return
    assert read(SOURCE/'qa/completion.json')['all_passed']
    origin=read(SOURCE/'protocol.json');selected=read(SOURCE/'selected_model.json')['model']
    assert selected['removed']=='personal_amt_rank' and selected['pooled']['utility']==255555 and len(selected['features'])==33
    candidate=next(c for c in origin['candidates'] if c['removed']=='personal_amt_rank')
    core.engine.initialize();core.P=origin;core.HERE=SOURCE
    try:
        original_validate=core.engine.validate;core.engine.validate=core.validate
        baseline=core.engine.policy_result(origin['config'],'forward_oof',candidate['jobs'],candidate['aliases'])
        assert baseline['folds']==selected['folds'] and baseline['pooled']==selected['pooled']
    finally:core.engine.validate=original_validate;core.HERE=HERE
    features=selected['features'];assert all(c in features for c in CANDIDATES)
    jobs=[];candidates=[]
    for i,column in enumerate(CANDIDATES):
        cid=f'conditional{i:02d}';kept=[c for c in features if c!=column];candidate_jobs=[];aliases={}
        assert len(kept)==32 and 'personal_amt_rank' not in kept
        for k in range(1,6):
            split=dict(kind='prefix',k=k)
            job=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=column,features=kept,config=origin['config'],spec=split,split_sha256=core.engine.split_key(split))
            candidate_jobs.append(job);aliases[json.dumps(split,sort_keys=True)]=job['run_id']
            folder=HERE/'runs'/job['run_id'];folder.mkdir(exist_ok=True);probe=folder/'.probe';probe.write_text('ok');probe.unlink()
        jobs+=candidate_jobs;candidates.append(dict(id=cid,removed=column,features=kept,jobs=candidate_jobs,aliases=aliases))
    p={k:origin[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns','config']}
    baseline.update(features=features,fixed_removed=['personal_amt_rank'])
    p.update(features=features,fixed_removed=['personal_amt_rank'],baseline=baseline,candidates=candidates,jobs=jobs,workers=6,threads=4,
        policy='forward_oof',outer_blocks=[3,4,5],selection='Highest pooled official score among six independent conditional drops and the33-input baseline. No automatic merged deletion or additional iteration.',
        calibration=origin['calibration'],limits=origin['limits'])
    write(HERE/'protocol.json',p)
    frozen=read(SOURCE/'manifest.json')['hashes']
    paths=[Path(__file__),SOURCE/'run_drop.py',SOURCE/'protocol.json',SOURCE/'selected_model.json',SOURCE/'qa/completion.json']
    for j in candidate['jobs']:paths += [SOURCE/'runs'/j['run_id']/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    hashes={**frozen,**{path.relative_to(ROOT).as_posix():sha(path) for path in paths}}
    write(HERE/'manifest.json',dict(hashes=hashes));core.check()
    write(HERE/'qa/preflight.json',dict(all_passed=True,fixed_removed='personal_amt_rank',baseline_inputs=33,baseline_score_exact=255555,
        candidates=CANDIDATES,candidate_inputs=32,new_fits=30,baseline_fits_reused=5,fixed_parameters=True,prior_only_thresholds=True,common_future_IDs=True))

def finish():
    core.check();p=core.P;rows=[];timings=[];old=core.engine.validate;core.engine.validate=core.validate
    try:
        for candidate in p['candidates']:
            row=core.engine.policy_result(p['config'],'forward_oof',candidate['jobs'],candidate['aliases'])
            row.update(removed=candidate['removed'],fixed_removed=['personal_amt_rank'],features=candidate['features'],candidate_id=candidate['id'],
                gain=row['pooled']['utility']-p['baseline']['pooled']['utility'],
                outer_score_gains=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(row['folds'],p['baseline']['folds'])])
            rows.append(row)
            for job in candidate['jobs']:
                _,r=core.validate(job);timings.append(dict(run_id=job['run_id'],removed=job['removed'],training_seconds=r['training_seconds'],inference_seconds=r['inference_seconds'],fold_wall_seconds=r['fold_wall_seconds']))
    finally:core.engine.validate=old
    rows.sort(key=lambda r:(-r['pooled']['utility'],r['removed']));write(HERE/'results.json',rows)
    pd.DataFrame(timings).to_csv(HERE/'timings.csv',index=False)
    winner=rows[0] if rows[0]['gain']>0 else p['baseline']
    write(HERE/'selected_model.json',dict(model=winner,baseline_retained=rows[0]['gain']<=0,selection=p['selection'],no_new_public_score=True))
    lines=['# 删除personal_amt_rank后的条件单删','','基准33项，score255555；固定depth5/800/LR.05/lambda10/child1、未加权、严格前推阈值和共同2024Q4/2025Q1/2025Q2评价。各分支在相同33项基准上独立再删一项，得到32项，不逐步累加。','',
        '|再删除变量|pooled score|相对33项基准|三个时期增量|','|---|---:|---:|---|']
    for r in rows:lines.append(f"|{r['removed']}|{r['pooled']['utility']}|{r['gain']:+}|{r['outer_score_gains']}|")
    lines+=['','只代表本轮已测的局部精简候选，不证明所有删除组合中最精简或全局最优。不能机械合并单删提分项。历史月份和特征反复参与选择，本地开发分数不保证网站提分。无官方test读取、新预测或上传。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,candidates=6,new_fits=30,fixed_removed='personal_amt_rank',parameters_and_hashes_verified=True,common_outer_IDs_verified=True,thresholds_strictly_prior=True,no_official_test=True))
    progress('complete; all QA passed');ctx=read(HERE/'execution_context.json');ctx.update(status='complete; all QA passed',completed_utc=core.engine.stamp());write(HERE/'execution_context.json',ctx)
    note='\n\nXGB33 conditional-drop COMPLETE:30 fits/6 candidates and QA passed. models/xgb33_conditional_drop/FINDINGS.md and selected_model.json contain local results; fixed removal personal_amt_rank, no automatic merged deletions or further iterations, predictions or submission.\n'
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
        with path.open('a',encoding='utf-8') as f:f.write(note)
    print('ALL_COMPLETE; conditional-drop QA passed',flush=True)

core.prepare=prepare;core.progress=progress;core.finish=finish
if __name__=='__main__':core.main()
