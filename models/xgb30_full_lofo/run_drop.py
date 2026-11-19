"""Full30 independent LOFO, reusing already measured gap deletion."""
from pathlib import Path
import importlib.util,json,sys
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=ROOT/'models/xgb31_nine_conditional_drop'
spec=importlib.util.spec_from_file_location('full30_fit_engine',ROOT/'models/xgb34_forward_single_drop/run_drop.py')
core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core);core.HERE=HERE
read=core.read;write=core.write;sha=core.sha
CANDIDATES=next(r for r in read(SOURCE/'results.json') if r['removed']=='past_mean_amt')['features']
REUSE=ROOT/'models/xgb30_gap_drop'
REUSED=read(REUSE/'protocol.json')['candidates'][0]
_original_validate=core.validate
def validate(job):
    old=core.HERE
    try:
        if job['run_id'] in {j['run_id'] for j in REUSED['jobs']}:core.HERE=REUSE
        return _original_validate(job)
    finally:core.HERE=old
core.validate=validate
BASE_SCORE=260415

def progress(stage):write(HERE/'progress.json',dict(stage=stage,completed_fits=len(list((HERE/'runs').glob('*/result.json'))),total_fits=145,candidates=30,updated_utc=core.engine.stamp()))

def prepare():
    HERE.mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():core.check();return
    assert read(SOURCE/'qa/post_run_audit.json')['all_passed']
    origin=read(SOURCE/'protocol.json');selected=next(r for r in read(SOURCE/'results.json') if r['removed']=='past_mean_amt')
    assert selected['removed']=='past_mean_amt' and len(selected['features'])==30 and selected['pooled']['utility']==BASE_SCORE
    source_branch=next(c for c in origin['candidates'] if c['removed']=='past_mean_amt')
    assert all((SOURCE/'runs'/j['run_id']/'result.json').exists() for j in source_branch['jobs'])
    core.P=origin;core.HERE=SOURCE;core.engine.initialize();old=core.engine.validate;core.engine.validate=core.validate
    try:
        core.check();baseline=core.engine.policy_result(origin['config'],'forward_oof',source_branch['jobs'],source_branch['aliases'])
        assert baseline['folds']==selected['folds'] and baseline['pooled']==selected['pooled']
    finally:core.engine.validate=old;core.HERE=HERE
    features=selected['features'];assert len(set(CANDIDATES))==30 and set(CANDIDATES)<=set(features)
    baseline.update(features=features,fixed_removed=['amount_to_past_mean', 'weekday', 'count_1h', 'category_mean_to_recent_mean', 'past_mean_amt'])
    jobs=[];candidates=[]
    for i,column in enumerate(CANDIDATES):
        if column=='gap_recent_activity_scale':
            assert REUSED['features']==[f for f in features if f!=column]
            candidates.append({**REUSED,'reused':True});continue
        cid=f'full30_{i:02d}';kept=[f for f in features if f!=column];js=[];aliases={};assert len(kept)==29
        for k in range(1,6):
            split=dict(kind='prefix',k=k);job=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=column,features=kept,config=origin['config'],spec=split,split_sha256=core.engine.split_key(split))
            js.append(job);aliases[json.dumps(split,sort_keys=True)]=job['run_id'];folder=HERE/'runs'/job['run_id'];folder.mkdir(exist_ok=True);probe=folder/'.probe';probe.write_text('ok');probe.unlink()
        jobs+=js;candidates.append(dict(id=cid,removed=column,features=kept,jobs=js,aliases=aliases))
    p={k:origin[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns','config']}
    p.update(features=features,fixed_removed=['amount_to_past_mean', 'weekday', 'count_1h', 'category_mean_to_recent_mean', 'past_mean_amt'],baseline=baseline,candidates=candidates,jobs=jobs,workers=6,threads=4,
        sorting='Ascending baseline minus drop score; negative improves. Independent single removals only.',
        evaluation='Fixed30 inputs; depth5/800/LR.05/lambda10/child1/seed7406/unweighted, same five strict prefixes/common future3blocks with prior-only thresholds.',limitations=origin['limitations'])
    write(HERE/'protocol.json',p)
    assert read(REUSE/'qa/post_run_audit.json')['all_passed']
    paths=[REUSE/'protocol.json',REUSE/'results.json',REUSE/'qa/post_run_audit.json',Path(__file__),SOURCE/'protocol.json',SOURCE/'results.json',SOURCE/'qa/post_run_audit.json']
    for j in source_branch['jobs']:paths += [SOURCE/'runs'/j['run_id']/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    for j in REUSED['jobs']:paths += [REUSE/'runs'/j['run_id']/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    hashes={**read(REUSE/'manifest.json')['hashes'],**read(SOURCE/'manifest.json')['hashes'],**{path.relative_to(ROOT).as_posix():sha(path) for path in paths}}
    hashes[(HERE/'protocol.json').relative_to(ROOT).as_posix()]=sha(HERE/'protocol.json')
    write(HERE/'manifest.json',dict(hashes=hashes));core.check()
    write(HERE/'qa/preflight.json',dict(all_passed=True,fixed_removed=['amount_to_past_mean', 'weekday', 'count_1h', 'category_mean_to_recent_mean', 'past_mean_amt'],baseline_inputs=30,baseline_score_exact=BASE_SCORE,
        candidates=CANDIDATES,candidate_inputs=29,new_fits=145,baseline5_fits_reused=True,gap_branch5_fits_reused=True,no_other_variables_tested=True,no_official_test=True))

def finish():
    core.check();p=core.P;rows=[];timings=[];old=core.engine.validate;core.engine.validate=core.validate
    try:
        for candidate in p['candidates']:
            r=core.engine.policy_result(p['config'],'forward_oof',candidate['jobs'],candidate['aliases']);base=p['baseline'];loss=base['pooled']['utility']-r['pooled']['utility']
            r.update(removed=candidate['removed'],features=candidate['features'],fixed_removed=['amount_to_past_mean', 'weekday', 'count_1h', 'category_mean_to_recent_mean', 'past_mean_amt'],candidate_id=candidate['id'],score_loss=loss,gain_vs30=-loss,
                outer_score_losses=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(base['folds'],r['folds'])],delta_FP=r['pooled']['FP']-base['pooled']['FP'],delta_FN=r['pooled']['FN']-base['pooled']['FN'])
            assert loss==150*r['delta_FN']+5*r['delta_FP'];rows.append(r)
            for job in candidate['jobs']:
                _,record=core.validate(job);timings.append(dict(run_id=job['run_id'],removed=job['removed'],training_seconds=record['training_seconds'],inference_seconds=record['inference_seconds']))
    finally:core.engine.validate=old
    rows.sort(key=lambda r:(r['score_loss'],r['removed']))
    for i,r in enumerate(rows,1):r['rank']=i
    write(HERE/'results.json',rows)
    write(HERE/'best_tested_local_candidate.json',dict(model=rows[0] if rows[0]['score_loss']<0 else p['baseline'],baseline_retained=rows[0]['score_loss']>=0,public_champion_unchanged=True))
    pd.DataFrame([{k:r[k] for k in ['rank','removed','score_loss','gain_vs30','outer_score_losses','delta_FP','delta_FN']}|dict(score=r['pooled']['utility']) for r in rows]).to_csv(HERE/'ranking.csv',index=False)
    pd.DataFrame(timings).to_csv(HERE/'timings.csv',index=False)
    lines=['# Single-drop ranking','','Baseline inputs: '+str(len(p['features']))+'; score '+str(p['baseline']['pooled']['utility'])+'. Loss=baseline minus drop score; negative improves. Fixed parameters and strict-forward evaluation.','','|Rank|Removed|Loss|Score|Period losses|FP delta|FN delta|','|---:|---|---:|---:|---|---:|---:|']
    for r in rows:lines.append(f"|{r['rank']}|{r['removed']}|{r['score_loss']:+}|{r['pooled']['utility']}|{r['outer_score_losses']}|{r['delta_FP']:+}|{r['delta_FN']:+}|")
    lines+=['','FP/FN变化=删后−基线。这里只是当前组合的条件贡献/冗余线索，不证明噪音或全局最精简，不机械合并删除。历史月份反复选择，本地结果非网站成绩，公开35项150005保持。未测试其他变量、自动新增组合或预测/提交/查分/push/HPO/权重封存。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,candidates=30,new_fits=145,reused_fits=5,fixed_removed=['amount_to_past_mean', 'weekday', 'count_1h', 'category_mean_to_recent_mean', 'past_mean_amt'],all_native_parameters_ID_probability_schema_hashes_verified=True,ranking_loss_and_cost_verified=True,no_other_candidates=True,no_official_test=True))
    progress('complete; xgb30_full_lofo ranked and QA passed');ctx=read(HERE/'execution_context.json');ctx.update(status='complete; xgb30_full_lofo ranked and QA passed',completed_utc=core.engine.stamp());write(HERE/'execution_context.json',ctx)
    note='\n\nxgb30_full_lofo complete:145new+5reusedfits and QA passed; models/xgb30_full_lofo/FINDINGS.md. No automatic predictions/submission.\n'
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
        with path.open('a',encoding='utf-8') as f:f.write(note)
    print('FULL30_LOFO_COMPLETE; QA_PASSED',flush=True)

core.prepare=prepare;core.progress=progress;core.finish=finish
if __name__=='__main__':core.main()
