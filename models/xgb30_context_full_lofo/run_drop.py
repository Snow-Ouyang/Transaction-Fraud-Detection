"""All30 LOFO on user-reported publicchampion150945;reuse exact without-context29."""
from pathlib import Path
import importlib.util,json,sys
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=ROOT/'models/xgb29_behavior_campaign'
spec=importlib.util.spec_from_file_location('context30_full_lofo_fit_engine',ROOT/'models/xgb34_forward_single_drop/run_drop.py')
core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core);core.HERE=HERE
read=core.read;write=core.write;sha=core.sha
CANDIDATES=read(SOURCE/'selected_model.json')['model']['features']
REUSE=ROOT/'models/xgb30_full_lofo'
REUSED=read(SOURCE/'protocol.json')['initial_baseline']
REUSE_IDS={j['run_id'] for j in REUSED['jobs']}
_original_validate=core.validate
def validate(job):
    old=core.HERE
    try:
        if job['run_id'] in REUSE_IDS:core.HERE=REUSE
        return _original_validate(job)
    finally:core.HERE=old
core.validate=validate
BASE_SCORE=260755

def progress(stage):write(HERE/'progress.json',dict(stage=stage,completed_fits=len(list((HERE/'runs').glob('*/result.json'))),total_fits=145,candidates=30,updated_utc=core.engine.stamp()))

def prepare():
    HERE.mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():core.check();return
    assert read(SOURCE/'qa/post_run_audit.json')['all_passed']
    origin=read(SOURCE/'protocol.json');selected=read(SOURCE/'selected_model.json')['model']
    assert 'merchant_speed_kmh' in selected['features'] and len(selected['features'])==30 and selected['pooled']['utility']==BASE_SCORE
    source_branch=dict(jobs=selected['jobs'],aliases=selected['aliases'])
    tuned=read(ROOT/'models/xgb30_small_retune/selected_model.json')['model']
    assert selected['features']==tuned['features'] and selected['config']==tuned['config'] and selected['pooled']==tuned['pooled']
    assert all((SOURCE/'runs'/j['run_id']/'result.json').exists() for j in source_branch['jobs'])
    core.P=origin;core.HERE=SOURCE;core.engine.initialize();old=core.engine.validate;core.engine.validate=core.validate
    try:
        core.check();baseline=core.engine.policy_result(origin['config'],'forward_oof',source_branch['jobs'],source_branch['aliases'])
        assert baseline['folds']==selected['folds'] and baseline['pooled']==selected['pooled']
    finally:core.engine.validate=old;core.HERE=HERE
    features=selected['features'];assert len(set(CANDIDATES))==30 and set(CANDIDATES)<=set(features)
    baseline.update(features=features,fixed_removed=['amount_to_past_mean', 'weekday', 'count_1h', 'category_mean_to_recent_mean', 'past_mean_amt', 'personal_amt_z'])
    jobs=[];candidates=[]
    for i,column in enumerate(CANDIDATES):
        if column=='bc3_category_past_share_transition_context_z':
            assert REUSED['features']==[f for f in features if f!=column] and REUSED['pooled']['utility']==260385
            candidates.append(dict(id='reuse_without_context',removed=column,features=REUSED['features'],jobs=REUSED['jobs'],aliases=REUSED['aliases'],reused=True));continue
        cid=f'champion30_{i:02d}';kept=[f for f in features if f!=column];js=[];aliases={};assert len(kept)==29
        for k in range(1,6):
            split=dict(kind='prefix',k=k);job=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=column,features=kept,config=origin['config'],spec=split,split_sha256=core.engine.split_key(split))
            js.append(job);aliases[json.dumps(split,sort_keys=True)]=job['run_id'];folder=HERE/'runs'/job['run_id'];folder.mkdir(exist_ok=True);probe=folder/'.probe';probe.write_text('ok');probe.unlink()
        jobs+=js;candidates.append(dict(id=cid,removed=column,features=kept,jobs=js,aliases=aliases))
    p={k:origin[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns','config']}
    p.update(features=features,fixed_removed=['amount_to_past_mean', 'weekday', 'count_1h', 'category_mean_to_recent_mean', 'past_mean_amt', 'personal_amt_z'],baseline=baseline,candidates=candidates,jobs=jobs,workers=6,threads=4,
        sorting='Ascending baseline minus drop score; negative improves. Independent single removals only.',
        evaluation='Fixed30 inputs; depth5/800/LR.05/lambda10/child1/seed7406/unweighted, same five strict prefixes/common future3blocks with prior-only thresholds.',limitations=origin['limitations'])
    write(HERE/'protocol.json',p)
    paths=[Path(__file__),SOURCE/'protocol.json',SOURCE/'selected_model.json',SOURCE/'qa/post_run_audit.json']
    for j in source_branch['jobs']:paths += [SOURCE/'runs'/j['run_id']/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    inherited=dict(read(SOURCE/'manifest.json')['hashes'])
    for target in SOURCE.glob('batch*'):
        if (target/'feature_manifest.json').exists():inherited.update(read(target/'feature_manifest.json')['hashes'])
    paths += [ROOT/'models/xgb30_small_retune/selected_model.json',ROOT/'models/xgb30_small_retune/qa/post_run_audit.json']
    for j in REUSED['jobs']:paths += [REUSE/'runs'/j['run_id']/name for name in ['result.json','scores.npz','schema.json','native_parameters.json']]
    paths += [REUSE/'protocol.json',REUSE/'qa/post_run_audit.json']
    hashes={**inherited,**{path.relative_to(ROOT).as_posix():sha(path) for path in paths}}
    hashes[(HERE/'protocol.json').relative_to(ROOT).as_posix()]=sha(HERE/'protocol.json')
    write(HERE/'manifest.json',dict(hashes=hashes));core.check()
    write(HERE/'qa/preflight.json',dict(all_passed=True,fixed_removed=['amount_to_past_mean', 'weekday', 'count_1h', 'category_mean_to_recent_mean', 'past_mean_amt', 'personal_amt_z'],baseline_inputs=30,baseline_score_exact=BASE_SCORE,
        candidates=CANDIDATES,candidate_inputs=29,new_fits=145,reused_candidate_fits=5,baseline5_fits_reused=True,no_other_variables_tested=True,no_official_test=True))

def finish():
    core.check();p=core.P;rows=[];timings=[];old=core.engine.validate;core.engine.validate=core.validate
    try:
        for candidate in p['candidates']:
            r=core.engine.policy_result(p['config'],'forward_oof',candidate['jobs'],candidate['aliases']);base=p['baseline'];loss=base['pooled']['utility']-r['pooled']['utility']
            r.update(removed=candidate['removed'],features=candidate['features'],fixed_removed=['amount_to_past_mean', 'weekday', 'count_1h', 'category_mean_to_recent_mean', 'past_mean_amt', 'personal_amt_z'],candidate_id=candidate['id'],score_loss=loss,gain_vs30=-loss,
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
    lines+=['','FP/FN变化=删后−基线。这里只是当前组合的条件贡献/冗余线索，不证明噪音或全局最精简，不机械合并删除。历史月份反复选择，本地结果非网站成绩，当前30项公开150945为用户报告，本轮只比较本地score。未测试其他变量、自动新增组合或预测/提交/查分/push/HPO/权重封存。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,candidates=30,new_fits=145,reused_candidate_fits=5,fixed_removed=['amount_to_past_mean', 'weekday', 'count_1h', 'category_mean_to_recent_mean', 'past_mean_amt', 'personal_amt_z'],all_native_parameters_ID_probability_schema_hashes_verified=True,ranking_loss_and_cost_verified=True,no_other_candidates=True,no_official_test=True))
    progress('complete; xgb30_context_full_lofo ranked and QA passed');ctx=read(HERE/'execution_context.json');ctx.update(status='complete; xgb30_context_full_lofo ranked and QA passed',completed_utc=core.engine.stamp());write(HERE/'execution_context.json',ctx)
    note='\n\nxgb30_context_full_lofo complete:145new+5reusedfits and QA passed; models/xgb30_context_full_lofo/FINDINGS.md. No automatic predictions/submission.\n'
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
        with path.open('a',encoding='utf-8') as f:f.write(note)
    print('CHAMPION30_LOFO_COMPLETE; QA_PASSED',flush=True)

core.prepare=prepare;core.progress=progress;core.finish=finish
if __name__=='__main__':core.main()
