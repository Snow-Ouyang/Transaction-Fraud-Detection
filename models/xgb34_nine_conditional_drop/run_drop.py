"""Fixed removal amount_to_past_mean, then ONLY nine specified single drops."""
from pathlib import Path
import importlib.util,json,sys
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=ROOT/'models/xgb35_full_lofo'
spec=importlib.util.spec_from_file_location('nine_conditional_drop_fit_engine',ROOT/'models/xgb34_forward_single_drop/run_drop.py')
core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core);core.HERE=HERE
read=core.read;write=core.write;sha=core.sha
CANDIDATES=['hour_sin','gap_recent_activity_scale','global_state_share_1d','weekday','merchant_speed_kmh','personal_amt_z','logamt_vs_global_category_7d','count_1h','home_merchant_km']

def progress(stage):write(HERE/'progress.json',dict(stage=stage,completed_fits=len(list((HERE/'runs').glob('*/result.json'))),total_fits=45,candidates=9,updated_utc=core.engine.stamp()))

def prepare():
    HERE.mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():core.check();return
    assert read(SOURCE/'qa/post_run_audit.json')['all_passed']
    origin=read(SOURCE/'protocol.json');selected=read(SOURCE/'best_tested_local_candidate.json')['model']
    assert selected['removed']=='amount_to_past_mean' and len(selected['features'])==34 and selected['pooled']['utility']==260200
    source_branch=next(c for c in origin['candidates'] if c['removed']=='amount_to_past_mean')
    assert all(j['run_id'] not in origin['reused'] for j in source_branch['jobs'])
    core.P=origin;core.HERE=SOURCE;core.engine.initialize();old=core.engine.validate;core.engine.validate=core.validate
    try:
        core.check();baseline=core.engine.policy_result(origin['config'],'forward_oof',source_branch['jobs'],source_branch['aliases'])
        assert baseline['folds']==selected['folds'] and baseline['pooled']==selected['pooled']
    finally:core.engine.validate=old;core.HERE=HERE
    features=selected['features'];assert len(set(CANDIDATES))==9 and set(CANDIDATES)<=set(features)
    baseline.update(features=features,fixed_removed=['amount_to_past_mean'])
    jobs=[];candidates=[]
    for i,column in enumerate(CANDIDATES):
        cid=f'conditional{i:02d}';kept=[f for f in features if f!=column];js=[];aliases={};assert len(kept)==33
        for k in range(1,6):
            split=dict(kind='prefix',k=k);job=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=column,features=kept,config=origin['config'],spec=split,split_sha256=core.engine.split_key(split))
            js.append(job);aliases[json.dumps(split,sort_keys=True)]=job['run_id'];folder=HERE/'runs'/job['run_id'];folder.mkdir(exist_ok=True);probe=folder/'.probe';probe.write_text('ok');probe.unlink()
        jobs+=js;candidates.append(dict(id=cid,removed=column,features=kept,jobs=js,aliases=aliases))
    p={k:origin[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns','config']}
    p.update(features=features,fixed_removed=['amount_to_past_mean'],baseline=baseline,candidates=candidates,jobs=jobs,workers=6,threads=4,
        sorting='Ascending loss=260200-drop_score; negative means deletion improves. Nine independent single deletions only, no cumulative merge or extra variables.',
        evaluation=origin['evaluation'],limitations=origin['limitations'])
    write(HERE/'protocol.json',p)
    paths=[Path(__file__),SOURCE/'protocol.json',SOURCE/'best_tested_local_candidate.json',SOURCE/'qa/post_run_audit.json']
    for j in source_branch['jobs']:paths += [SOURCE/'runs'/j['run_id']/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    hashes={**read(SOURCE/'manifest.json')['hashes'],**{path.relative_to(ROOT).as_posix():sha(path) for path in paths}}
    hashes[(HERE/'protocol.json').relative_to(ROOT).as_posix()]=sha(HERE/'protocol.json')
    write(HERE/'manifest.json',dict(hashes=hashes));core.check()
    write(HERE/'qa/preflight.json',dict(all_passed=True,fixed_removed='amount_to_past_mean',baseline_inputs=34,baseline_score_exact=260200,
        candidates=CANDIDATES,candidate_inputs=33,new_fits=45,baseline5_fits_reused=True,no_other_variables_tested=True,no_official_test=True))

def finish():
    core.check();p=core.P;rows=[];timings=[];old=core.engine.validate;core.engine.validate=core.validate
    try:
        for candidate in p['candidates']:
            r=core.engine.policy_result(p['config'],'forward_oof',candidate['jobs'],candidate['aliases']);base=p['baseline'];loss=base['pooled']['utility']-r['pooled']['utility']
            r.update(removed=candidate['removed'],features=candidate['features'],fixed_removed=['amount_to_past_mean'],candidate_id=candidate['id'],score_loss=loss,gain_vs34=-loss,
                outer_score_losses=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(base['folds'],r['folds'])],delta_FP=r['pooled']['FP']-base['pooled']['FP'],delta_FN=r['pooled']['FN']-base['pooled']['FN'])
            assert loss==150*r['delta_FN']+5*r['delta_FP'];rows.append(r)
            for job in candidate['jobs']:
                _,record=core.validate(job);timings.append(dict(run_id=job['run_id'],removed=job['removed'],training_seconds=record['training_seconds'],inference_seconds=record['inference_seconds']))
    finally:core.engine.validate=old
    rows.sort(key=lambda r:(r['score_loss'],r['removed']))
    for i,r in enumerate(rows,1):r['rank']=i
    write(HERE/'results.json',rows)
    write(HERE/'best_tested_local_candidate.json',dict(model=rows[0] if rows[0]['score_loss']<0 else p['baseline'],baseline_retained=rows[0]['score_loss']>=0,public_champion_unchanged=True))
    pd.DataFrame([{k:r[k] for k in ['rank','removed','score_loss','gain_vs34','outer_score_losses','delta_FP','delta_FN']}|dict(score=r['pooled']['utility']) for r in rows]).to_csv(HERE/'ranking.csv',index=False)
    pd.DataFrame(timings).to_csv(HERE/'timings.csv',index=False)
    lines=['# 固定删除amount_to_past_mean后的九项条件单删','','基线34项score260200。仅对指定9项各独立删除一次得到33项，固定参数及前推评价。loss=260200−删后分数，按loss升序；负值表示删除提分。','',
        '|排名|再删除变量|loss|删后score|三个时期loss|FP变化|FN变化|','|---:|---|---:|---:|---|---:|---:|']
    for r in rows:lines.append(f"|{r['rank']}|{r['removed']}|{r['score_loss']:+}|{r['pooled']['utility']}|{r['outer_score_losses']}|{r['delta_FP']:+}|{r['delta_FN']:+}|")
    lines+=['','FP/FN变化=删后−基线。这里只是当前组合的条件贡献/冗余线索，不证明噪音或全局最精简，不机械合并删除。历史月份反复选择，本地结果非网站成绩，公开35项150005保持。未测试其他变量、自动新增组合或预测/提交/查分/push/HPO/权重封存。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,candidates=9,new_fits=45,fixed_removed='amount_to_past_mean',all_native_parameters_ID_probability_schema_hashes_verified=True,ranking_loss_and_cost_verified=True,no_other_candidates=True,no_official_test=True))
    progress('complete; all9 ranked and QA passed');ctx=read(HERE/'execution_context.json');ctx.update(status='complete; all9 ranked and QA passed',completed_utc=core.engine.stamp());write(HERE/'execution_context.json',ctx)
    note='\n\nNine conditional drops complete:models/xgb34_nine_conditional_drop/FINDINGS.md/results/ranking.csv;45fits/QApassed,amount_to_past_mean fixedremoved,no auto extra deletion or prediction.\n'
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
        with path.open('a',encoding='utf-8') as f:f.write(note)
    print('ALL9_CONDITIONAL_DROP_COMPLETE; QA_PASSED',flush=True)

core.prepare=prepare;core.progress=progress;core.finish=finish
if __name__=='__main__':core.main()
