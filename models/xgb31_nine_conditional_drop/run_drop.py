"""Nine conditional drops after fixing category_mean_to_recent_mean removal."""
from pathlib import Path
import importlib.util,json,sys
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=ROOT/'models/xgb32_full_lofo'
spec=importlib.util.spec_from_file_location('conditional31_drop_fit_engine',ROOT/'models/xgb34_forward_single_drop/run_drop.py')
core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core);core.HERE=HERE
read=core.read;write=core.write;sha=core.sha
CANDIDATES=['personal_amt_z','hour_activity_acceleration','gap_recent_activity_scale','hour_cos','past_mean_amt','personal_sum_24h','hour_sin','gap_seconds','merchant']

def progress(stage):write(HERE/'progress.json',dict(stage=stage,completed_fits=len(list((HERE/'runs').glob('*/result.json'))),total_fits=45,candidates=9,updated_utc=core.engine.stamp()))

def prepare():
    HERE.mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():core.check();return
    assert read(SOURCE/'qa/post_run_audit.json')['all_passed']
    origin=read(SOURCE/'protocol.json');selected=next(r for r in read(SOURCE/'results.json') if r['removed']=='category_mean_to_recent_mean')
    assert selected['removed']=='category_mean_to_recent_mean' and len(selected['features'])==31 and selected['pooled']['utility']==260410
    source_branch=next(c for c in origin['candidates'] if c['removed']=='category_mean_to_recent_mean')
    assert all((SOURCE/'runs'/j['run_id']/'result.json').exists() for j in source_branch['jobs'])
    core.P=origin;core.HERE=SOURCE;core.engine.initialize();old=core.engine.validate;core.engine.validate=core.validate
    try:
        core.check();baseline=core.engine.policy_result(origin['config'],'forward_oof',source_branch['jobs'],source_branch['aliases'])
        assert baseline['folds']==selected['folds'] and baseline['pooled']==selected['pooled']
    finally:core.engine.validate=old;core.HERE=HERE
    features=selected['features'];assert len(set(CANDIDATES))==9 and set(CANDIDATES)<=set(features)
    baseline.update(features=features,fixed_removed=['amount_to_past_mean','weekday','count_1h','category_mean_to_recent_mean'])
    jobs=[];candidates=[]
    for i,column in enumerate(CANDIDATES):
        cid=f'conditional{i:02d}';kept=[f for f in features if f!=column];js=[];aliases={};assert len(kept)==30
        for k in range(1,6):
            split=dict(kind='prefix',k=k);job=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=column,features=kept,config=origin['config'],spec=split,split_sha256=core.engine.split_key(split))
            js.append(job);aliases[json.dumps(split,sort_keys=True)]=job['run_id'];folder=HERE/'runs'/job['run_id'];folder.mkdir(exist_ok=True);probe=folder/'.probe';probe.write_text('ok');probe.unlink()
        jobs+=js;candidates.append(dict(id=cid,removed=column,features=kept,jobs=js,aliases=aliases))
    p={k:origin[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns','config']}
    p.update(features=features,fixed_removed=['amount_to_past_mean','weekday','count_1h','category_mean_to_recent_mean'],baseline=baseline,candidates=candidates,jobs=jobs,workers=6,threads=4,
        sorting='Ascending loss=260410-drop_score; negative means deletion improves. Nine user-selected independent single deletions only, no cumulative merge or extra variables.',
        evaluation='Fixed31 ordered features derived from public35 by removing amount_to_past_mean/weekday/count_1h/category_mean_to_recent_mean; depth5/800/LR.05/lambda10/child1/seed7406/unweighted, same five strictly expanding prefixes and common2024Q4/2025Q1/2025Q2 with prior-only threshold selection.',limitations=origin['limitations'])
    write(HERE/'protocol.json',p)
    paths=[Path(__file__),SOURCE/'protocol.json',SOURCE/'results.json',SOURCE/'qa/post_run_audit.json']
    for j in source_branch['jobs']:paths += [SOURCE/'runs'/j['run_id']/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    hashes={**read(SOURCE/'manifest.json')['hashes'],**{path.relative_to(ROOT).as_posix():sha(path) for path in paths}}
    hashes[(HERE/'protocol.json').relative_to(ROOT).as_posix()]=sha(HERE/'protocol.json')
    write(HERE/'manifest.json',dict(hashes=hashes));core.check()
    write(HERE/'qa/preflight.json',dict(all_passed=True,fixed_removed=['amount_to_past_mean','weekday','count_1h','category_mean_to_recent_mean'],baseline_inputs=31,baseline_score_exact=260410,
        candidates=CANDIDATES,candidate_inputs=30,new_fits=45,baseline5_fits_reused=True,no_other_variables_tested=True,no_official_test=True))

def finish():
    core.check();p=core.P;rows=[];timings=[];old=core.engine.validate;core.engine.validate=core.validate
    try:
        for candidate in p['candidates']:
            r=core.engine.policy_result(p['config'],'forward_oof',candidate['jobs'],candidate['aliases']);base=p['baseline'];loss=base['pooled']['utility']-r['pooled']['utility']
            r.update(removed=candidate['removed'],features=candidate['features'],fixed_removed=['amount_to_past_mean','weekday','count_1h','category_mean_to_recent_mean'],candidate_id=candidate['id'],score_loss=loss,gain_vs31=-loss,
                outer_score_losses=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(base['folds'],r['folds'])],delta_FP=r['pooled']['FP']-base['pooled']['FP'],delta_FN=r['pooled']['FN']-base['pooled']['FN'])
            assert loss==150*r['delta_FN']+5*r['delta_FP'];rows.append(r)
            for job in candidate['jobs']:
                _,record=core.validate(job);timings.append(dict(run_id=job['run_id'],removed=job['removed'],training_seconds=record['training_seconds'],inference_seconds=record['inference_seconds']))
    finally:core.engine.validate=old
    rows.sort(key=lambda r:(r['score_loss'],r['removed']))
    for i,r in enumerate(rows,1):r['rank']=i
    write(HERE/'results.json',rows)
    write(HERE/'best_tested_local_candidate.json',dict(model=rows[0] if rows[0]['score_loss']<0 else p['baseline'],baseline_retained=rows[0]['score_loss']>=0,public_champion_unchanged=True))
    pd.DataFrame([{k:r[k] for k in ['rank','removed','score_loss','gain_vs31','outer_score_losses','delta_FP','delta_FN']}|dict(score=r['pooled']['utility']) for r in rows]).to_csv(HERE/'ranking.csv',index=False)
    pd.DataFrame(timings).to_csv(HERE/'timings.csv',index=False)
    lines=['# 31项基线下九变量条件单删排名','','基线31项score260410。对用户指定9项各独立删除一次得到30项，固定参数及前推评价。loss=260410−删后分数，按loss升序；负值表示删除提分。','',
        '|排名|再删除变量|loss|删后score|三个时期loss|FP变化|FN变化|','|---:|---|---:|---:|---|---:|---:|']
    for r in rows:lines.append(f"|{r['rank']}|{r['removed']}|{r['score_loss']:+}|{r['pooled']['utility']}|{r['outer_score_losses']}|{r['delta_FP']:+}|{r['delta_FN']:+}|")
    lines+=['','FP/FN变化=删后−基线。这里只是当前组合的条件贡献/冗余线索，不证明噪音或全局最精简，不机械合并删除。历史月份反复选择，本地结果非网站成绩，公开35项150005保持。未测试其他变量、自动新增组合或预测/提交/查分/push/HPO/权重封存。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,candidates=9,new_fits=45,fixed_removed=['amount_to_past_mean','weekday','count_1h','category_mean_to_recent_mean'],all_native_parameters_ID_probability_schema_hashes_verified=True,ranking_loss_and_cost_verified=True,no_other_candidates=True,no_official_test=True))
    progress('complete; nine conditional ranked and QA passed');ctx=read(HERE/'execution_context.json');ctx.update(status='complete; nine conditional ranked and QA passed',completed_utc=core.engine.stamp());write(HERE/'execution_context.json',ctx)
    note='\n\nNine conditional drops complete:models/xgb31_nine_conditional_drop/FINDINGS.md/results/ranking.csv;45fits/QApassed,amount_to_past_mean/weekday/count_1h/category_mean_to_recent_mean fixedremoved,no auto extra deletion or prediction.\n'
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
        with path.open('a',encoding='utf-8') as f:f.write(note)
    print('NINE_CONDITIONAL_COMPLETE; QA_PASSED',flush=True)

core.prepare=prepare;core.progress=progress;core.finish=finish
if __name__=='__main__':core.main()
