"""Correlation-screened sequence candidates on public-champion35."""
from pathlib import Path
import argparse,importlib.util,json,os,sys,traceback
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=ROOT/'models/xgb_overnight_features'
spec=importlib.util.spec_from_file_location('sequence_screened_iteration_engine',SOURCE/'run_campaign.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
c.HERE=HERE;c.core.HERE=HERE
read=c.read;write=c.write;sha=c.sha

def check():
    c.core.check();c.feature_check(HERE)

def prepare():
    (HERE/'runs').mkdir(exist_ok=True);(HERE/'rounds').mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():check();return
    c.feature_check(HERE);sourcep=read(SOURCE/'protocol.json');b=read(SOURCE/'rounds/round003.json')['baseline']
    assert len(b['features'])==35 and b['pooled']['utility']==260195 and read(SOURCE/'qa/post_run_audit.json')['all_passed']
    c.core.engine.initialize();c.core.P=sourcep;c.core.HERE=SOURCE;old=c.core.engine.validate;c.core.engine.validate=c.core.validate
    try:
        verified=c.core.engine.policy_result(sourcep['config'],'forward_oof',b['jobs'],b['aliases'])
        assert verified['folds']==b['folds'] and verified['pooled']==b['pooled']
    finally:c.core.engine.validate=old;c.core.HERE=HERE
    selected=read(HERE/'feature_catalog.json')['retained'];p={k:sourcep[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns','config']}
    p['columns'].update({s['name']:s for s in selected})
    p.update(initial_features=b['features'],initial_baseline=b,initial_public_reported_score=150005,workers=6,threads=4,
        candidates=[s['name'] for s in selected],
        selection='Single-add only audited candidates passing the .95 Pearson/Spearman/categorical-eta gate against current35; rank common-future pooled official score. Select highest strictly positive gain, ties alphabetically. Subsequent rounds only retest remaining positive candidates from last full round. Stop on no gain or candidate exhaustion. No extra batches or mechanical union.',
        evaluation=sourcep['evaluation'],limitations=sourcep['limitations'],
        scope='Personal sequence structure only. Exclude candidate with abs Pearson or abs Spearman >=.95 to any current numeric predictor, or eta>=.95 to current categorical predictor. No integer-coded categorical correlation. No demographics/HPO/weights/test/predictions/submission/push/native weights.')
    write(HERE/'protocol.json',p)
    paths=[Path(__file__),HERE/'plan.json',HERE/'protocol.json',HERE/'features.py',HERE/'prepare_features.py',SOURCE/'run_campaign.py',SOURCE/'protocol.json',SOURCE/'rounds/round003.json',SOURCE/'qa/post_run_audit.json']
    for job in b['jobs']:paths += [SOURCE/'runs'/job['run_id']/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    hashes={**read(SOURCE/'manifest.json')['hashes'],**{path.relative_to(ROOT).as_posix():sha(path) for path in paths}}
    write(HERE/'manifest.json',dict(hashes=hashes))
    c.atomic(HERE/'state.json',dict(status='running',batch=1,round=0,baseline=b,accepted=[],pool=p['candidates'],completed_rounds=[],started_utc=c.core.engine.stamp()))
    write(HERE/'qa/preflight.json',dict(all_passed=True,baseline_exact_score=260195,initial_inputs=35,public_score_user_reported=150005,
        candidates=len(selected),first_round_fits=5*len(selected),baseline5_fits_reused=True,workers=6,threads=4,no_official_test=True))
    c.progress('prepared; baseline and features QA passed')

def finish(reason):
    check();s=c.state();s.update(status='complete',stop_reason=reason,completed_utc=c.core.engine.stamp());c.atomic(HERE/'state.json',s)
    gain=s['baseline']['pooled']['utility']-260195
    write(HERE/'selected_model.json',dict(model=s['baseline'],accepted=s['accepted'],initial_score=260195,gain=gain,basis=c.core.P['selection'],no_new_public_score=True))
    lines=['# 相关性预筛后的个人序列：条件单加结果','',f'停止原因：{reason}。起点为公开150005的35项输入，固定原参数与严格前推评价；初始本地score260195。','',
        '|轮次|候选数|选入项|本轮增益|累计score|','|---|---:|---|---:|---:|']
    for r in s['completed_rounds']:lines.append(f"|{r['round']}|{r['candidates']}|{r['winner'] or '无正收益'}|{r['gain']:+}|{r['score']}|")
    lines+=['',f"最终已完整验证{len(s['baseline']['features'])}项，score{s['baseline']['pooled']['utility']}，本地增量{gain:+}。",'',
        '未完成的一轮不晋级；不机械合并单项增益。历史月份反复选择，本地分数不是新独立验证，也不是公开/隐藏分数。35项公开150005保持记录，新候选没有提交。每轮候选完整指标与逐期增益见rounds，公式、与35项相关性及排除原因见DESIGN.md和correlation_screen.json。']
    (HERE/'FINAL.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    timings=[]
    for path in (HERE/'runs').glob('*/result.json'):
        r=read(path);timings.append(dict(run_id=r['job']['run_id'],added=r['job']['added'],training_seconds=r['training_seconds'],inference_seconds=r['inference_seconds']))
    pd.DataFrame(timings).to_csv(HERE/'timings.csv',index=False)
    write(HERE/'qa/completion.json',dict(all_passed=True,complete_rounds=len(s['completed_rounds']),successful_fits=len(timings),incomplete_round_excluded=reason=='SOFT_TIME_BUDGET',source_hashes_unchanged=True,no_official_test=True))
    ctx=read(HERE/'execution_context.json');ctx.update(status='complete; final QA passed',completed_utc=c.core.engine.stamp(),stop_reason=reason);c.atomic(HERE/'execution_context.json',ctx)
    c.progress('complete; final QA passed',stop_reason=reason)
    note=f"\n\n## Screened-sequence iteration complete\n\nmodels/xgb_sequence_screened/FINAL.md;{len(s['completed_rounds'])} rounds/{len(timings)} fits; additions={s['accepted']};final inputs={len(s['baseline']['features'])},local score={s['baseline']['pooled']['utility']},gain={gain:+}. QA passed. No new prediction/public score,upload/readscore,push or weights. Do not restart completed controller.\n"
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md',ROOT/'docs/FEATURE_TIERS.md',ROOT/'models/README.md']:
        with path.open('a',encoding='utf-8') as f:f.write(note)
    print('ITERATION_COMPLETE',reason,flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        prepare();c.core.initialize();check()
        if c.state()['status']=='complete':return
        while True:
            s=c.state()
            if not s['pool']:finish('NO_REMAINING_POSITIVE_CANDIDATES');return
            if c.remaining()<=120:finish('SOFT_TIME_BUDGET');return
            plan=c.make_round(s)
            if not c.train(plan):finish('SOFT_TIME_BUDGET');return
            rows=c.evaluate_round(plan);positive=[r for r in rows if r['gain']>0];winner=positive[0] if positive else None
            if winner:s['baseline']=winner;s['accepted'].append(winner['added']);s['pool']=[r['added'] for r in positive[1:]]
            else:s['pool']=[]
            s['completed_rounds'].append(dict(round=s['round'],batch=1,candidates=len(rows),winner=winner['added'] if winner else None,
                gain=winner['gain'] if winner else 0,score=s['baseline']['pooled']['utility'],positive_candidates=len(positive)))
            s['round']+=1;c.atomic(HERE/'state.json',s)
            write(HERE/'selected_model.json',dict(model=s['baseline'],accepted=s['accepted'],gain=s['baseline']['pooled']['utility']-260195,interim=True,no_new_public_score=True))
            print('ROUND_QA_COMPLETE',s['round']-1,flush=True);c.progress('round complete; winner locked')
    except Exception:
        c.atomic(HERE/'failure.json',dict(time_utc=c.core.engine.stamp(),traceback=traceback.format_exc(),successful_fits_preserved=True));c.progress('failed; checkpoints retained');raise
    finally:(HERE/'pipeline.lock').unlink(missing_ok=True)

c.check=check
c.remaining=lambda:1e12  # Finite shrinking candidate pool, continue to local convergence.
if __name__=='__main__':main()
