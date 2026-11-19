"""Budgeted, resumable positive-only sequential additions; XGBoost only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import argparse,importlib.util,json,os,subprocess,sys,time,traceback
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('overnight_frozen_fit_engine',ROOT/'models/xgb34_forward_single_drop/run_drop.py')
core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core);core.HERE=HERE
read=core.read;write=core.write;sha=core.sha

def atomic(path,value):
    target=Path(path);temp=target.with_suffix(target.suffix+'.tmp');write(temp,value);os.replace(temp,target)
def state():return read(HERE/'state.json')
def now():return pd.Timestamp.now(tz='UTC')
def remaining():return (pd.Timestamp(read(HERE/'plan.json')['dispatch_deadline_utc'])-now()).total_seconds()
def feature_check(folder):
    assert read(folder/'qa/features.json')['all_passed']
    for p,h in read(folder/'feature_manifest.json')['hashes'].items():assert sha(ROOT/p)==h,p
def check():
    core.check();feature_check(HERE)
    if (HERE/'batch2/feature_manifest.json').exists():feature_check(HERE/'batch2')
def progress(stage,**extra):
    s=state();atomic(HERE/'progress.json',dict(stage=stage,batch=s.get('batch'),round=s.get('round'),completed_fits=len(list((HERE/'runs').glob('*/result.json'))),
        current_inputs=len(s['baseline']['features']),selected_additions=s['accepted'],last_complete_score=s['baseline']['pooled']['utility'],updated_utc=core.engine.stamp(),**extra))

def prepare():
    (HERE/'runs').mkdir(exist_ok=True);(HERE/'rounds').mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():check();return
    feature_check(HERE);source=ROOT/'models/xgb33_conditional_drop'
    assert read(source/'qa/completion.json')['all_passed']
    p0=read(source/'protocol.json');b=read(source/'selected_model.json')['model']
    assert len(b['features'])==32 and b['pooled']['utility']==255625
    assert set(['personal_amt_rank','peer__lcnt_category_7d']).isdisjoint(b['features'])
    candidate=next(c for c in p0['candidates'] if c['features']==b['features'])
    core.engine.initialize();core.P=p0;core.HERE=source;old=core.engine.validate;core.engine.validate=core.validate
    try:
        core.check();baseline=core.engine.policy_result(p0['config'],'forward_oof',candidate['jobs'],candidate['aliases'])
        assert baseline['folds']==b['folds'] and baseline['pooled']==b['pooled']
    finally:core.engine.validate=old;core.HERE=HERE
    baseline.update(features=b['features'],source='models/xgb33_conditional_drop/selected_model.json',baseline_added=[])
    first=read(HERE/'feature_catalog.json')['retained']
    spec2=importlib.util.spec_from_file_location('overnight_batch2_catalog',HERE/'batch2/features.py');f2=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(f2)
    second=[dict(**s,path=str(HERE/'batch2/columns'/f"{s['name']}.npy"),dtype='float32',categorical=False) for s in f2.catalog()]
    p={k:p0[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns','config']}
    p['columns'].update({s['name']:s for s in first+second})
    p.update(initial_features=b['features'],initial_baseline=baseline,workers=6,threads=4,
        batches=[dict(id=1,features=[s['name'] for s in first]),dict(id=2,features=[s['name'] for s in second])],
        selection='Every candidate independently added to locked current winner. Rank pooled score on common2024Q4/2025Q1/2025Q2. Add highest strictly positive gain (ties alphabetical); next round ONLY remaining positive candidates from just-completed round. No positive => next audited batch. No automatic merging.',
        evaluation='Fixed depth5/800/LR.05/lambda10/child1/unweighted/seed7406. Five strict prefix fits reused across three outer blocks; each candidate recalibrates thresholds on earlier prefix blocks. Aux metrics and2/3wins flag are displayed, not vetoes.',
        budget='Finite declared batches, stop on convergence/exhaustion or dispatch deadline; drain active fits before hard limit. Incomplete round never promotes winner.',
        limitations='Adaptive repeated feature/threshold/method selection on historically observed development months, not an untouched test. No test-driven features or guarantees of leaderboard gain.')
    write(HERE/'protocol.json',p)
    paths=[Path(__file__),HERE/'plan.json',HERE/'protocol.json',HERE/'features.py',HERE/'prepare_features.py',HERE/'batch2/features.py',HERE/'batch2/prepare_batch2.py',
        ROOT/'models/xgb34_forward_single_drop/run_drop.py',source/'protocol.json',source/'selected_model.json',source/'qa/completion.json']
    for j in candidate['jobs']:paths += [source/'runs'/j['run_id']/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    hashes={**read(source/'manifest.json')['hashes'],**{path.relative_to(ROOT).as_posix():sha(path) for path in paths}}
    write(HERE/'manifest.json',dict(hashes=hashes))
    atomic(HERE/'state.json',dict(status='running',batch=1,round=0,baseline=baseline,accepted=[],pool=p['batches'][0]['features'],completed_rounds=[],started_utc=core.engine.stamp()))
    write(HERE/'qa/preflight.json',dict(all_passed=True,baseline_exact_score=255625,initial_inputs=32,first_batch_features=len(first),second_batch_declared=len(second),
        first_round_fits=5*len(first),baseline_reused_fits=5,workers=6,threads=4,no_test=True))
    progress('prepared; all source and feature QA passed')

def make_round(s):
    path=HERE/'rounds'/f"round{s['round']:03d}.json"
    if path.exists():
        plan=read(path);assert plan['baseline']['features']==s['baseline']['features'] and plan['pool']==s['pool'];return plan
    jobs=[];candidates=[]
    for index,feature in enumerate(s['pool']):
        assert feature not in s['baseline']['features'];cid=f"r{s['round']:03d}_c{index:03d}";features=s['baseline']['features']+[feature];js=[];aliases={}
        for k in range(1,6):
            split=dict(kind='prefix',k=k);job=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=None,added=feature,features=features,
                config=core.P['config'],spec=split,split_sha256=core.engine.split_key(split))
            js.append(job);aliases[json.dumps(split,sort_keys=True)]=job['run_id']
            folder=HERE/'runs'/job['run_id'];folder.mkdir(exist_ok=True);probe=folder/'.probe';probe.write_text('ok');probe.unlink()
        candidates.append(dict(id=cid,added=feature,features=features,jobs=js,aliases=aliases));jobs+=js
    plan=dict(round=s['round'],batch=s['batch'],baseline=s['baseline'],pool=s['pool'],jobs=jobs,candidates=candidates,created_utc=core.engine.stamp())
    write(path,plan);return plan

def train(plan):
    pending=[]
    for job in plan['jobs']:
        if (HERE/'runs'/job['run_id']/'result.json').exists():core.validate(job)
        else:pending.append(job)
    todo=iter(pending);running={};exhausted=False
    progress('training; frozen round',round_total_fits=len(plan['jobs']),round_pending_fits=len(pending))
    # Bound the dispatch queue so the time budget can stop new work cleanly.
    with ProcessPoolExecutor(max_workers=6,initializer=core.initialize) as pool:
        while True:
            while len(running)<6 and not exhausted and remaining()>120:
                job=next(todo,None)
                if job is None:exhausted=True;break
                running[pool.submit(core.fit_job,job)]=job
            if not running:break
            done,_=wait(running,timeout=30,return_when=FIRST_COMPLETED)
            for future in done:
                job=running.pop(future);result=future.result();print('FIT_COMPLETE',*result,flush=True)
                progress('training; frozen round',round_total_fits=len(plan['jobs']))
            atomic(HERE/'heartbeat.json',dict(updated_utc=core.engine.stamp(),active_fits=len(running),round=plan['round'],dispatch_seconds_remaining=remaining()))
    return all((HERE/'runs'/j['run_id']/'result.json').exists() for j in plan['jobs'])

def evaluate_round(plan):
    check();old=core.engine.validate;core.engine.validate=core.validate;rows=[]
    try:
        for candidate in plan['candidates']:
            r=core.engine.policy_result(core.P['config'],'forward_oof',candidate['jobs'],candidate['aliases'])
            gains=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(r['folds'],plan['baseline']['folds'])]
            r.update(added=candidate['added'],features=candidate['features'],candidate_id=candidate['id'],
                gain=r['pooled']['utility']-plan['baseline']['pooled']['utility'],outer_score_gains=gains,positive_blocks=sum(v>0 for v in gains),
                source_round=plan['round'],jobs=candidate['jobs'],aliases=candidate['aliases'])
            rows.append(r)
    finally:core.engine.validate=old
    rows.sort(key=lambda r:(-r['pooled']['utility'],r['added']))
    write(HERE/'rounds'/f"round{plan['round']:03d}_results.json",rows)
    write(HERE/'qa'/f"round{plan['round']:03d}.json",dict(all_passed=True,candidates=len(rows),fits=len(plan['jobs']),native_parameters_hashes_IDs_verified=True,thresholds_prior_only=True))
    return rows

def next_batch(s):
    if s['batch']>=len(core.P['batches']):return False
    if remaining()<1800:return False
    target=HERE/'batch2'
    if not (target/'feature_manifest.json').exists():
        progress('building and auditing second feature batch')
        with (target/'feature_preparation.log').open('a',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u',str(target/'prepare_batch2.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    feature_check(target);available=read(target/'feature_catalog.json')['retained'];assert all(f['name'] in core.P['columns'] for f in available)
    s['batch']=2;s['pool']=[f['name'] for f in available if f['name'] not in s['baseline']['features']]
    atomic(HERE/'state.json',s);return bool(s['pool'])

def finish(reason):
    check();s=state();s.update(status='complete',stop_reason=reason,completed_utc=core.engine.stamp());atomic(HERE/'state.json',s)
    write(HERE/'selected_model.json',dict(model=s['baseline'],accepted=s['accepted'],initial_score=255625,gain=s['baseline']['pooled']['utility']-255625,
        basis=core.P['selection'],no_new_public_score=True))
    lines=['# XGBoost 自主特征迭代总结','',f"停止原因：{reason}。固定初始32项、depth5/800/LR.05/lambda10/child1、未加权。起始pooled开发score255625。",'',
        '|轮次|批次|已完整比较候选|选入项|本轮增益|累计score|','|---|---|---:|---|---:|---:|']
    for r in s['completed_rounds']:lines.append(f"|{r['round']}|{r['batch']}|{r['candidates']}|{r['winner'] or '无正收益'}|{r['gain']:+}|{r['score']}|")
    lines+=['',f"最终已完整验证输入数：{len(s['baseline']['features'])}；score：{s['baseline']['pooled']['utility']}，相对初始+{s['baseline']['pooled']['utility']-255625}。",'',
        '每轮独立单加，只选最高严格正增益，然后仅复测其余本轮正收益变量；没有将单项收益机械合并。所有外层ID与原前推规则相同，阈值仅由更早前推预测选择。没有独立盲测；候选、阈值与历史月份反复选择，本地提分不保证公开/隐藏榜提分。未完成轮不参与选优，不自动预测或提交。每轮完整指标、逐期增益、候选参数与来源在rounds/；特征定义与QA在FEATURE_AUDIT.md及batch2/。']
    (HERE/'FINAL.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    timings=[]
    for path in (HERE/'runs').glob('*/result.json'):
        r=read(path);timings.append(dict(run_id=r['job']['run_id'],added=r['job']['added'],training_seconds=r['training_seconds'],inference_seconds=r['inference_seconds']))
    pd.DataFrame(timings).to_csv(HERE/'timings.csv',index=False)
    write(HERE/'qa/completion.json',dict(all_passed=True,completed_rounds=len(s['completed_rounds']),successful_fits=len(timings),incomplete_round_excluded=reason=='TIME_BUDGET',sources_and_features_unchanged=True,no_official_test=True))
    progress('complete; final QA passed',stop_reason=reason)
    ctx=read(HERE/'execution_context.json');ctx.update(status='complete; final QA passed',stop_reason=reason,completed_utc=core.engine.stamp());atomic(HERE/'execution_context.json',ctx)
    note=f"\n\n## Overnight XGB feature campaign complete\n\nmodels/xgb_overnight_features/FINAL.md; stop={reason}; completed rounds={len(s['completed_rounds'])}; accepted={s['accepted']}; final inputs={len(s['baseline']['features'])}; local common-future score={s['baseline']['pooled']['utility']}. QA passed, no official-test inference/upload/read/push/native weights. Do not restart completed controller.\n"
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md',ROOT/'README.md',ROOT/'models/README.md',ROOT/'docs/FEATURE_TIERS.md']:
        with path.open('a',encoding='utf-8') as f:f.write(note)
    print('CAMPAIGN_COMPLETE',reason,flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        prepare();core.initialize();check()
        if state()['status']=='complete':return
        while True:
            s=state()
            if remaining()<=120:finish('TIME_BUDGET');return
            if not s['pool']:
                if not next_batch(s):finish('BATCHES_EXHAUSTED' if s['batch']==2 else 'TIME_BUDGET');return
                s=state()
            plan=make_round(s)
            if not train(plan):finish('TIME_BUDGET');return
            rows=evaluate_round(plan);positive=[r for r in rows if r['gain']>0];winner=positive[0] if positive else None
            if winner:
                s['baseline']=winner;s['accepted'].append(winner['added']);s['pool']=[r['added'] for r in positive[1:]]
            else:s['pool']=[]
            s['completed_rounds'].append(dict(round=s['round'],batch=s['batch'],candidates=len(rows),winner=winner['added'] if winner else None,gain=winner['gain'] if winner else 0,score=s['baseline']['pooled']['utility'],positive_candidates=len(positive)))
            s['round']+=1;atomic(HERE/'state.json',s)
            write(HERE/'selected_model.json',dict(model=s['baseline'],accepted=s['accepted'],gain=s['baseline']['pooled']['utility']-255625,no_new_public_score=True,interim=True))
            print('ROUND_QA_COMPLETE',s['round']-1,flush=True);progress('round complete; winner locked before next round')
    except Exception:
        atomic(HERE/'failure.json',dict(time_utc=core.engine.stamp(),traceback=traceback.format_exc(),successful_fits_preserved=True));progress('failed; checkpoint retained');raise
    finally:(HERE/'pipeline.lock').unlink(missing_ok=True)

if __name__=='__main__':main()
