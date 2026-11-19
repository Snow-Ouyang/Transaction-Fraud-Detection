"""Budgeted >=200-score greedy additions, full causal QA and dynamic screens."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import argparse,importlib.util,json,os,subprocess,sys,time,traceback
import numpy as np
import pandas as pd
from features import catalog
from prepare_batch import associations

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=ROOT/'models/xgb29_behavior_campaign'
spec=importlib.util.spec_from_file_location('error_driven_single_add_base_engine',ROOT/'models/xgb_overnight_features/run_campaign.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
c.HERE=HERE;c.core.HERE=HERE
read=c.read;write=c.write;sha=c.sha;atomic=c.atomic

def remaining():return (pd.Timestamp(read(HERE/'plan.json')['dispatch_deadline_utc'])-c.now()).total_seconds()
def hard_remaining():return (pd.Timestamp(read(HERE/'plan.json')['hard_training_deadline_utc'])-c.now()).total_seconds()
def check():
    c.core.check()
    for target in sorted(HERE.glob('batch*')):
        if (target/'feature_manifest.json').exists():c.feature_check(target)

def prepare():
    for name in ['qa','runs','rounds']:(HERE/name).mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():check();return
    assert read(SOURCE/'qa/post_run_audit.json')['all_passed']
    for folder in SOURCE.glob('batch*'):
        if (folder/'feature_manifest.json').exists():c.feature_check(folder)
    p0=read(SOURCE/'protocol.json');b=read(SOURCE/'selected_model.json')['model']
    branch=dict(jobs=b['jobs'],aliases=b['aliases'])
    assert len(b['features'])==30 and b['pooled']['utility']==260755 and not branch.get('reused',False)
    c.core.P=p0;c.core.HERE=SOURCE;c.core.engine.initialize();old=c.core.engine.validate;c.core.engine.validate=c.core.validate
    try:
        c.core.check();actual=c.core.engine.policy_result(p0['config'],'forward_oof',branch['jobs'],branch['aliases'])
        assert actual['folds']==b['folds'] and actual['pooled']==b['pooled']
    finally:c.core.engine.validate=old;c.core.HERE=HERE
    b.update(jobs=branch['jobs'],aliases=branch['aliases'],source='models/xgb29_behavior_campaign/selected_model.json:accepted conditional context')
    p={k:p0[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns','config']}
    for batch in range(1,2):
        for s in catalog(batch):p['columns'][s['name']]=dict(**s,path=str(HERE/f'batch{batch}'/'columns'/f"{s['name']}.npy"),categorical=False,dtype='float32')
    p.update(initial_features=b['features'],initial_baseline=b,workers=6,threads=4,batches=[dict(id=i,specs=catalog(i)) for i in range(1,2)],
        selection='One complete independent single-add round on original30,all gains reported;highest>=200 stored onlyas researchcandidate,not production adoption. No joint,automaticfollowup or featurepool iteration.',
        evaluation='Pooled official utility on common2024Q4/2025Q1/2025Q2; five expanding prefixes; threshold selected only from earlier prefix probabilities. Seed7406/unweighted/depth5/800/LR.05/lambda10/child1 fixed.',
        correlation_gate='Any full-training absolute Pearson/Spearman or categorical eta>=.95 against current inputs excludes candidate. Recheck newly selected inputs before subsequent round. Pairwise valid observations; min10000. No labels/test.',
        limitations='Adaptive repeated use of historical months and thresholds. Local selected development gains are not independent or public/hidden-test evidence. Existing peer predictor retains its historical semantics; new contexts exclude entire current second.')
    write(HERE/'protocol.json',p)
    paths=[Path(__file__),HERE/'features.py',HERE/'prepare_batch.py',HERE/'audit_completion.py',HERE/'plan.json',HERE/'protocol.json',SOURCE/'protocol.json',SOURCE/'selected_model.json',SOURCE/'qa/post_run_audit.json',ROOT/'models/xgb_overnight_features/run_campaign.py']
    for job in branch['jobs']:paths += [SOURCE/'runs'/job['run_id']/name for name in ['result.json','scores.npz','schema.json','native_parameters.json']]
    inherited=dict(read(SOURCE/'manifest.json')['hashes'])
    for folder in SOURCE.glob('batch*'):
        if (folder/'feature_manifest.json').exists():inherited.update(read(folder/'feature_manifest.json')['hashes'])
    hashes={**inherited,**{path.relative_to(ROOT).as_posix():sha(path) for path in paths}}
    write(HERE/'manifest.json',dict(hashes=hashes));atomic(HERE/'state.json',dict(status='running',batch=0,round=0,baseline=b,accepted=[],pool=[],completed_rounds=[],completed_batches=[],started_utc=c.core.engine.stamp()))
    write(HERE/'qa/preflight.json',dict(all_passed=True,initial_inputs=30,baseline_exact_score=260755,baseline5_fits_reused=True,fixed_removed=['amount_to_past_mean','weekday','count_1h','category_mean_to_recent_mean','past_mean_amt','personal_amt_z'],minimum_acceptance_gain=200,declared_batches=1,declared_candidates=sum(len(catalog(i)) for i in range(1,2)),workers=6,threads=4,no_official_test=True))
    write(HERE/'selected_model.json',dict(model=b,accepted=[],initial_score=260755,gain=0,interim=True,no_new_public_score=True))
    c.progress('prepared;30-input baseline exactly verified')

def start_batch(s):
    if s['batch']>=1:return False
    if remaining()<1800:return False
    batch=s['batch']+1;target=HERE/f'batch{batch}';target.mkdir(exist_ok=True)
    if not (target/'baseline_snapshot.json').exists():write(target/'baseline_snapshot.json',dict(features=s['baseline']['features'],score=s['baseline']['pooled']['utility']))
    assert read(target/'baseline_snapshot.json')['features']==s['baseline']['features']
    c.progress('building and auditing next feature batch',preparing_batch=batch)
    if not (target/'feature_manifest.json').exists():
        with (target/'feature_preparation.log').open('a',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u',str(HERE/'prepare_batch.py'),'--batch',str(batch)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,hard_remaining()),check=True)
    c.feature_check(target);s['batch']=batch;s['pool']=[x['name'] for x in read(target/'feature_catalog.json')['retained']];atomic(HERE/'state.json',s)
    print('BATCH_QA_COMPLETE',batch,len(s['pool']),flush=True);return True

def rescreen(s):
    path=HERE/'rounds'/f"round{s['round']:03d}_correlation_screen.json"
    if path.exists():
        record=read(path);assert record['baseline_features']==s['baseline']['features'];s['pool']=record['passed'];return
    initial=read(HERE/f"batch{s['batch']}"/'baseline_snapshot.json')['features'];new=[f for f in s['baseline']['features'] if f not in initial]
    if new and s['pool']:
        out=pd.DataFrame({f:np.load(c.core.P['columns'][f]['path'],mmap_mode='r') for f in s['pool']});record=associations(out,new,c.core.P['columns'],[])
    else:record=dict(passed=list(s['pool']),excluded=[],records=[],threshold=.95)
    record.update(baseline_features=s['baseline']['features'],already_screened_against=initial,newly_screened_against=new)
    write(path,record);s['pool']=record['passed'];atomic(HERE/'state.json',s)

def train(plan):
    pending=[]
    for job in plan['jobs']:
        if (HERE/'runs'/job['run_id']/'result.json').exists():c.core.validate(job)
        else:pending.append(job)
    todo=iter(pending);running={};exhausted=False;pool=ProcessPoolExecutor(max_workers=6,initializer=c.core.initialize);hard_stopped=False
    try:
        while True:
            if hard_remaining()<=0:
                hard_stopped=True
                for proc in list(pool._processes.values()):
                    if proc.is_alive():proc.terminate()
                for proc in list(pool._processes.values()):proc.join(timeout=5)
                break
            while len(running)<6 and not exhausted and remaining()>0:
                job=next(todo,None)
                if job is None:exhausted=True;break
                running[pool.submit(c.core.fit_job,job)]=job
            if not running:break
            done,_=wait(running,timeout=30,return_when=FIRST_COMPLETED)
            for future in done:
                result=future.result();running.pop(future);print('FIT_COMPLETE',*result,flush=True)
            c.progress('training; frozen round',round_total_fits=len(plan['jobs']))
            atomic(HERE/'heartbeat.json',dict(updated_utc=c.core.engine.stamp(),round=plan['round'],batch=plan['batch'],active_fits=len(running),dispatch_seconds_remaining=remaining()))
    finally:pool.shutdown(wait=not hard_stopped,cancel_futures=True)
    return not hard_stopped and all((HERE/'runs'/j['run_id']/'result.json').exists() for j in plan['jobs'])

def finish(reason):
    check();s=c.state();s.update(status='complete',stop_reason=reason,completed_utc=c.core.engine.stamp());atomic(HERE/'state.json',s)
    selected=dict(model=s['baseline'],accepted=s['accepted'],initial_score=260755,gain=s['baseline']['pooled']['utility']-260755,no_new_public_score=True,production_model_unchanged=True)
    write(HERE/'selected_model.json',selected)
    lines=['# 误判驱动候选：固定30项独立单加','',f"停止原因：{reason}。起点30项260755；全部候选独立加入同一个30项基线，只进行一轮；≥200作为推荐标记，不自动合并或改变生产模型。",'',
        '|轮次|批次|候选数|选入项|最高已测增益|累计score|','|---:|---:|---:|---|---:|---:|']
    for r in s['completed_rounds']:lines.append(f"|{r['round']}|{r['batch']}|{r['candidates']}|{r['winner'] or '不选入'}|{r['gain']:+}|{r['score']}|")
    lines+=['',f"最终{len(s['baseline']['features'])}项，score{s['baseline']['pooled']['utility']}，相对本轮30项基线{selected['gain']:+}。",'',
        '本轮selected_model仅为最高达标研究候选，原30项生产模型及已提交CSV保持不变。新特征先通过全训练集相关性门槛；每项独立单加，未自动追加迭代或联合加入。未完整轮不晋级；不联合叠加单项收益。这里是反复筛选的本地开发分数，不是独立盲测或网站成绩。公开30项150945为用户报告。候选公式在DESIGN.md和features.py，每批相关性/QA在batch*，每轮逐期增益和全部指标在rounds。未生成预测或提交、未访问官方test、未调参数或权重。']
    (HERE/'FINAL.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    records=[]
    for path in (HERE/'runs').glob('*/result.json'):
        r=read(path);records.append(dict(run_id=r['job']['run_id'],added=r['job']['added'],training_seconds=r['training_seconds'],inference_seconds=r['inference_seconds']))
    pd.DataFrame(records).to_csv(HERE/'timings.csv',index=False)
    write(HERE/'qa/completion.json',dict(all_passed=True,complete_rounds=len(s['completed_rounds']),successful_fits=len(records),incomplete_round_not_selected=True,hashes_verified=True,no_official_test=True))
    c.progress('training complete; awaiting independent final audit',stop_reason=reason)
    ctx=read(HERE/'execution_context.json');ctx.update(status='training complete; awaiting audit',stop_reason=reason,completed_utc=c.core.engine.stamp());atomic(HERE/'execution_context.json',ctx)
    print('CAMPAIGN_TRAINING_COMPLETE',reason,flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        prepare();c.core.initialize();check()
        if c.state()['status']=='complete':return
        s=c.state()
        if not start_batch(s):finish('TIME_BUDGET_OR_EMPTY');return
        s=c.state();rescreen(s)
        if not s['pool']:finish('NO_CORRELATION_ELIGIBLE_CANDIDATES');return
        plan=c.make_round(s)
        if not train(plan):finish('TIME_BUDGET_INCOMPLETE_ROUND');return
        rows=c.evaluate_round(plan);best=rows[0];winner=best if best['gain']>=200 else None
        if winner:s['baseline']=winner;s['accepted'].append(winner['added'])
        s['pool']=[];s['completed_rounds'].append(dict(round=0,batch=1,candidates=len(rows),winner=winner['added'] if winner else None,gain=best['gain'],score=s['baseline']['pooled']['utility']));s['round']=1
        atomic(HERE/'state.json',s);write(HERE/'best_single_add_candidate.json',dict(model=best,gain_threshold200_met=best['gain']>=200,production_model_unchanged=True))
        print('SINGLE_ADD_ROUND_QA_COMPLETE',flush=True);finish('SINGLE_ADD_COMPLETE_NO_AUTOMATIC_ITERATION')
    except Exception:
        atomic(HERE/'failure.json',dict(time_utc=c.core.engine.stamp(),traceback=traceback.format_exc(),successful_fits_preserved=True));raise
    finally:(HERE/'pipeline.lock').unlink(missing_ok=True)

c.check=check;c.remaining=remaining
if __name__=='__main__':main()
