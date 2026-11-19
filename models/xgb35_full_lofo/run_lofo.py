"""All35 individual removals, ranked ascending by baseline-minus-drop score."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,importlib.util,json,os,sys,traceback
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=ROOT/'models/xgb_overnight_features'

def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

core=load('xgb35_lofo_fit_engine',ROOT/'models/xgb34_forward_single_drop/run_drop.py');core.HERE=HERE
cached=load('xgb35_lofo_cached_validator',ROOT/'models/xgb34_forward_single_drop/run_drop.py');cached.HERE=SOURCE
read=core.read;write=core.write;sha=core.sha
original_validate=core.validate

def initialize():
    core.initialize();cached.P=read(SOURCE/'protocol.json');cached.engine.initialize()

def validate(job):
    reuse=core.P['reused'].get(job['run_id'])
    if reuse is None:return original_validate(job)
    sj=reuse['source_job'];assert sj['features']==job['features'] and sj['config']==job['config'] and sj['spec']==job['spec']
    assert sj['split_sha256']==job['split_sha256']
    for f in job['features']:assert core.P['columns'][f]['path']==cached.P['columns'][f]['path']
    pred,r=cached.validate(sj);assert r['parameters']==core.engine.parameters(core.P,'xgboost',job['config'])
    return pred,r

core.validate=validate

def progress(stage):
    p=read(HERE/'protocol.json');new=len(list((HERE/'runs').glob('*/result.json')))
    write(HERE/'progress.json',dict(stage=stage,completed_new_fits=new,total_new_fits=165,reused_fits=10,total_candidate_fits=175,
        completed_candidate_fits=new+10,candidates=35,updated_utc=core.engine.stamp()))

def prepare():
    HERE.mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():core.check();return
    cached.P=read(SOURCE/'protocol.json');cached.engine.initialize();cached.check()
    assert read(SOURCE/'qa/post_run_audit.json')['all_passed']
    b=read(SOURCE/'rounds/round003.json')['baseline'];assert len(b['features'])==35 and b['pooled']['utility']==260195
    old=cached.engine.validate;cached.engine.validate=cached.validate
    try:
        baseline=cached.engine.policy_result(b['config'],'forward_oof',b['jobs'],b['aliases'])
        assert baseline['folds']==b['folds'] and baseline['pooled']==b['pooled']
    finally:cached.engine.validate=old
    r1=read(SOURCE/'rounds/round001_results.json')
    reuse_models={'nf_last5_mean_regime':next(r for r in r1 if r['added']=='nf_seq_previous_amount_z'),
        'nf_seq_previous_amount_z':read(SOURCE/'rounds/round002.json')['baseline']}
    p={k:cached.P[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns']}
    p.update(features=b['features'],config=b['config'],baseline=baseline,reused={},jobs=[],candidates=[],workers=6,threads=4,
        sorting='Ascending score_loss=baseline260195-drop_score; negative means deletion improves. Ties alphabetical. No hidden metric veto.',
        selection='All35 independent deletions, never cumulatively. Rank conditional local contributions only; no automatic feature deletion or change to public champion.',
        evaluation='Fixed35 public150005 inputs anddepth5/800/LR.05/lambda10/child1/seed7406/unweighted. Same five prefix fits and common2024Q4/2025Q1/2025Q2; thresholds chosen on earlier prefix predictions for each candidate.',
        limitations='Historically repeated selection; small loss is a noise/redundancy clue, not proof of no information, independence, or private leaderboard gain.')
    paths=[Path(__file__),SOURCE/'protocol.json',SOURCE/'rounds/round001_results.json',SOURCE/'rounds/round002.json',SOURCE/'rounds/round003.json',SOURCE/'qa/post_run_audit.json']
    for i,feature in enumerate(b['features']):
        cid=f'drop{i:02d}';kept=[c for c in b['features'] if c!=feature];jobs=[];aliases={}
        for k in range(1,6):
            spec=dict(kind='prefix',k=k);job=dict(run_id=f'{cid}__prefix{k}',candidate_id=cid,removed=feature,features=kept,config=b['config'],spec=spec,split_sha256=core.engine.split_key(spec) if core.engine.META is not None else cached.engine.split_key(spec))
            jobs.append(job);aliases[json.dumps(spec,sort_keys=True)]=job['run_id']
            folder=HERE/'runs'/job['run_id'];folder.mkdir(exist_ok=True);probe=folder/'.probe';probe.write_text('ok');probe.unlink()
            if feature in reuse_models:
                original=reuse_models[feature];assert original['features']==kept and original['config']==b['config']
                sj=next(j for j in original['jobs'] if j['spec']==spec);cached.validate(sj)
                assert sj['split_sha256']==job['split_sha256']
                p['reused'][job['run_id']]=dict(source_job=sj,source_folder=(SOURCE/'runs'/sj['run_id']).relative_to(ROOT).as_posix())
                paths += [SOURCE/'runs'/sj['run_id']/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
        p['jobs']+=jobs;p['candidates'].append(dict(id=cid,removed=feature,features=kept,jobs=jobs,aliases=aliases))
    assert len(p['jobs'])==175 and len(p['reused'])==10
    write(HERE/'protocol.json',p)
    hashes={**read(SOURCE/'manifest.json')['hashes'],**{path.relative_to(ROOT).as_posix():sha(path) for path in paths}}
    hashes[(HERE/'protocol.json').relative_to(ROOT).as_posix()]=sha(HERE/'protocol.json')
    write(HERE/'manifest.json',dict(hashes=hashes));core.check()
    write(HERE/'qa/preflight.json',dict(all_passed=True,baseline_inputs=35,baseline_score_exact=260195,candidates=35,candidate_inputs=34,
        new_fits=165,reused_candidate_fits=10,reused_baseline_fits=5,exact_ordered_features_and_parameters_and_splits=True,no_official_test=True))
    progress('prepared; all35 single removals locked')

def finish():
    core.check();p=core.P;rows=[];timings=[];old=core.engine.validate;core.engine.validate=validate
    try:
        for candidate in p['candidates']:
            r=core.engine.policy_result(p['config'],'forward_oof',candidate['jobs'],candidate['aliases'])
            base=p['baseline'];loss=base['pooled']['utility']-r['pooled']['utility']
            r.update(removed=candidate['removed'],features=candidate['features'],candidate_id=candidate['id'],score_loss=loss,gain_vs35=-loss,
                outer_score_losses=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(base['folds'],r['folds'])],
                delta_FP=r['pooled']['FP']-base['pooled']['FP'],delta_FN=r['pooled']['FN']-base['pooled']['FN'],
                reused=candidate['jobs'][0]['run_id'] in p['reused'])
            assert loss==150*r['delta_FN']+5*r['delta_FP'];rows.append(r)
            for job in candidate['jobs']:
                _,rec=validate(job);timings.append(dict(run_id=job['run_id'],removed=job['removed'],reused=job['run_id'] in p['reused'],training_seconds=rec['training_seconds'],inference_seconds=rec['inference_seconds']))
    finally:core.engine.validate=old
    rows.sort(key=lambda r:(r['score_loss'],r['removed']))
    for i,r in enumerate(rows,1):r['rank']=i
    write(HERE/'results.json',rows)
    pd.DataFrame([{k:r[k] for k in ['rank','removed','score_loss','gain_vs35','outer_score_losses','delta_FP','delta_FN','reused']}|dict(score=r['pooled']['utility']) for r in rows]).to_csv(HERE/'ranking.csv',index=False)
    pd.DataFrame(timings).to_csv(HERE/'timings.csv',index=False)
    write(HERE/'best_tested_local_candidate.json',dict(model=rows[0] if rows[0]['score_loss']<0 else p['baseline'],basis='Highest tested local score including baseline, not public promotion.',public_champion_unchanged=True))
    lines=['# 当前公开最佳35项：完整单删排名','','基线score260195。按score下降=基线−删除后score从小到大排列，负值表示删后提分。每行独立删除一项，不累积；原参数和前推评价保持。','',
        '|排名|删除变量|score下降|删除后score|三个时期下降|FP变化|FN变化|复用|','|---:|---|---:|---:|---|---:|---:|---|']
    for r in rows:lines.append(f"|{r['rank']}|{r['removed']}|{r['score_loss']:+}|{r['pooled']['utility']}|{r['outer_score_losses']}|{r['delta_FP']:+}|{r['delta_FN']:+}|{r['reused']}|")
    lines+=['','FP/FN变化为删后减基线，正数表示增加。条件loss=150×FN变化+5×FP变化。删除后提分、近零或小损失可作噪音/冗余线索；不能认定变量无信息，也不能机械合并删除。辅助指标不作隐藏否决，完整AP/AUC/logloss等见results.json。','',
        '所有35项完整比较，源/参数/概率/ID/schema/hash及阈值复核。两个成功单删分支10fold精确复用，其余165新拟合；公开35项150005不变。历史月份反复使用，不是独立泛化验证，无新官方test预测、Kaggle提交/查分、push、HPO、权重或封存。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,candidates=35,new_fits=165,reused_candidate_fits=10,all175_candidate_fits_verified=True,
        ascending_score_loss_verified=True,unchanged_native_parameters=True,prior_only_thresholds=True,common_outer_IDs=True,no_official_test=True))
    progress('complete; all35 ranked and QA passed');ctx=read(HERE/'execution_context.json');ctx.update(status='complete; all35 ranked and QA passed',completed_utc=core.engine.stamp());write(HERE/'execution_context.json',ctx)
    note='\n\nPublic35 full LOFO complete:models/xgb35_full_lofo/FINDINGS.md/results.json/ranking.csv;35 independent removals ranked ascending score loss,165 new+10 reused fits andQA passed. No auto deletion, predictions or public promotion.\n'
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
        with path.open('a',encoding='utf-8') as f:f.write(note)
    print('ALL35_LOFO_COMPLETE; RANKING_QA_PASSED',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    fd=os.open(HERE/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        prepare();initialize();core.check();pending=[]
        for job in core.P['jobs']:
            if job['run_id'] in core.P['reused'] or (HERE/'runs'/job['run_id']/'result.json').exists():validate(job)
            else:pending.append(job)
        progress('running all35 single removals')
        with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
            for future in as_completed([pool.submit(core.fit_job,j) for j in pending]):
                print('FIT_COMPLETE',*future.result(),flush=True);progress('running all35 single removals')
        finish()
    except Exception:
        write(HERE/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True,time_utc=core.engine.stamp()));progress('failed; checkpoints retained');raise
    finally:(HERE/'pipeline.lock').unlink(missing_ok=True)

if __name__=='__main__':main()
