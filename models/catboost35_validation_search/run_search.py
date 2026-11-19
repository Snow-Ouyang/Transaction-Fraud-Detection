"""Fixed pruned34: compare training/calibration policies on common future blocks,
then a bounded parameter screen under the selected policy. No official test use.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,gc,hashlib,json,os,sys,time,traceback
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'models/core_baseline'))
sys.path.insert(0,str(ROOT/'models/capacity_comparison'))
from run_core import write_json,sha256,select_threshold,evaluate,check_cost_logic
from model_io import make_model,parameters,schema_for,transform
from sklearn.model_selection import StratifiedKFold

META=None
POLICIES=['last_month_leave_out','last_month_refit','blocked_oof','forward_oof','stratified_oof']


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def stamp():return pd.Timestamp.now(tz='UTC').isoformat()


def initialize():
    global META
    source=ROOT/'models/block_feature_selection/columns'
    META={k:np.load(source/f'{k}.npy',mmap_mode='r') for k in ['ID','y','fold']}
    META['month']=np.load(HERE/'month.npy',mmap_mode='r')
    META['random']={k:np.load(HERE/f'stratified_{k}.npy',mmap_mode='r') for k in [3,4,5]}


def masks(spec):
    block=META['fold'];kind=spec['kind'];k=spec['k']
    if kind=='prefix':return block<k,block==k
    if kind=='leave_block':return (block<k)&(block!=spec['j']),block==spec['j']
    if kind=='random':
        f=META['random'][k];return (f>=0)&(f!=spec['j']),f==spec['j']
    assert kind=='precal'
    m=3*k-1;return META['month']<m,(META['month']==m)|(block==k)


def specs(policy,k):
    if policy=='last_month_leave_out':return [dict(kind='precal',k=k)]
    if policy=='last_month_refit':return [dict(kind='precal',k=k),dict(kind='prefix',k=k)]
    if policy=='blocked_oof':return [dict(kind='prefix',k=k)]+[dict(kind='leave_block',k=k,j=j) for j in range(k)]
    if policy=='forward_oof':return [dict(kind='prefix',k=j) for j in range(1,k+1)]
    assert policy=='stratified_oof'
    return [dict(kind='prefix',k=k)]+[dict(kind='random',k=k,j=j) for j in range(6)]


def split_key(spec):
    fit,score=masks(spec)
    return hashlib.sha256(META['ID'][fit].tobytes()+b'|'+META['ID'][score].tobytes()).hexdigest()


def jobs_for(config,policies):
    jobs={};aliases={}
    for policy in policies:
        for k in [3,4,5]:
            for spec in specs(policy,k):
                key=split_key(spec);rid=config['id']+'__'+key[:16]
                jobs.setdefault(rid,dict(run_id=rid,config=config,spec=spec,split_sha256=key))
                aliases[json.dumps(spec,sort_keys=True)]=rid
    return list(jobs.values()),aliases


def progress(stage,**extra):
    write_json(HERE/'progress.json',dict(stage=stage,completed_new_fits=len(list((HERE/'runs').glob('*/result.json'))),updated_utc=stamp(),**extra))


def prepare():
    if (HERE/'manifest.json').exists():check();return
    HERE.mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True)
    import shutil
    old=ROOT/'models/catboost35_training_search';original=read(old/'protocol.json');baseline=read(old/'baseline.json');assert len(baseline['features'])==35 and baseline['pooled']['utility']==259850
    for name in ['month.npy','stratified_3.npy','stratified_4.npy','stratified_5.npy']:shutil.copyfile(ROOT/'models/xgb34_training_search'/name,HERE/name)
    initialize();config=dict(baseline['config']);config['id']='BASE'
    p={k:original[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns']};p.update(features=baseline['features'],base_config=config,workers=6,threads_per_fit=4,candidates=[],selection='highest pooled chronological score; no hidden veto; local development only',baseline=baseline,reused={})
    changes=[('depth8_800',dict(depth=8,iterations=800)),('depth7_800',dict(depth=7,iterations=800)),('depth8_600',dict(depth=8,iterations=600)),('depth6_600',dict(depth=6,iterations=600)),('l2_10',dict(l2_leaf_reg=10)),('l2_60',dict(l2_leaf_reg=60))]
    p['candidates']=[dict(config={**config,**patch,'id':name},changed=patch) for name,patch in changes]
    jobs,aliases=jobs_for(config,POLICIES);p['policy_jobs']=jobs;p['policy_aliases']=aliases
    for j in jobs:
        if j['spec']['kind']=='prefix':
            k=j['spec']['k'];oldj=next(z for z in baseline['jobs'] if z['spec']['k']==k);folder=ROOT/'models/catboost_postprune_additions/runs'/oldj['run_id'];r=read(folder/'result.json');assert r['job']==oldj and r['parameters']==parameters(p,'catboost',config) and sha256(folder/'scores.npz')==r['score_sha256'];p['reused'][j['run_id']]=folder.relative_to(ROOT).as_posix()
    # Reuse already successful same-parameter prefix folds from stopped run, if selected policy needs them.
    p['prior_parameter_fits']={}
    for q in (old/'runs').glob('*/result.json'):
        r=read(q);j=r['job'];p['prior_parameter_fits'][j['run_id']]=str(q.parent.relative_to(ROOT))
    write_json(HERE/'protocol.json',p)
    paths=[Path(__file__),HERE/'protocol.json',old/'baseline.json']+[HERE/x for x in ['month.npy','stratified_3.npy','stratified_4.npy','stratified_5.npy']]+[ROOT/'models/block_feature_selection/columns'/f'{x}.npy' for x in ['ID','y','fold']]+[Path(p['columns'][c]['path']) for c in p['features']]
    for folder in p['reused'].values():paths += [ROOT/folder/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    write_json(HERE/'manifest.json',dict(hashes={q.relative_to(ROOT).as_posix():sha256(q) for q in dict.fromkeys(paths)}));write_json(HERE/'qa/preflight.json',dict(all_passed=True,inputs=35,baseline_score=259850,policies=5,policy_jobs=len(jobs),reused_prefixes=len(p['reused']),no_test=True));progress('policy preflight passed',policy_new_fits=len(jobs)-len(p['reused']))

def check():
    for name,h in read(HERE/'manifest.json')['hashes'].items():assert sha256(ROOT/name)==h,name
    check_cost_logic()


def folder_for(job):
    p=read(HERE/'protocol.json')
    reuse=read(HERE/'protocol_runtime_reuse.json') if (HERE/'protocol_runtime_reuse.json').exists() else p['reused'];return ROOT/reuse[job['run_id']] if job['run_id'] in reuse else HERE/'runs'/job['run_id']


def validate(job):
    p=read(HERE/'protocol.json');folder=folder_for(job);r=read(folder/'result.json');a=np.load(folder/'scores.npz');fit,score=masks(job['spec']);assert r['parameters']==parameters(p,'catboost',job['config'])
    reuse=read(HERE/'protocol_runtime_reuse.json') if (HERE/'protocol_runtime_reuse.json').exists() else p['reused']
    if job['run_id'] not in reuse:assert r['job']==job
    assert r['fit_n']==int(fit.sum());np.testing.assert_array_equal(a['ID'],META['ID'][score]);assert r['score_sha256']==sha256(folder/'scores.npz') and r['schema_sha256']==sha256(folder/'schema.json') and r['native_sha256']==sha256(folder/'native_parameters.json')
    schema=read(folder/'schema.json');assert schema['features']==p['features'];assert set(schema['categorical'])==set(p['features'])&set(p['categorical_features'])
    for c,levels in schema['categorical'].items():assert levels==sorted(pd.Series(np.load(p['columns'][c]['path'],mmap_mode='r')[fit]).astype(str).unique().tolist())
    assert np.isfinite(a['score']).all() and ((a['score']>=0)&(a['score']<=1)).all();native=read(folder/'native_parameters.json');expected=parameters(p,'catboost',job['config'])
    for key in ['depth','iterations','l2_leaf_reg','learning_rate']:assert np.isclose(native[key],expected[key],rtol=1e-6)
    assert native['random_seed']==p['seed'] and native['boosting_type']=='Plain' and r.get('tree_count',native['iterations'])==expected['iterations'];actual=r.get('actual_constructor',r['parameters']);assert actual['thread_count']==4 and actual['has_time'] is True and actual['counter_calc_method']=='SkipTest';assert native.get('class_weights',[]) in [[],[1,1]]
    return pd.Series(a['score'],index=np.flatnonzero(score)),r

def fit_job(job):
    p=read(HERE/'protocol.json');folder=HERE/'runs'/job['run_id'];folder.mkdir(exist_ok=True)
    reuse=read(HERE/'protocol_runtime_reuse.json') if (HERE/'protocol_runtime_reuse.json').exists() else p['reused']
    if job['run_id'] in reuse or (folder/'result.json').exists():validate(job);return job['run_id'],'reused'
    start=time.perf_counter();started=stamp();fit,score=masks(job['spec']);frame=pd.DataFrame({c:np.load(p['columns'][c]['path'],mmap_mode='r') for c in p['features']},copy=False);f=frame.loc[fit];d=frame.loc[score];schema=schema_for(f,p['features'],p['categorical_features']);x=transform(f,schema,'catboost');xd=transform(d,schema,'catboost');model=make_model(p,'catboost',job['config'],p['features']);model.set_params(verbose=False);actual=model.get_params();tick=time.perf_counter();model.fit(x,META['y'][fit]);training=time.perf_counter()-tick;tick=time.perf_counter();prob=model.predict_proba(xd)[:,1].astype('float64');inference=time.perf_counter()-tick
    np.savez_compressed(folder/'scores.npz',ID=META['ID'][score],score=prob);write_json(folder/'schema.json',schema);write_json(folder/'native_parameters.json',model.get_all_params());write_json(folder/'result.json',dict(job=job,parameters=parameters(p,'catboost',job['config']),actual_constructor=actual,tree_count=model.tree_count_,fit_n=int(fit.sum()),score_n=int(score.sum()),score_sha256=sha256(folder/'scores.npz'),schema_sha256=sha256(folder/'schema.json'),native_sha256=sha256(folder/'native_parameters.json'),training_seconds=training,inference_seconds=inference,fold_wall_seconds=time.perf_counter()-start,started_utc=started,ended_utc=stamp()));validate(job);del model,frame,f,d,x,xd;gc.collect();return job['run_id'],'trained'

def train(jobs,stage):
    p=read(HERE/'protocol.json');pending=[]
    for j in jobs:
        reuse=read(HERE/'protocol_runtime_reuse.json') if (HERE/'protocol_runtime_reuse.json').exists() else p['reused']
        if j['run_id'] in reuse or (HERE/'runs'/j['run_id']/'result.json').exists():validate(j)
        else:
            folder=HERE/'runs'/j['run_id'];folder.mkdir(exist_ok=True);probe=folder/'.write_probe';probe.write_text('directoryQA');probe.unlink();pending.append(j)
    progress(stage,phase_models=len(jobs),pending_at_start=len(pending))
    with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
        for future in as_completed([pool.submit(fit_job,j) for j in pending]):
            print('MODEL_COMPLETE',*future.result(),flush=True);progress(stage,phase_models=len(jobs))


def policy_result(config,policy,jobs,aliases):
    byid={j['run_id']:j for j in jobs};folds=[];all_y=[];all_p=[];all_dec=[]
    def load(spec):return validate(byid[aliases[json.dumps(spec,sort_keys=True)]])[0]
    for k in [3,4,5]:
        if policy.startswith('last_month'):
            pred=load(dict(kind='precal',k=k));ci=pred.index[META['month'][pred.index]==3*k-1];cal=pred.loc[ci].to_numpy()
            dev=pred.loc[np.flatnonzero(META['fold']==k)] if policy=='last_month_leave_out' else load(dict(kind='prefix',k=k))
        else:
            if policy=='blocked_oof':parts=[load(dict(kind='leave_block',k=k,j=j)) for j in range(k)]
            elif policy=='forward_oof':parts=[load(dict(kind='prefix',k=j)) for j in range(1,k)]
            else:parts=[load(dict(kind='random',k=k,j=j)) for j in range(6)]
            pred=pd.concat(parts).sort_index();assert pred.index.is_unique;ci=pred.index.to_numpy();cal=pred.to_numpy();dev=load(dict(kind='prefix',k=k))
        di=dev.index.to_numpy();assert (META['fold'][ci]<k).all() and (META['fold'][di]==k).all()
        np.testing.assert_array_equal(di,np.flatnonzero(META['fold']==k))
        choice=select_threshold(META['y'][ci],cal);metrics=evaluate(META['y'][di],dev.to_numpy(),choice['threshold'])
        folds.append(dict(outer_block=k,threshold_choice=choice,calibration_n=len(ci),development_n=len(di),metrics=metrics,
            calibration_ID_sha256=hashlib.sha256(META['ID'][ci].tobytes()).hexdigest(),development_ID_sha256=hashlib.sha256(META['ID'][di].tobytes()).hexdigest()))
        all_y.append(META['y'][di]);all_p.append(dev.to_numpy());all_dec.append(dev.to_numpy()>=choice['threshold'])
    y=np.concatenate(all_y);prob=np.concatenate(all_p);dec=np.concatenate(all_dec)
    pooled=evaluate(y,prob,.5);confusion=evaluate(y,dec.astype(float),.5)
    for key,value in confusion.items():
        if key not in ['threshold','average_precision','roc_auc','logloss','brier_score']:pooled[key]=value
    pooled['threshold']=None;assert pooled['utility']==sum(r['metrics']['utility'] for r in folds)
    return dict(config=config,policy=policy,folds=folds,pooled=pooled,equal_outer_mean_per10000=float(np.mean([f['metrics']['utility_per_10000'] for f in folds])))


def summarize_policy():
    p=read(HERE/'protocol.json');rows=[policy_result(p['base_config'],method,p['policy_jobs'],p['policy_aliases']) for method in POLICIES]
    rows.sort(key=lambda r:(-r['pooled']['utility'],POLICIES.index(r['policy'])))
    write_json(HERE/'policy_results.json',rows)
    write_json(HERE/'qa/policy.json',dict(all_passed=True,methods=5,common_outer_IDs_verified=True,thresholds_use_prior_only=True,all35_fits_verified=True))
    lock=dict(policy=rows[0]['policy'],reference=rows[0],jobs=[],aliases={},source_policy_results_sha256=sha256(HERE/'policy_results.json'))
    for candidate in p['candidates']:
        jobs,aliases=jobs_for(candidate['config'],[lock['policy']]);lock['jobs']+=jobs;lock['aliases'][candidate['config']['id']]=aliases
    for j in lock['jobs']:
        if j['spec']['kind']=='prefix':
            key=j['config']['id']+'_'+str(j['spec']['k']);folder=p['prior_parameter_fits'].get(key)
            if folder:
                r=read(ROOT/folder/'result.json');fit,score=masks(j['spec']);a=np.load(ROOT/folder/'scores.npz')
                if r['fit_n']==int(fit.sum()) and r['parameters']==parameters(p,'catboost',j['config']) and np.array_equal(a['ID'],META['ID'][score]) and sha256(ROOT/folder/'scores.npz')==r['score_sha256']:p['reused'][j['run_id']]=folder
    write_json(HERE/'protocol_runtime_reuse.json',p['reused'])
    lock['new_param_fits']=sum(j['run_id'] not in p['reused'] for j in lock['jobs'])
    path=HERE/'parameter_lock.json'
    if path.exists():assert read(path)==lock
    else:write_json(path,lock)
    return lock


def finish(lock):
    p=read(HERE/'protocol.json');rows=[]
    for c in p['candidates']:
        jobs=[j for j in lock['jobs'] if j['config']['id']==c['config']['id']]
        r=policy_result(c['config'],lock['policy'],jobs,lock['aliases'][c['config']['id']])
        r['gain_vs_selected_policy_baseline']=r['pooled']['utility']-lock['reference']['pooled']['utility']
        r['outer_score_gains']=[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(r['folds'],lock['reference']['folds'])]
        rows.append(r)
    rows.sort(key=lambda r:(-r['pooled']['utility'],r['config']['id']))
    best=sorted([lock['reference']]+rows,key=lambda r:(-r['pooled']['utility'],r['config']['id']!='BASE',r['config']['id']))[0]
    write_json(HERE/'parameter_results.json',rows);write_json(HERE/'selected_model.json',dict(model=best,basis=p['selection'],no_new_public_score=True))
    timing=[]
    for j in p['policy_jobs']+lock['jobs']:
        _,record=validate(j);timing.append(dict(run_id=j['run_id'],config_id=j['config']['id'],kind=j['spec']['kind'],reused=j['run_id'] in p['reused'],
            training_seconds=record['training_seconds'],inference_seconds=record['inference_seconds'],started_utc=record['started_utc'],ended_utc=record['ended_utc']))
    pd.DataFrame(timing).to_csv(HERE/'timings.csv',index=False)
    lines=['# CatBoost35：训练/校准流程与参数比较','','所有数字在相同2024Q4/2025Q1/2025Q2外层评估；非原全18月OOF485910的同口径，不与其直接比绝对分数。输入始终34项。','',
        '|流程|共同后续区间总score|等块均值/万笔|TP|FP|FN|','|---|---:|---:|---:|---:|---:|']
    for r in read(HERE/'policy_results.json'):
        m=r['pooled'];lines.append(f"|{r['policy']}|{m['utility']}|{r['equal_outer_mean_per10000']:.2f}|{m['TP']}|{m['FP']}|{m['FN']}|")
    lines+=['',f"选中本轮诊断流程：{lock['policy']}。",'','|参数配置|score|相对该流程基线|三块分数增益|','|---|---:|---:|---|']
    for r in rows:lines.append(f"|{r['config']['id']}|{r['pooled']['utility']}|{r['gain_vs_selected_policy_baseline']:+}|{r['outer_score_gains']}|")
    lines+=['',f"本轮最高已测：流程{best['policy']}，参数{best['config']}，共同外层score={best['pooled']['utility']}。",'',
        'OOF在多数流程中只改变阈值来源，全部历史fit模型概率共享；最近月留出与refit才直接改变训练标签范围。历史分块内层只有3/4/5块，不冒充都为原六块。共同外层未参与对应模型fit/阈值选择，但特征和这些月份之前都被反复查看，且本轮方法/参数依此选择，不能声称新盲测或无偏最终性能。未读取official test、生成提交、查分或push。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');check()
    write_json(HERE/'qa/completion.json',dict(all_passed=True,inputs=35,policy_comparisons=15,parameter_configs=6,
        phase1_new_fits=len(p['policy_jobs'])-len(p['reused']),parameter_new_fits=len(lock['jobs']),total_new_fits=len(p['policy_jobs'])-len(p['reused'])+lock['new_param_fits'],no_outer_target_labels_in_fit_or_calibration=True,
        native_parameters_verified=True,no_official_test_access=True,timings_sha256=sha256(HERE/'timings.csv')))
    progress('complete; all QA passed',total_new_fits=len(p['policy_jobs'])-len(p['reused'])+lock['new_param_fits'])
    context=read(HERE/'execution_context.json') if (HERE/'execution_context.json').exists() else {};context.update(status='complete; all QA passed',completed_utc=stamp());write_json(HERE/'execution_context.json',context)
    note='\n\n## CB35 training search complete\n\nmodels/xgb34_training_search/5种流程在共同后续时间块比较、选中流程下8参数对照完成，qa/completion通过。FINDINGS/policy_results/parameter_results/selected_model/timings记录，固定精简34项、没有预设六块OOF最佳。无official test/生成提交/上传查分/push或恢复单删。\n'
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
        with path.open('a',encoding='utf-8') as handle:handle.write(note)
    print('CAMPAIGN_ALL_COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        prepare();initialize();check();p=read(HERE/'protocol.json');train(p['policy_jobs'],'fixed35 common-future policy comparison')
        check();selected=summarize_policy();print('POLICY_QA_COMPLETE; PARAMETER_STAGE_LOCKED',selected['new_param_fits'],flush=True)
        train(selected['jobs'],'fixed35 selected-policy parameter comparison');finish(selected)
    except Exception:
        write_json(HERE/'failure.json',dict(time_utc=stamp(),traceback=traceback.format_exc(),successful_fits_preserved=True));progress('failed; see failure.json');raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
