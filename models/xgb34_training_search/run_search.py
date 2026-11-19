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
    if (HERE/'manifest.json').exists():check();assert read(HERE/'qa/preflight.json')['all_passed'];return
    HERE.mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True)
    stage=ROOT/'models/correlation_joint_prune';assert read(stage/'qa/completion.json')['all_passed']
    prediction=ROOT/'outputs/submission_pruned34_20261024';assert read(prediction/'results.json')['all_passed']
    original=read(stage/'protocol.json');baseline=read(stage/'results.json')['xgboost'][0]
    assert len(baseline['features'])==34 and baseline['metrics']['utility']==485910
    source=ROOT/'models/block_feature_selection/columns'
    ids=np.load(source/'ID.npy');y=np.load(source/'y.npy');fold=np.load(source/'fold.npy')
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','unix_time','is_fraud']).set_index('ID').loc[ids]
    np.testing.assert_array_equal(raw.is_fraud,y)
    ts=pd.to_datetime(raw.unix_time,unit='s');month=((ts.dt.year-2024)*12+ts.dt.month-1).to_numpy(dtype='int8')
    np.testing.assert_array_equal(month//3,fold);assert set(month)==set(range(18))
    np.save(HERE/'month.npy',month,allow_pickle=False)
    for k in [3,4,5]:
        pool=np.flatnonzero(fold<k);f=np.full(len(ids),-1,dtype='int8')
        for j,(_,held) in enumerate(StratifiedKFold(6,shuffle=True,random_state=7406).split(pool,y[pool])):f[pool[held]]=j
        assert set(f[pool])==set(range(6)) and (f[fold>=k]==-1).all()
        np.save(HERE/f'stratified_{k}.npy',f,allow_pickle=False)
    initialize()
    config=dict(baseline['config']);config['id']='BASE'
    p={k:original[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns']}
    p.update(features=baseline['features'],base_config=config,baseline_full6block_oof_score=485910,public_baseline=145080,
        outer_blocks=[3,4,5],policies=POLICIES,workers=6,threads_per_fit=4,candidates=[],
        primary='Actual pooled official score on exactly the same three later chronological blocks (2024Q4,2025Q1,2025Q2). Thresholds never use that outer block labels.',
        policy_meaning='OOF methods estimate thresholds, then share the all-observed-prefix final model. last_month_leave_out actually withholds calibration month from fit; last_month_refit adds it after freezing threshold.',
        blocked_details='Original3month blocks within available historical pool:3/4/5blocks for historical outer trials,6only when all18months available. Not claiming all historical trials are six-fold.',
        forward_details='Expanding past-only models predict each next3month block; pool available historical forward predictions for threshold. First3month block has no forward OOF and is excluded from calibration.',
        random_details='Six stratified shuffled folds inside available past only; future outer labels excluded. Not assumed appropriate or superior by design.',
        selection='First select policy by highest common-outer pooled score, then screen8predeclared params under that policy; baseline always included. Auxiliary metrics do not veto.',
        limitations='These historical months/features have been repeatedly examined. This is a controlled diagnostic and adaptive selection, not untouched/nested-unbiased final evaluation or private/public guarantee.',
        no_feature_changes_or_test_or_submissions=True)
    changes=[('depth4',{'max_depth':4}),('depth6',{'max_depth':6}),('lambda30',{'reg_lambda':30}),('child5',{'min_child_weight':5}),
        ('sample80',{'subsample':.8,'colsample_bytree':.8}),('lr05_n800',{'learning_rate':.05,'n_estimators':800}),
        ('weight3',{'scale_pos_weight':3}),('weight10',{'scale_pos_weight':10})]
    for name,patch in changes:p['candidates'].append(dict(config={**config,**patch,'id':name},changed=patch))
    jobs,aliases=jobs_for(config,POLICIES);p['policy_jobs']=jobs;p['policy_aliases']=aliases
    assert len(jobs)==35
    # Original pruned blocked fold5 is the exact prefix5 final-fit/score partition.
    cached=stage/'runs/xgboost__joint_prune/block5';r=read(cached/'result.json');a=np.load(cached/'scores.npz')
    prefix5_key=split_key(dict(kind='prefix',k=5));cached_job=next(j for j in jobs if j['split_sha256']==prefix5_key)
    assert r['parameters']==parameters(p,'xgboost',config) and r['job']['features']==p['features']
    np.testing.assert_array_equal(a['ID'],ids[fold==5]);assert r['fit_n']==int((fold<5).sum())
    p['reused']={cached_job['run_id']:cached.relative_to(ROOT).as_posix()}
    p['phase1_new_fits']=34;p['parameter_configs']=8;p['max_new_fits']=202
    write_json(HERE/'protocol.json',p)
    paths=[Path(__file__),HERE/'protocol.json',stage/'protocol.json',stage/'results.json',stage/'qa/completion.json',prediction/'protocol.json',prediction/'results.json',
        ROOT/'fraudTrain.csv',ROOT/'models/core_baseline/run_core.py',ROOT/'models/capacity_comparison/model_io.py',HERE/'month.npy']
    paths += [HERE/f'stratified_{k}.npy' for k in [3,4,5]]+[source/f'{k}.npy' for k in ['ID','y','fold']]
    paths += [Path(p['columns'][c]['path']) for c in p['features']]+[cached/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    old=read(stage/'manifest.json')['hashes']
    for path in paths:
        key=path.relative_to(ROOT).as_posix()
        if key in old:assert sha256(path)==old[key]
    assert sha256(ROOT/'fraudTrain.csv')==read(prediction/'protocol.json')['hashes'][str(ROOT/'fraudTrain.csv')]
    write_json(HERE/'manifest.json',dict(created_utc=stamp(),hashes={x.relative_to(ROOT).as_posix():sha256(x) for x in paths}))
    for j in jobs:
        fit,score=masks(j['spec']);assert not (fit&score).any() and fit.any() and score.any()
        if j['spec']['kind']=='precal':assert int(month[fit].max())<3*j['spec']['k']-1
        for k in [3,4,5]:
            if j['spec'] in specs('blocked_oof',k)+specs('stratified_oof',k):assert not fit[fold>=k].any()
    write_json(HERE/'qa/preflight.json',dict(all_passed=True,inputs=34,source_public_score=145080,policies=5,
        outer_blocks=['2024Oct-Dec','2025Jan-Mar','2025Apr-Jun'],phase1_unique_fits=35,reused_fits=1,phase1_new_fits=34,
        maximum_additional_param_fits=168,max_all_new_fits=202,fit_score_disjoint=True,no_future_outer_fit_or_threshold_labels=True,
        no_official_test_access=True,random_folds_restricted_to_available_past=True))
    (HERE/'README.md').write_text('''# 固定精简XGBoost34：训练/校准方式与参数对照

基准明确为用户指定的精简34项（public145080，本地原六块OOF485910），不是公开最佳41项。深度5/1200树/LR.03/lambda10/child1，seed7406，原类别词表fit-only和标签无关历史列保持。官方test不读取，不加删变量，不恢复单删，不做CatBoost。

先固定参数比较5种流程：最近1月校准且不纳入最终fit、冻结该阈值后纳入校准月重训、分块OOF阈值+全历史fit、严格前推OOF阈值+全历史fit、6折分层随机OOF阈值+全历史fit。OOF是阈值估计/验证方式，不是最终模型融合；不预设六块最好。

共同外层评估为2024Q4、2025Q1、2025Q2。每次仅用该块之前已知标签训练/选阈值，三种全历史fit的OOF方案共享同一个最终模型概率，隔离阈值来源；留出月与refit另外检验实际训练范围变化。历史分块在可用过去只有3/4/5个三月块，不能伪称每次都原六块；全18月生产时才有6块。严格前推校准不含最早无训练前史的一块。

按相同外层实际pooled官方score选流程，再该流程测试8个预声明参数对照：depth4、depth6、lambda30、child5、行列采样各.8、LR.05/800树、正类权重3、正类权重10；其余参数不动。每配置自己重选此前数据阈值，原score评价不加权、不固定旧概率阈值。原基准保留，辅助指标不作隐性否决。

阶段1共35唯一fit，其中原精简6块的最后一折可复用，新增34。前推prefix与分块重复训练集/目标集自动去重；阶段2按选中方法需要3/5/6/13/21模型每配置，上限168追加，总<=202新fit。6进程×4线程，成功结果可恢复，记录fit/predict/整折、schema、native参数/概率hash，预建目录。共享34列mmap，新增月份与随机fold映射约7MB，无重复大缓存或原生权重。

共同外层月份已在历史实验中被多次查看，固定特征也来自之前选择，所以不是新盲测或完整嵌套无偏估计。外层用于本轮方法/参数选择，本地优势不保证public/private。全部结果与QA完成后统一读分数，不频繁查中间。无official test预测、Kaggle上传查分、push、额外搜索或自动扩量。
''',encoding='utf-8')
    progress('prepared; policy-search preflight passed',planned_phase1_new_fits=34)


def check():
    for name,h in read(HERE/'manifest.json')['hashes'].items():assert sha256(ROOT/name)==h,name
    check_cost_logic()


def folder_for(job):
    p=read(HERE/'protocol.json')
    return ROOT/p['reused'][job['run_id']] if job['run_id'] in p['reused'] else HERE/'runs'/job['run_id']


def validate(job):
    p=read(HERE/'protocol.json');folder=folder_for(job);r=read(folder/'result.json');a=np.load(folder/'scores.npz');fit,score=masks(job['spec'])
    assert r['parameters']==parameters(p,'xgboost',job['config'])
    if job['run_id'] in p['reused']:assert r['job']['features']==p['features']
    else:assert r['job']==job
    assert r['fit_n']==int(fit.sum())
    np.testing.assert_array_equal(a['ID'],META['ID'][score])
    assert r['score_sha256']==sha256(folder/'scores.npz') and r['schema_sha256']==sha256(folder/'schema.json')
    assert r['native_sha256']==sha256(folder/'native_parameters.json')
    assert read(folder/'schema.json')['features']==p['features']
    assert np.isfinite(a['score']).all() and ((a['score']>=0)&(a['score']<=1)).all()
    native=read(folder/'native_parameters.json')['learner'];tree=native['gradient_booster']['tree_train_param'];expected=parameters(p,'xgboost',job['config'])
    for key in ['max_depth','reg_lambda','min_child_weight','learning_rate','subsample','colsample_bytree','reg_alpha','gamma']:
        assert np.isclose(float(tree[key]),float(expected[key]),rtol=1e-6),key
    assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==expected['scale_pos_weight']
    assert int(native['generic_param']['seed'])==p['seed'] and int(native['generic_param']['nthread'])==4
    return pd.Series(a['score'],index=np.flatnonzero(score)),r


def fit_job(job):
    p=read(HERE/'protocol.json');folder=HERE/'runs'/job['run_id'];folder.mkdir(exist_ok=True)
    if job['run_id'] in p['reused'] or (folder/'result.json').exists():validate(job);return job['run_id'],'reused'
    start=time.perf_counter();started=stamp();fit,score=masks(job['spec'])
    frame=pd.DataFrame({c:np.load(p['columns'][c]['path'],mmap_mode='r') for c in p['features']},copy=False)
    f=frame.loc[fit];d=frame.loc[score];schema=schema_for(f,p['features'],p['categorical_features'])
    x=transform(f,schema,'xgboost');xd=transform(d,schema,'xgboost');model=make_model(p,'xgboost',job['config'],p['features'])
    tick=time.perf_counter();model.fit(x,META['y'][fit]);training=time.perf_counter()-tick
    tick=time.perf_counter();prob=model.predict_proba(xd)[:,1].astype('float64');inference=time.perf_counter()-tick
    assert model.get_booster().num_boosted_rounds()==job['config']['n_estimators'] and model.get_booster().feature_names==p['features']
    np.savez_compressed(folder/'scores.npz',ID=META['ID'][score],score=prob)
    write_json(folder/'schema.json',schema);write_json(folder/'native_parameters.json',json.loads(model.get_booster().save_config()))
    write_json(folder/'result.json',dict(job=job,parameters=parameters(p,'xgboost',job['config']),fit_n=int(fit.sum()),score_n=int(score.sum()),
        score_sha256=sha256(folder/'scores.npz'),schema_sha256=sha256(folder/'schema.json'),native_sha256=sha256(folder/'native_parameters.json'),
        training_seconds=training,inference_seconds=inference,fold_wall_seconds=time.perf_counter()-start,started_utc=started,ended_utc=stamp()))
    validate(job);del model,frame,f,d,x,xd;gc.collect();return job['run_id'],'trained'


def train(jobs,stage):
    p=read(HERE/'protocol.json');pending=[]
    for j in jobs:
        if j['run_id'] in p['reused'] or (HERE/'runs'/j['run_id']/'result.json').exists():validate(j)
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
    lock['new_param_fits']=len(lock['jobs'])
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
    lines=['# XGBoost34：训练/校准流程与参数比较','','所有数字在相同2024Q4/2025Q1/2025Q2外层评估；非原全18月OOF485910的同口径，不与其直接比绝对分数。输入始终34项。','',
        '|流程|共同后续区间总score|等块均值/万笔|TP|FP|FN|','|---|---:|---:|---:|---:|---:|']
    for r in read(HERE/'policy_results.json'):
        m=r['pooled'];lines.append(f"|{r['policy']}|{m['utility']}|{r['equal_outer_mean_per10000']:.2f}|{m['TP']}|{m['FP']}|{m['FN']}|")
    lines+=['',f"选中本轮诊断流程：{lock['policy']}。",'','|参数配置|score|相对该流程基线|三块分数增益|','|---|---:|---:|---|']
    for r in rows:lines.append(f"|{r['config']['id']}|{r['pooled']['utility']}|{r['gain_vs_selected_policy_baseline']:+}|{r['outer_score_gains']}|")
    lines+=['',f"本轮最高已测：流程{best['policy']}，参数{best['config']}，共同外层score={best['pooled']['utility']}。",'',
        'OOF在多数流程中只改变阈值来源，全部历史fit模型概率共享；最近月留出与refit才直接改变训练标签范围。历史分块内层只有3/4/5块，不冒充都为原六块。共同外层未参与对应模型fit/阈值选择，但特征和这些月份之前都被反复查看，且本轮方法/参数依此选择，不能声称新盲测或无偏最终性能。未读取official test、生成提交、查分或push。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');check()
    write_json(HERE/'qa/completion.json',dict(all_passed=True,inputs=34,policy_comparisons=15,parameter_configs=8,
        phase1_new_fits=34,parameter_new_fits=len(lock['jobs']),total_new_fits=34+len(lock['jobs']),no_outer_target_labels_in_fit_or_calibration=True,
        native_parameters_verified=True,no_official_test_access=True,timings_sha256=sha256(HERE/'timings.csv')))
    progress('complete; all QA passed',total_new_fits=34+len(lock['jobs']))
    context=read(HERE/'execution_context.json') if (HERE/'execution_context.json').exists() else {};context.update(status='complete; all QA passed',completed_utc=stamp());write_json(HERE/'execution_context.json',context)
    note='\n\n## XGB34 training search complete\n\nmodels/xgb34_training_search/5种流程在共同后续时间块比较、选中流程下8参数对照完成，qa/completion通过。FINDINGS/policy_results/parameter_results/selected_model/timings记录，固定精简34项、没有预设六块OOF最佳。无official test/生成提交/上传查分/push或恢复单删。\n'
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
        with path.open('a',encoding='utf-8') as handle:handle.write(note)
    print('CAMPAIGN_ALL_COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        prepare();initialize();check();p=read(HERE/'protocol.json');train(p['policy_jobs'],'fixed34 common-future policy comparison')
        check();selected=summarize_policy();print('POLICY_QA_COMPLETE; PARAMETER_STAGE_LOCKED',selected['new_param_fits'],flush=True)
        train(selected['jobs'],'fixed34 selected-policy parameter comparison');finish(selected)
    except Exception:
        write_json(HERE/'failure.json',dict(time_utc=stamp(),traceback=traceback.format_exc(),successful_fits_preserved=True));progress('failed; see failure.json');raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
