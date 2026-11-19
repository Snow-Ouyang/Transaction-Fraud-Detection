"""Compare threshold history and pre-evaluation refitting; fixed current40/40.
Forward monthly OOF only. Final all-label fits use separately selected OOF thresholds.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import importlib.util,json,sys,gc
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'core_baseline'))
sys.path.insert(0,str(HERE.parent/'capacity_comparison'))
from model_io import make_model,schema_for,transform,predict,parameters
from run_core import write_json,sha256,select_threshold,evaluate,check_cost_logic
BASE=HERE.parent/'selected_feature_engineering/feature_cache.pkl'
CURRENT=HERE.parent/'context_retuning/selected_models.json'
OLD_FINAL=ROOT/'outputs/submission_context40_20261023'
FINAL=ROOT/'outputs/submission_training_policy_20261023'
DATA=None

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def stamp():return pd.Timestamp.now(tz='UTC').isoformat()
def status(stage):
    p=read(HERE/'protocol.json')
    write_json(HERE/'progress.json',dict(stage=stage,total_screen_fits=14,completed_screen_fits=sum((HERE/'runs'/j['run_id']/'result.json').exists() for j in p['jobs']),updated_utc=stamp()))
    print(stage,flush=True)

def prepare():
    for n in ['runs','qa']:(HERE/n).mkdir(parents=True,exist_ok=True)
    if (HERE/'protocol.json').exists():return
    current=read(CURRENT);assert read(HERE.parent/'context_retuning/qa/verification.json')['all_passed']
    p={k:current[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    p.update(models=current['models'],workers=6,jobs=[],
        threshold_methods=['latest_month','pooled_forward_oof_3months'],training_methods=['leave_calibration_out','refit_through_calibration'],
        comparison='2 threshold methods x2 training methods x2 families x3 original development windows.24 policy-fold scores;14 new screen fits through reuse of November/February OOF models as refit models.',
        primary='Equal-window mean absolute score/10000; pooled score secondary. Ties retain old latest-month/no-refit policy when possible.',
        threshold_rule='Exact competition utility, tied probabilities grouped, equal utility fewer flags.3-month pools use strictly forward monthly OOF models, not in-fit predictions.',
        refit_rule='Threshold frozen from prior OOF then model fitted on all labels available before development start. Evaluate only later held-out development labels. Threshold transfer after refit explicitly evaluated.',
        final_rule='Record overall policy leader AND best full-refit threshold method per family. Produce requested full-label final models using best refit method on development, even if overall policy leader is leave-out; report discrepancy. Final threshold uses June or pooled April/May/June forward OOF. Final estimator fits all1402996 labeled rows, no post-refit threshold tuning.',
        unchanged='Ordered40 inputs, hyperparameters, seed, unweighted losses, fit-only vocabulary, strict-past histories, development windows.6 worker processes x4 native threads.',
        boundaries='No bidirectional/block CV, new HPO, feature changes, Kaggle upload or push. Dev repeatedly inspected. Final June calibration is not independent validation.',
        final_reuses='Current outputs/submission_context40_20261023 calibration scores only after its QA completes; preserves those old-method submission files.',
        total_new_fits=dict(screen=14,final_full_labels=2))
    # These models serve monthly OOF; Nov/Feb also cover the entire following dev window.
    intervals=[('2024-08-01','2024-09-01'),('2024-09-01','2024-10-01'),('2024-11-01','2025-01-01'),
        ('2024-12-01','2025-01-01'),('2025-02-01','2025-04-01'),('2025-03-01','2025-04-01'),('2025-05-01','2025-06-01')]
    for family,b in p['models'].items():
        assert len(b['features'])==40
        for start,end in intervals:p['jobs'].append(dict(run_id=family+'__'+start[:7],family=family,fit_end=start,score_end=end,config=b['config'],features=b['features']))
    assert len(p['jobs'])==14
    write_json(HERE/'protocol.json',p)
    paths=[HERE/'run_policy.py',HERE/'protocol.json',CURRENT,BASE,HERE.parent/'new_context/new_features.pkl',
        HERE.parent/'capacity_comparison/model_io.py',HERE.parent/'core_baseline/run_core.py',ROOT/'scripts/predict_context40.py',
        ROOT/'fraudTrain.csv',ROOT/'fraudTest.csv']
    for b in p['models'].values():
        folder=ROOT/b['source_folder'];paths += [folder/'result.json']+list(folder.glob('D*_scores.npz'))
    write_json(HERE/'manifest.json',dict(started_utc=stamp(),hashes={str(x):sha256(x) for x in paths}))

def check():
    for path,h in read(HERE/'manifest.json')['hashes'].items():assert sha256(Path(path))==h,path
    check_cost_logic()

def initialize():
    global DATA
    p=read(HERE/'protocol.json');base=pd.read_pickle(BASE);new=pd.read_pickle(HERE.parent/'new_context/new_features.pkl')
    assert np.array_equal(base.ID,new.ID)
    needed=list(dict.fromkeys(['ID','timestamp','is_fraud']+[c for b in p['models'].values() for c in b['features']]))
    DATA=base[[c for c in needed if c in base.columns]].copy()
    for c in needed:
        if c not in DATA.columns:DATA[c]=new[c].to_numpy()
    print('WORKER_READY',flush=True)

def fit_job(j):
    p=read(HERE/'protocol.json');folder=HERE/'runs'/j['run_id'];folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists():return j['run_id']
    fit=DATA.loc[DATA.timestamp.lt(j['fit_end'])];score=DATA.loc[DATA.timestamp.ge(j['fit_end'])&DATA.timestamp.lt(j['score_end'])]
    assert fit.timestamp.max()<score.timestamp.min()
    schema=schema_for(fit,j['features'],p['categorical_features']);model=make_model(p,j['family'],j['config'],j['features'])
    if j['family']=='catboost':model.set_params(verbose=False)
    model.fit(transform(fit,schema,j['family']),fit.is_fraud)
    s=predict(model,score,schema,j['family']);assert np.isfinite(s).all()
    np.savez_compressed(folder/'scores.npz',ID=score.ID.to_numpy(),score=s)
    write_json(folder/'schema.json',schema)
    write_json(folder/'result.json',dict(**j,fit_n=len(fit),score_n=len(score),parameters=parameters(p,j['family'],j['config']),schema_sha256=sha256(folder/'schema.json'),score_sha256=sha256(folder/'scores.npz')))
    del model;gc.collect();return j['run_id']

def train():
    p=read(HERE/'protocol.json');jobs=[j for j in p['jobs'] if not (HERE/'runs'/j['run_id']/'result.json').exists()]
    with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
        for f in as_completed([pool.submit(fit_job,j) for j in jobs]):print('COMPLETE '+f.result(),flush=True);status('screen training')

def load_job(family,month):
    a=np.load(HERE/'runs'/(family+'__'+month)/'scores.npz');return a['ID'],a['score']

def monthly_oof(p,data,family,month):
    b=p['models'][family]
    reuse={'2024-10':'D1','2025-01':'D2','2025-04':'D3'}
    if month in reuse:
        a=np.load(ROOT/b['source_folder']/(reuse[month]+'_scores.npz'));ids,s=a['cal_id'],a['cal']
    elif month=='2025-06':
        q=read(OLD_FINAL/family/'qa.json');assert q['all_passed'] and q['config']==b['config']
        assert read(OLD_FINAL/family/'schema.json')['features']==b['features']
        a=np.load(OLD_FINAL/family/'prediction_scores.npz');ids,s=a['cal_ID'],a['cal_score']
    else:ids,s=load_job(family,month)
    start=pd.Timestamp(month+'-01');end=start+pd.offsets.MonthBegin(1)
    mask=data.loc[ids,'timestamp'].ge(start)&data.loc[ids,'timestamp'].lt(end)
    expected=data.index[data.timestamp.ge(start)&data.timestamp.lt(end)].to_numpy()
    ids=ids[mask.to_numpy()];s=s[mask.to_numpy()]
    assert np.array_equal(ids,expected),(family,month)
    return ids,s

def threshold(p,data,family,end,method):
    n=1 if method=='latest_month' else 3
    months=[(pd.Timestamp(end)-pd.offsets.MonthBegin(k)).strftime('%Y-%m') for k in range(n,0,-1)]
    pieces=[monthly_oof(p,data,family,m) for m in months]
    ids=np.concatenate([x[0] for x in pieces]);s=np.concatenate([x[1] for x in pieces]);assert len(np.unique(ids))==len(ids)
    choice=select_threshold(data.loc[ids,'is_fraud'],s)
    return choice,dict(months=months,rows=len(ids),oof_ids_sha256=__import__('hashlib').sha256(ids.tobytes()).hexdigest())

def summarize():
    p=read(HERE/'protocol.json');data=pd.read_pickle(BASE).set_index('ID',drop=False);rows=[];audit_rows=0
    # Verify all new score files before any policy selection.
    for j in p['jobs']:
        folder=HERE/'runs'/j['run_id'];r=read(folder/'result.json');ids,s=load_job(j['family'],j['fit_end'][:7])
        expected=data.index[data.timestamp.ge(j['fit_end'])&data.timestamp.lt(j['score_end'])].to_numpy()
        assert np.array_equal(ids,expected) and np.isfinite(s).all()
        assert r['parameters']==parameters(p,j['family'],j['config']) and r['features']==p['models'][j['family']]['features']
        assert r['fit_n']==int(data.timestamp.lt(j['fit_end']).sum()) and r['score_n']==len(ids)
        assert r['score_sha256']==sha256(folder/'scores.npz') and r['schema_sha256']==sha256(folder/'schema.json')
        audit_rows+=len(ids)
    for family,b in p['models'].items():
        old=read(ROOT/b['source_folder']/'result.json')
        for method in p['threshold_methods']:
            for training in p['training_methods']:
                folds=[]
                for i,f in enumerate(p['folds']):
                    choice,source=threshold(p,data,family,f['dev_start'],method)
                    if training=='leave_calibration_out':
                        a=np.load(ROOT/b['source_folder']/(f['name']+'_scores.npz'));ids,s=a['dev_id'],a['dev']
                    else:ids,s=load_job(family,f['dev_start'][:7])
                    expected=data.index[data.timestamp.ge(f['dev_start'])&data.timestamp.lt(f['dev_end'])].to_numpy()
                    assert np.array_equal(ids,expected)
                    m=evaluate(data.loc[ids,'is_fraud'],s,choice['threshold'])
                    if method=='latest_month' and training=='leave_calibration_out':
                        assert choice==old['folds'][i]['threshold_decision']
                        assert m['utility']==old['folds'][i]['development_metrics']['utility']
                    folds.append(dict(fold=f['name'],threshold_decision=choice,threshold_source=source,development_metrics=m))
                rows.append(dict(family=family,threshold_method=method,training_method=training,folds=folds,
                    mean=float(np.mean([f['development_metrics']['utility_per_10000'] for f in folds])),total=sum(f['development_metrics']['utility'] for f in folds)))
    choices={}
    for family in p['models']:
        family_rows=[r for r in rows if r['family']==family];baseline=next(r for r in family_rows if r['threshold_method']=='latest_month' and r['training_method']=='leave_calibration_out')
        for r in family_rows:
            diff=np.array([f['development_metrics']['utility_per_10000'] for f in r['folds']])-np.array([f['development_metrics']['utility_per_10000'] for f in baseline['folds']])
            r.update(mean_gain=float(diff.mean()),total_gain=r['total']-baseline['total'],window_gains=diff.tolist(),wins=int((diff>1e-9).sum()))
        key=lambda r:(-r['mean'],r['training_method']!='leave_calibration_out',r['threshold_method']!='latest_month')
        overall=min(family_rows,key=key);full=min([r for r in family_rows if r['training_method']=='refit_through_calibration'],key=key)
        choices[family]=dict(overall={k:overall[k] for k in ['training_method','threshold_method','mean','mean_gain']},full_label_candidate={k:full[k] for k in ['threshold_method','mean','mean_gain']})
    write_json(HERE/'selection_lock.json',dict(selections=choices,june_final_not_used_for_selection=True))
    write_json(HERE/'results.json',dict(policies=rows,selections=choices))
    write_json(HERE/'qa/verification.json',dict(all_passed=True,new_fits_checked=14,new_prediction_rows_checked=audit_rows,policy_folds_checked=24,old_policy_exactly_reproduced=True,checks='Declared params, ordered features, IDs, sample counts, score hashes, past-only OOF source intervals and earlier threshold windows; original baseline thresholds and utilities exactly reproduced.'))
    text='# 阈值历史与训练覆盖：固定40/40输入\n\n两个阈值来源×两种训练覆盖，三组原开发窗口；14个新增拟合，复用其余概率。3个月阈值来自逐月前推OOF，不含各自模型见过标签的预测。每个开发窗的refit只纳入该窗之前的标签，测试阈值迁移。\n\n|模型|训练方式|阈值月份|平均/万笔|增量/万笔|总分增量|提分窗|\n|---|---|---|---:|---:|---:|---:|\n'
    for r in rows:text+=f'|{r["family"]}|{r["training_method"]}|{r["threshold_method"]}|{r["mean"]:.2f}|{r["mean_gain"]:+.2f}|{r["total_gain"]:+}|{r["wins"]}/3|\n'
    text+='\nselection_lock.json同时记录总体最优和全标签重训方式下最佳阈值。用户要求的全标签最终模型会按后者生成；若总体最优仍留出校准期，应明确报告，不能称全标签必然更好。最终6月/4–6月OOF不参与开发策略选择；原旧方案两份预测保留。\n\n开发窗口反复使用，不是独立验证；本实验仍是严格前推，没有复刻队友未来月份参与较早块训练的CV。参数和特征不变，无提交或push。\n'
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8');status('screen complete; QA passed; final full-label predictions pending')

def final_predictions():
    p=read(HERE/'protocol.json');selections=read(HERE/'selection_lock.json')['selections']
    assert read(OLD_FINAL/'results.json')['all_passed'],'Current old-policy predictions must finish first; rerun --final-only after completion.'
    FINAL.mkdir(parents=True,exist_ok=True);(FINAL/'qa').mkdir(exist_ok=True)
    source=ROOT/'scripts/predict_context40.py'
    spec=importlib.util.spec_from_file_location('context40_submission_helpers',source);helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    helper.OUT=FINAL
    # Reuse audited deterministic builder, writing audits only to this NEW final output folder.
    d=helper.construct(p);data=pd.read_pickle(BASE).set_index('ID',drop=False);sample=pd.read_csv(helper.SAMPLE)
    protocol=dict(models=p['models'],selections=selections,fit='All1402996 labeled rows through June; no test labels.',threshold='Frozen earlier forward OOF June or April-June; not in-fit scores, no adjustment after final fit.',native_weights_saved=False,
        hashes={str(x):sha256(x) for x in [HERE/'selection_lock.json',HERE/'protocol.json',source,helper.SAMPLE,OLD_FINAL/'protocol.json',OLD_FINAL/'results.json',ROOT/'fraudTrain.csv',ROOT/'fraudTest.csv']})
    for family in p['models']:
        q,info=threshold(p,data,family,'2025-07-01',selections[family]['full_label_candidate']['threshold_method'])
        protocol.setdefault('thresholds',{})[family]=dict(decision=q,source=info)
    if (FINAL/'protocol.json').exists():assert read(FINAL/'protocol.json')==protocol
    else:write_json(FINAL/'protocol.json',protocol)
    outputs=[]
    for family,b in p['models'].items():
        folder=FINAL/family;folder.mkdir(exist_ok=True)
        if (folder/'qa.json').exists():
            q=read(folder/'qa.json');assert q['all_passed'] and sha256(ROOT/q['output_path'])==q['submission_sha256'];outputs.append(q);continue
        fit=d.loc[d.is_train];test=d.loc[~d.is_train];assert len(fit)==1402996 and len(test)==469843
        assert fit.unix_time.max()<test.unix_time.min() and test.is_fraud.isna().all()
        schema=schema_for(fit,b['features'],p['categorical_features']);model=make_model(p,family,b['config'],b['features'])
        print('FINAL_ALL_LABEL_FIT '+family,flush=True);model.fit(transform(fit,schema,family),fit.is_fraud.astype('int8'))
        assert all(model.get_params()[k]==v for k,v in parameters(p,family,b['config']).items())
        scores=predict(model,test,schema,family);assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
        frozen=protocol['thresholds'][family]['decision']['threshold']
        pred=pd.DataFrame(dict(ID=test.source_ID.to_numpy(),is_fraud=(scores>=frozen).astype('int8'))).set_index('ID')
        ready=pred.loc[sample.ID].reset_index();path=folder/f'submission_{family}40_full_labels_ready.csv';ready.to_csv(path,index=False)
        sub=pd.read_csv(path)
        assert sub.columns.tolist()==['ID','is_fraud'] and len(sub)==469843 and sub.ID.is_unique and np.array_equal(sub.ID,sample.ID)
        assert sub.is_fraud.isin([0,1]).all() and pd.api.types.is_integer_dtype(sub.is_fraud) and not sub.isna().any().any()
        assert np.array_equal(sub.is_fraud,pred.loc[sub.ID,'is_fraud'])
        ix=np.random.default_rng(7406).choice(len(test),100,replace=False)
        np.testing.assert_allclose(predict(model,test.iloc[ix],schema,family),scores[ix],rtol=0,atol=1e-12)
        assert all(sha256(Path(k))==v for k,v in protocol['hashes'].items())
        np.savez_compressed(folder/'prediction_scores.npz',ID=test.source_ID.to_numpy(),score=scores)
        write_json(folder/'schema.json',schema)
        native=model.get_all_params() if family=='catboost' else json.loads(model.get_booster().save_config())
        write_json(folder/'training_parameters.json',dict(expected=parameters(p,family,b['config']),native=native,fit_rows=len(fit),native_weights_saved=False))
        q=dict(all_passed=True,family=family,fit_rows=len(fit),rows=len(sub),threshold=protocol['thresholds'][family],policy_selection=selections[family],
            output_path=path.relative_to(ROOT).as_posix(),submission_sha256=sha256(path),file_bytes=path.stat().st_size,predicted_fraud=int(sub.is_fraud.sum()),test_flag_rate=float(sub.is_fraud.mean()),
            checks='Strict-past shared feature QA; ordered40 features, declared parameters, full labeled fit before test, frozen forward OOF threshold, finite/repeated inference, exact Dummy format and ID alignment, source hashes.',native_weights_saved=False,no_upload_or_push=True)
        write_json(folder/'qa.json',q);outputs.append(q);del model,fit,test;gc.collect()
    write_json(FINAL/'results.json',dict(all_passed=True,models=outputs,no_upload_or_push=True))
    (FINAL/'README.md').write_text('# 全标签40/40模型预测\n\n两模型均训练全部1,402,996笔标签。阈值按开发筛选的refit策略，由6月或4–6月严格前推OOF冻结后直接迁移；未用最终模型的训练内预测调阈值。输入及超参数固定。总体策略最优可能仍是留出校准期，见models/training_policy/RESULTS.md；不能将全标签候选当作必然改善。\n\n每份469843行，Dummy顺序ID/is_fraud整数0/1。历史、参数、阈值来源、格式QA通过。无原生权重封存、无上传/push，旧方案文件保留。测试真实score/FPR未知。\n',encoding='utf-8')
    status('ALL_COMPLETE; screen QA and full-label prediction QA passed')
    write_json(HERE/'execution_context.json',dict(status='complete; QA passed',screen_fits=14,final_fits=2,outputs=FINAL.relative_to(ROOT).as_posix()))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--final-only',action='store_true');args=parser.parse_args()
    prepare();check()
    if not args.prepare_only:
        if not args.final_only:train();summarize();check()
        final_predictions();check()
    print('PREPARED' if args.prepare_only else 'ALL_COMPLETE',flush=True)
