"""Fixed-parameter incremental context experiment; no official test access."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json,sys,time,gc,platform
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'capacity_comparison'))
sys.path.insert(0,str(HERE.parent/'core_baseline'))
from run_core import write_json,sha256,select_threshold,evaluate,check_cost_logic
from model_io import make_model,schema_for,transform,predict,parameters,importance
from features import INPUTS,GROUPS,ALL,build
BASE=HERE.parent/'selected_feature_engineering/feature_cache.pkl'
SELECTED=HERE.parent/'fine_grid_26_25/selected_models.json'
DATA=None

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def feature_input(base):
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','state','lat','long','merch_lat','merch_long'])
    raw=raw.set_index('ID').loc[base.ID].reset_index()
    assert np.array_equal(raw.ID,base.ID)
    d=base[[c for c in INPUTS if c not in raw.columns or c=='ID']].copy()
    for c in raw.columns:
        if c!='ID': d[c]=raw[c].to_numpy()
    return d[INPUTS]

def prepare():
    HERE.mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True)
    if (HERE/'protocol.json').exists():return
    selected=read(SELECTED)
    p={k:selected[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    p.update(groups=GROUPS,workers=4,baseline_models=selected['models'],jobs=[],
             objective='Equal-window mean absolute score/10000; pooled total secondary.',
             rules='Fixed selected parameters; earlier calibration tied-score utility threshold; strict earlier seconds; natural prevalence; no test access; no hyperparameter search.',
             scope='Four independent groups plus all35 joined, per family; 30 fits. Baselines reuse existing metrics. No adaptive combinations.',
             history='All available earlier unlabeled training transactions update history; [t-window,t); all same-second events excluded.',
             selection='Maximum mean score; ties fewer inputs then run ID. June reused diagnosis only after ranking locked.',
             personal_rank='Fraction of strict prior personal amounts strictly smaller than current; cold start NaN.',
             geography='Previous distinct timestamp merchant coordinate centroid; distance/current time gap. No same-second or arbitrary ID predecessor.')
    for family,b in p['baseline_models'].items():
        for group,added in {**GROUPS,'all_new_context':ALL}.items():
            p['jobs'].append(dict(family=family,run_id=family+'__'+group,group=group,
                                 config=b['config'],features=b['features']+added))
    # Freeze before constructing features or observing any new model results.
    write_json(HERE/'protocol.json',p)
    paths=[HERE/'protocol.json',HERE/'run.py',HERE/'features.py',HERE/'audit.py',BASE,SELECTED,
           ROOT/'fraudTrain.csv',HERE.parent/'capacity_comparison/model_io.py',HERE.parent/'core_baseline/run_core.py']
    paths += [ROOT/b['source_folder']/'result.json' for b in p['baseline_models'].values()]
    write_json(HERE/'manifest.json',dict(hashes={x.relative_to(ROOT).as_posix():sha256(x) for x in paths},python=platform.python_version()))

def construct():
    base=pd.read_pickle(BASE);d=feature_input(base)
    from audit import audit
    audit(d)
    out=build(d)
    # Independent brute-force points on full history, including equal-second samples.
    from audit import full_audit
    qa=full_audit(d,out)
    assert qa['all_passed'];write_json(HERE/'qa/feature_checks.json',qa)
    out=out.astype('float32');out.insert(0,'ID',base.ID.to_numpy())
    out.to_pickle(HERE/'new_features.pkl')
    write_json(HERE/'feature_cache.json',dict(rows=len(out),features=ALL,sha256=sha256(HERE/'new_features.pkl'),
        missing_counts={c:int(out[c].isna().sum()) for c in ALL}))
    print('Features and independent history checks complete.',flush=True)

def initialize():
    global DATA
    DATA=pd.read_pickle(BASE);new=pd.read_pickle(HERE/'new_features.pkl')
    assert np.array_equal(DATA.ID,new.ID)
    for c in ALL:DATA[c]=new[c].to_numpy()

def fit_job(job):
    p=read(HERE/'protocol.json');family=job['family'];features=job['features']
    folder=HERE/'runs'/job['run_id'];folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists():return job['run_id']
    records=[]
    for f in p['folds']:
        fp=folder/(f['name']+'_result.json')
        if fp.exists():records.append(read(fp));continue
        fit=DATA.loc[DATA.timestamp.lt(f['fit_end'])]
        cal=DATA.loc[DATA.timestamp.ge(f['fit_end'])&DATA.timestamp.lt(f['threshold_end'])]
        dev=DATA.loc[DATA.timestamp.ge(f['dev_start'])&DATA.timestamp.lt(f['dev_end'])]
        schema=schema_for(fit,features,p['categorical_features'])
        model=make_model(p,family,job['config'],features)
        if family=='catboost':model.set_params(verbose=False)
        tick=time.time();model.fit(transform(fit,schema,family),fit.is_fraud)
        scorecal=predict(model,cal,schema,family);decision=select_threshold(cal.is_fraud,scorecal)
        score=predict(model,dev,schema,family)
        assert np.isfinite(score).all() and np.isfinite(scorecal).all()
        record=dict(fold=f['name'],fit_n=len(fit),fit_seconds=time.time()-tick,
                    parameters=parameters(p,family,job['config']),threshold_decision=decision,
                    threshold_metrics=evaluate(cal.is_fraud,scorecal,decision['threshold']),
                    development_metrics=evaluate(dev.is_fraud,score,decision['threshold']))
        # Small row-level arrays retain auditability without historical full prediction files/weights.
        np.savez_compressed(folder/(f['name']+'_scores.npz'),cal_id=cal.ID.to_numpy(),cal=scorecal,
                            dev_id=dev.ID.to_numpy(),dev=score)
        write_json(folder/(f['name']+'_schema.json'),schema)
        importance(model,family,features).to_csv(folder/(f['name']+'_importance.csv'),index=False)
        if f['name']=='D3':
            june=DATA.loc[DATA.timestamp.ge('2025-06-01')&DATA.timestamp.lt('2025-07-01')]
            # Store scores now; do not read labels/evaluate June until all development rankings locked.
            np.savez_compressed(folder/'June_scores.npz',ID=june.ID.to_numpy(),score=predict(model,june,schema,family))
        write_json(fp,record);records.append(record)
        del model,fit,cal,dev;gc.collect()
    write_json(folder/'result.json',{**job,'folds':records})
    return job['run_id']

def train():
    p=read(HERE/'protocol.json')
    jobs=sorted(p['jobs'],key=lambda x:(list(GROUPS).index(x['group']) if x['group'] in GROUPS else 4,x['family']))
    with ProcessPoolExecutor(max_workers=p['workers'],initializer=initialize) as pool:
        for future in as_completed([pool.submit(fit_job,j) for j in jobs]):
            print('COMPLETE '+future.result(),flush=True)

def summarize():
    p=read(HERE/'protocol.json');results={};selections={};qa=[]
    for family,b in p['baseline_models'].items():
        baseline=read(ROOT/b['source_folder']/'result.json')
        rows=[dict(run_id='baseline',features=b['features'],folds=baseline['folds'])]
        rows += [read(HERE/'runs'/j['run_id']/'result.json') for j in p['jobs'] if j['family']==family]
        base_scores=np.array([f['development_metrics']['utility'] for f in baseline['folds']])
        for r in rows:
            scores=np.array([f['development_metrics']['utility'] for f in r['folds']])
            r['summary']=dict(mean=float(np.mean([f['development_metrics']['utility_per_10000'] for f in r['folds']])),
                total=int(scores.sum()),wins=int((scores>base_scores).sum()),scores=scores.tolist())
        bm=rows[0]['summary']
        for r in rows:
            r['summary']['mean_gain']=r['summary']['mean']-bm['mean']
            r['summary']['total_gain']=r['summary']['total']-bm['total']
        rows.sort(key=lambda r:(-r['summary']['mean'],len(r['features']),r['run_id']))
        selections[family]=dict(run_id=rows[0]['run_id'],features=rows[0]['features'],config=b['config'])
        results[family]=rows
    write_json(HERE/'selection_lock.json',dict(selections=selections,june_not_used=True))
    data=pd.read_pickle(BASE);june=data.loc[data.timestamp.ge('2025-06-01')&data.timestamp.lt('2025-07-01')]
    for family,rows in results.items():
        for r in rows:
            if r['run_id']=='baseline':continue
            folder=HERE/'runs'/r['run_id']
            for f,rec in zip(p['folds'],r['folds']):
                a=np.load(folder/(f['name']+'_scores.npz'))
                cal=data.loc[data.timestamp.ge(f['fit_end'])&data.timestamp.lt(f['threshold_end'])]
                dev=data.loc[data.timestamp.ge(f['dev_start'])&data.timestamp.lt(f['dev_end'])]
                assert np.array_equal(cal.ID,a['cal_id']) and np.array_equal(dev.ID,a['dev_id'])
                dec=select_threshold(cal.is_fraud,a['cal']);assert dec==rec['threshold_decision']
                decisions=a['dev']>=dec['threshold'];y=dev.is_fraud.to_numpy()
                u=int(50*np.sum((y==1)&decisions)-100*np.sum((y==1)&~decisions)-5*np.sum((y==0)&decisions))
                assert u==rec['development_metrics']['utility'];qa.append(len(dev)+len(cal))
            a=np.load(folder/'June_scores.npz');assert np.array_equal(june.ID,a['ID'])
            r['june_diagnostic']=evaluate(june.is_fraud,a['score'],r['folds'][-1]['threshold_decision']['threshold'])
    write_json(HERE/'results.json',results)
    write_json(HERE/'qa/metrics_checks.json',dict(all_passed=True,folds_checked=len(qa),prediction_rows_checked=sum(qa)))
    text='# 新行为背景：固定参数增量实验\n\nscore=50TP−100FN−5FP。主排序为等窗口平均score/万笔；参数、时间划分、前期校准阈值与旧模型相同。\n\n'
    text+='|模型|新增组|输入数|D1|D2|D3|平均/万笔|增量/万笔|总分增量|提分窗|六月诊断|\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for family,rows in results.items():
        for r in rows:
            s=r['summary'];j=r.get('june_diagnostic',{}).get('utility',p['baseline_models'][family]['expected_june_score'])
            text+=f'|{family}|{r["run_id"].split("__")[-1]}|{len(r["features"])}|'+ '|'.join(map(str,s['scores']))+f'|{s["mean"]:.2f}|{s["mean_gain"]:+.2f}|{s["total_gain"]:+}|{s["wins"]}/3|{j}|\n'
    text+='\n仅新增35项背景，不恢复raw category，不调参、不更改验证、不读取官方test、不生成提交。四个单组和全部联合为预先固定分支。六月已复用、仅在开发排名锁定后计算；没有据六月重选。既有开发窗口被反复使用，不能声称独立泛化。\n\n特征审计见qa/feature_checks.json；30折逐笔分数/阈值/ID与utility复核见qa/metrics_checks.json。为控制磁盘不保存本轮原生模型，保留固定源码、参数、schema及压缩概率以便复核。\n'
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8')

def check():
    for name,h in read(HERE/'manifest.json')['hashes'].items():assert sha256(ROOT/name)==h,name
    if (HERE/'feature_cache.json').exists():assert sha256(HERE/'new_features.pkl')==read(HERE/'feature_cache.json')['sha256']
    check_cost_logic()

if __name__=='__main__':
    prepare();check()
    if not (HERE/'new_features.pkl').exists():construct()
    check();train();summarize();check()
    print('ALL_COMPLETE',flush=True)
