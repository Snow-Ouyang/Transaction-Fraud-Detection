"""Fixed retuned parameters, raw third-tier inputs only; finite group experiment."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import gc
import json
import platform
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PRIOR=HERE.parent/'parameter_retuning'
CAP=HERE.parent/'capacity_comparison'
OLD_CACHE=HERE.parent/'behavior_context/feature_cache.pkl'
sys.path.insert(0,str(CAP))
import run_comparison as engine
from run_core import sha256,write_json,evaluate
from model_io import load_model,predict,suffix
DATA=None


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def prepare():
    for name in ['runs','qa']:(HERE/name).mkdir(parents=True,exist_ok=True)
    if (HERE/'manifest.json').exists():check();return
    chosen=read(PRIOR/'selected_models.json');assert read(PRIOR/'qa/verification.json')['all_passed']
    raw_fields=['gender','state','city_pop','lat','long','merch_lat','merch_long']
    old=pd.read_pickle(OLD_CACHE)
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','unix_time','is_fraud']+raw_fields,dtype={'gender':'category','state':'category'}).set_index('ID',drop=False)
    assert raw.index.is_unique and old.ID.is_unique
    aligned=raw.loc[old.ID]
    checks={k:bool(np.array_equal(old[k],aligned[k])) for k in ['ID','unix_time','is_fraud']}
    data=old.copy()
    for name in raw_fields:data[name]=aligned[name].to_numpy() if name not in ['gender','state'] else pd.Categorical(aligned[name].astype(str).to_numpy())
    pd.testing.assert_frame_equal(data[old.columns],old,check_exact=True)
    checks['all_existing_columns_exact']=True
    checks['no_missing_new_values']=not bool(data[raw_fields].isna().any().any())
    checks['all_raw_values_exact']=all(np.array_equal(data[name].astype(str),aligned[name].astype(str)) if name in ['gender','state'] else np.array_equal(data[name],aligned[name]) for name in raw_fields)
    assert all(checks.values())
    data.to_pickle(HERE/'feature_cache.pkl')
    write_json(HERE/'qa/raw_alignment.json',dict(checks=checks,rows=len(data),raw_fields=raw_fields,no_new_engineered_columns=True))
    p={k:chosen[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    p['categorical_features']=list(dict.fromkeys(p['categorical_features']+['gender','state']))
    p.update(experiment='v8_raw_third_tier',workers=4,
        primary='Equal-window mean absolute score/10000. Pooled total leader locked separately.',
        selection='Rank baseline, every predeclared branch and conditional union by mean score, worst window, fewer inputs, run id. Report all gains; no auxiliary-metric veto.',
        stability='Display mean-positive and >=2/3 positive-window flag; not a hidden selection gate.',
        raw_only='Only seven literal original CSV fields. No distance/log/binning/normalization/crosses/new histories or target encoding. Native categorical adapters unchanged.',
        fixed='Exact selected CBT01 and XGT02 numeric hyperparameters, existing feature order, seed and windows unchanged. No new parameter tuning.',
        thresholds='Exact score optimum only on preceding calibration window; equal utility fewer flags.',
        union_rule='After all 14 initial branches: per family union only the mean-positive groups among five disjoint natural groups, if at least two groups. Deduplicate against the seven initial sets. At most one new union per family; no iterative subsets.',
        june='Previously observed diagnosis. All mean/pooled choices locked before any new June predictions. No reselection.',
        official_test='Never loaded/scored/submitted; no GitHub push.',output='Markdown/JSON and necessary local machine artifacts only.')
    p['raw_fields']=raw_fields
    p['groups']=[dict(id='gender',add=['gender']),dict(id='state',add=['state']),dict(id='population',add=['city_pop']),
        dict(id='customer_coordinates',add=['lat','long']),dict(id='merchant_coordinates',add=['merch_lat','merch_long']),
        dict(id='all_coordinates',add=['lat','long','merch_lat','merch_long']),dict(id='all_raw',add=raw_fields)]
    p['union_source_groups']=[g['id'] for g in p['groups'][:5]];p['baselines']={};p['jobs']=[]
    for family,tag in [('catboost','CBR'),('xgboost','XGR')]:
        b=chosen['models'][family];baseline=read(ROOT/b['source_folder']/'result.json')
        assert baseline['features']==b['features'] and baseline['config']==b['config']
        p['baselines'][family]=dict(folder=b['source_folder'],run_id=b['source_run'],features=b['features'],config=b['config'],tag=tag)
        for g in p['groups']:
            assert not set(g['add'])&set(b['features'])
            p['jobs'].append(dict(run_id=tag+'__'+g['id'],family=family,group=g['id'],added=g['add'],features=b['features']+g['add'],config=b['config'],kind='initial'))
    write_json(HERE/'protocol.json',p)
    paths=[HERE/'run_raw.py',HERE/'protocol.json',HERE/'feature_cache.pkl',HERE/'qa/raw_alignment.json',OLD_CACHE,ROOT/'fraudTrain.csv',
        PRIOR/'selected_models.json',PRIOR/'selection_lock.json',PRIOR/'qa/verification.json',CAP/'run_comparison.py',CAP/'model_io.py',HERE.parent/'core_baseline/run_core.py']
    for b in p['baselines'].values():paths.extend(x for x in (ROOT/b['folder']).iterdir() if x.is_file())
    write_json(HERE/'manifest.json',dict(started_utc=engine.stamp(),hashes={x.relative_to(ROOT).as_posix():sha256(x) for x in paths},
        runtime=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,catboost=engine.catboost.__version__,xgboost=engine.xgboost.__version__)))
    check();refresh('prepared');print('Frozen 14 initial branches / 42 fits; at most 2 conditional union branches / 6 further fits.',flush=True)


def check():
    m=read(HERE/'manifest.json');assert all(sha256(ROOT/k)==v for k,v in m['hashes'].items()),'Frozen source/data/baseline changed'
    assert all(read(HERE/'qa/raw_alignment.json')['checks'].values())
    engine.HERE=HERE;engine.P=read(HERE/'protocol.json');return engine.P


def initialize():
    global DATA
    engine.HERE=HERE;engine.P=read(HERE/'protocol.json');DATA=pd.read_pickle(HERE/'feature_cache.pkl')


def fit_job(j):
    r=engine.fit_run(j['family'],j['run_id'],j['config'],j['features'],DATA)
    gc.collect();return r['run_id']


def parallel(jobs,workers):
    if not jobs:return
    with ProcessPoolExecutor(max_workers=min(workers,len(jobs)),initializer=initialize) as pool:
        futures=[pool.submit(fit_job,j) for j in jobs]
        for f in as_completed(futures):print('COMPLETE '+f.result(),flush=True);refresh('running')


def train():
    p=check();parts={f:[j for j in p['jobs'] if j['family']==f] for f in p['baselines']}
    jobs=[parts[f][i] for i in range(len(p['groups'])) for f in parts]
    parallel(jobs,p['workers']);refresh('initial branches complete')


def metrics(r):
    v=[f['development_metrics']['utility_per_10000'] for f in r['folds']]
    return dict(mean=float(np.mean(v)),worst=float(min(v)),total=sum(f['development_metrics']['utility'] for f in r['folds']))


def rank(r):
    m=metrics(r);return (-m['mean'],-m['worst'],len(r['features']),r['run_id'])


def jobs_all(p):return p['jobs']+(read(HERE/'groups_lock.json')['union_jobs'] if (HERE/'groups_lock.json').exists() else [])


def candidates(p,family):
    b=p['baselines'][family]
    return [read(ROOT/b['folder']/'result.json')]+[read(HERE/'runs'/j['run_id']/'result.json') for j in jobs_all(p) if j['family']==family and (HERE/'runs'/j['run_id']/'result.json').exists()]


def select():
    p=check();union_jobs=[];decisions={}
    for family,b in p['baselines'].items():
        base=read(ROOT/b['folder']/'result.json');bm=metrics(base)['mean'];positive=[];added=[]
        for j in [x for x in p['jobs'] if x['family']==family and x['group'] in p['union_source_groups']]:
            r=read(HERE/'runs'/j['run_id']/'result.json')
            if metrics(r)['mean']>bm+1e-9:positive.append(j['group']);added+=j['added']
        existing=next((j for j in p['jobs'] if j['family']==family and set(j['added'])==set(added)),None)
        if len(positive)>=2 and existing is None:
            rid=b['tag']+'__positive_union';union_jobs.append(dict(run_id=rid,family=family,group='positive_union',kind='union',added=added,features=b['features']+added,config=b['config']))
        else:rid=existing['run_id'] if existing else b['run_id']
        decisions[family]=dict(mean_positive_natural_groups=positive,added=added,union_run=rid,new_fit=len(positive)>=2 and existing is None)
    path=HERE/'groups_lock.json';record=dict(manifest_sha256=sha256(HERE/'manifest.json'),decisions=decisions,union_jobs=union_jobs)
    if path.exists():assert all(read(path)[k]==v for k,v in record.items())
    else:write_json(path,dict(locked_utc=engine.stamp(),**record))
    parallel(union_jobs,p['workers'])
    choices={}
    for family in p['baselines']:
        rows=candidates(p,family);win=min(rows,key=rank);pooled=min(rows,key=lambda r:(-metrics(r)['total'],*rank(r)))
        choices[family]=dict(score_leader=win['run_id'],pooled_leader=pooled['run_id'],features=win['features'],config=win['config'],ranked=[r['run_id'] for r in sorted(rows,key=rank)])
    path=HERE/'selection_lock.json'
    if path.exists():assert read(path)['selections']==choices
    else:write_json(path,dict(locked_utc=engine.stamp(),manifest_sha256=sha256(HERE/'manifest.json'),groups_lock_sha256=sha256(HERE/'groups_lock.json'),selections=choices,june_not_used=True))
    refresh('selection locked');print(json.dumps(choices,indent=2),flush=True)


def finalize():
    p=check();lock=read(HERE/'selection_lock.json');h=sha256(HERE/'selection_lock.json')
    d=pd.read_pickle(HERE/'feature_cache.pkl');june=d.loc[d.timestamp.ge('2025-06-01')&d.timestamp.lt('2025-07-01')]
    for family,s in lock['selections'].items():
        for rid in dict.fromkeys([s['score_leader'],s['pooled_leader']]):
            if rid==p['baselines'][family]['run_id']:continue
            folder=HERE/'runs'/rid;out=folder/'June_result.json'
            if out.exists():assert read(out)['selection_lock_sha256']==h;continue
            r=read(folder/'result.json');model=load_model(folder/('D3'+suffix(family)),family)
            score=predict(model,june,read(folder/'D3_schema.json'),family);t=r['folds'][2]['threshold_decision']['threshold']
            pred=june[['ID','unix_time','is_fraud']].copy();pred['score']=score;pred['decision']=(score>=t).astype('int8');pred.to_csv(folder/'June_predictions.csv.gz',index=False,compression='gzip')
            write_json(out,dict(run_id=rid,role='reused_diagnostic_not_blind_test',selection_lock_sha256=h,selected=evaluate(june.is_fraud,score,t)))
    write_json(HERE/'results.json',dict(completed_utc=engine.stamp(),new_fits=3*len(jobs_all(p)),selections=lock['selections'],manifest_sha256=sha256(HERE/'manifest.json'),selection_lock_sha256=h))
    refresh('complete; QA pending')


def refresh(stage):
    p=read(HERE/'protocol.json');jobs=jobs_all(p);n=sum((HERE/'runs'/j['run_id']/'result.json').exists() for j in jobs)
    text=f'# Raw third-tier variables at fixed retuned parameters\n\nStatus: {stage}; branches {n}/{len(jobs)}; fits {3*len(jobs)}.\n\n'
    text+='CBT01: depth10/800 trees/LR0.05/L2=30; XGT02: depth10/1200 trees/LR0.03/L2=30/child5. Existing CB16/XGB15 inputs unchanged. Only literal gender/state/city_pop/lat/long/merch_lat/merch_long added; no new feature engineering.\n\n'
    text+='Main score is equal-window mean absolute 50TP-100FN-5FP per10000; pooled total and window wins are separate diagnostics. Every initial branch is independently compared with its own retuned family baseline.\n\n'
    text+='| Family | Run | Added raw fields | Inputs | D1 score | D2 score | D3 score | Mean/10000 | Mean gain | Total score | Total gain | Wins |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for family,b in p['baselines'].items():
        base=read(ROOT/b['folder']/'result.json');bm=metrics(base)
        for r in sorted(candidates(p,family),key=rank):
            m=metrics(r);scores=[f['development_metrics']['utility'] for f in r['folds']];added=[c for c in r['features'] if c not in b['features']]
            wins=sum(a>z['development_metrics']['utility'] for a,z in zip(scores,base['folds']))
            text+=f'| {family} | {r["run_id"]} | '+(', '.join(added) or 'baseline')+f' | {len(r["features"])} | '+' | '.join(map(str,scores))+f' | {m["mean"]:.2f} | {m["mean"]-bm["mean"]:+.2f} | {m["total"]} | {m["total"]-bm["total"]:+} | {wins}/3 |\n'
    if (HERE/'selection_lock.json').exists():
        text+='\n## Locked leaders and June reused diagnosis\n\n| Family | View | Run | June score | FP | FN |\n|---|---|---|---:|---:|---:|\n'
        for family,s in read(HERE/'selection_lock.json')['selections'].items():
            b=p['baselines'][family]
            for view,rid in [('baseline',b['run_id']),('mean leader',s['score_leader']),('pooled leader',s['pooled_leader'])]:
                folder=ROOT/b['folder'] if rid==b['run_id'] else HERE/'runs'/rid
                if (folder/'June_result.json').exists():
                    m=read(folder/'June_result.json')['selected'];text+=f'| {family} | {view} | {rid} | {m["utility"]} | {m["FP"]} | {m["FN"]} |\n'
    if (HERE/'qa/verification.json').exists():
        q=read(HERE/'qa/verification.json');text+=f'\nQA {q["passed"]}/{q["total_checks"]}; {q["prediction_rows_checked"]:,} saved prediction rows checked.\n'
    text+='\nSelection and all unions are locked before new June scores. June and development windows were previously observed, not independent validation. Native models may learn interactions among raw inputs; no explicit new distances, transforms or crosses are constructed. No official test use or GitHub push.\n'
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8');write_json(HERE/'progress.json',dict(stage=stage,completed_branches=n,planned_branches=len(jobs),new_fits=3*len(jobs),updated_utc=engine.stamp()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',required=True,choices=['prepare','train','select','finalize','refresh']);stage=parser.parse_args().stage
    {'prepare':prepare,'train':train,'select':select,'finalize':finalize,'refresh':lambda:refresh('complete')}[stage]()
