"""Fixed current parameters; ablation of eleven newly engineered model inputs."""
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
PRIOR=HERE.parent/'engineered_retuning'
FEATURES=HERE.parent/'selected_feature_engineering'
CACHE=FEATURES/'feature_cache.pkl'
CAP=HERE.parent/'capacity_comparison'
OLD_CACHE=HERE.parent/'behavior_context/feature_cache.pkl'
sys.path.insert(0,str(CAP))
import run_comparison as engine
from run_core import sha256,write_json,evaluate
from model_io import load_model,predict,suffix
sys.path.insert(0,str(FEATURES))
from feature_definitions import INPUTS, NEW, GROUPS, DEFINITIONS, build
DATA=None


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def prepare():
    for name in ['runs','qa']:(HERE/name).mkdir(parents=True,exist_ok=True)
    if (HERE/'manifest.json').exists():check();return
    chosen=read(PRIOR/'selected_models.json');assert read(PRIOR/'qa/verification.json')['all_passed']
    p={k:chosen[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    p.update(experiment='v11_new_feature_ablation',workers=4,
        primary='Equal-window mean absolute official score/10000; pooled leader reported separately.',
        fixed='Current mean leaders CBE01 CB27 and XGE05 XGB26. Exact numeric parameters, existing feature values, order, seed, windows and native adapters unchanged.',
        interpretation='Remove model input columns only, never recompute related features. Conditional contribution in this representation, not causal attribution or deletion of underlying information.',
        initial='Per family: eleven leave-one-new-column-out branches, five whole natural-group drops, one all-eleven drop: 34 branches / 102 fits.',
        conditional='After every initial branch: per family jointly drop all mean-positive single deletions, and all mean-positive single deletions improving >=2/3 windows. Also keep only the top THREE new columns ranked by mean score loss on single deletion, ties original NEW order. Deduplicate all sets against initial and earlier conditional branches. At most six further branches / eighteen fits. No iterative search.',
        selection='Rank all candidates and baseline by mean score, worst-window score, fewer columns, run id. Auxiliary metrics do not veto selection.',
        thresholds='Exact preceding-calibration score optimum, tied-score groups together, equal optima fewer flags; no development/June threshold tuning.',
        june='Previously observed diagnostic. Lock both mean and pooled leaders before new June predictions. No reselection.',
        official_test='No official-test loading/scoring/submission or Git push.',output='MD/JSON/CSV; local models/predictions only.')
    p['new_fields']=NEW;p['natural_groups']=GROUPS;p['feature_definitions']=DEFINITIONS;p['baselines']={};p['jobs']=[]
    initial=[dict(id='drop__'+c,dropped=[c],kind='single') for c in NEW]
    initial += [dict(id='dropgroup__'+g['id'],dropped=g['add'],kind='group') for g in GROUPS]
    initial += [dict(id='drop_all_new',dropped=NEW,kind='all_new')]
    for family,tag in [('catboost','CBA'),('xgboost','XGA')]:
        b=chosen['models'][family];base=read(ROOT/b['source_folder']/'result.json')
        assert base['config']==b['config'] and base['features']==b['features'] and set(NEW)<=set(b['features'])
        p['baselines'][family]=dict(folder=b['source_folder'],run_id=b['source_run'],features=b['features'],config=b['config'],tag=tag)
        for g in initial:p['jobs'].append(dict(run_id=tag+'__'+g['id'],family=family,kind=g['kind'],dropped=g['dropped'],features=[c for c in b['features'] if c not in g['dropped']],config=b['config']))
    write_json(HERE/'protocol.json',p)
    paths=[HERE/'run_ablation.py',HERE/'protocol.json',CACHE,FEATURES/'feature_definitions.py',FEATURES/'qa/feature_validation.json',
        PRIOR/'selected_models.json',PRIOR/'selection_lock.json',PRIOR/'qa/verification.json',CAP/'run_comparison.py',CAP/'model_io.py',HERE.parent/'core_baseline/run_core.py',ROOT/'fraudTrain.csv']
    for b in p['baselines'].values():paths.extend(x for x in (ROOT/b['folder']).iterdir() if x.is_file())
    write_json(HERE/'manifest.json',dict(started_utc=engine.stamp(),hashes={x.relative_to(ROOT).as_posix():sha256(x) for x in paths},runtime=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,catboost=engine.catboost.__version__,xgboost=engine.xgboost.__version__)))
    check();refresh('prepared');print('Frozen 34 initial branches / 102 fits; at most 6 conditional branches / 18 fits.',flush=True)


def check():
    m=read(HERE/'manifest.json');assert all(sha256(ROOT/k)==v for k,v in m['hashes'].items()),'Frozen source/cache/baseline changed'
    assert all(read(FEATURES/'qa/feature_validation.json')['checks'].values())
    engine.HERE=HERE;engine.P=read(HERE/'protocol.json');return engine.P


def initialize():
    global DATA
    engine.HERE=HERE;engine.P=read(HERE/'protocol.json');DATA=pd.read_pickle(CACHE)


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
    jobs=[parts[f][i] for i in range(17) for f in parts]
    parallel(jobs,p['workers']);refresh('initial branches complete')


def metrics(r):
    v=[f['development_metrics']['utility_per_10000'] for f in r['folds']]
    return dict(mean=float(np.mean(v)),worst=float(min(v)),total=sum(f['development_metrics']['utility'] for f in r['folds']))


def rank(r):
    m=metrics(r);return (-m['mean'],-m['worst'],len(r['features']),r['run_id'])


def jobs_all(p):return p['jobs']+(read(HERE/'groups_lock.json')['conditional_jobs'] if (HERE/'groups_lock.json').exists() else [])


def candidates(p,family):
    b=p['baselines'][family]
    return [read(ROOT/b['folder']/'result.json')]+[read(HERE/'runs'/j['run_id']/'result.json') for j in jobs_all(p) if j['family']==family and (HERE/'runs'/j['run_id']/'result.json').exists()]


def select():
    p=check();assert all((HERE/'runs'/j['run_id']/'result.json').exists() for j in p['jobs'])
    jobs=[];decisions={}
    for family,b in p['baselines'].items():
        bm=metrics(read(ROOT/b['folder']/'result.json'))['mean'];base=read(ROOT/b['folder']/'result.json')
        singles=[j for j in p['jobs'] if j['family']==family and j['kind']=='single'];rows=[]
        for j in singles:
            r=read(HERE/'runs'/j['run_id']/'result.json');gain=metrics(r)['mean']-bm
            wins=sum(a['development_metrics']['utility']>z['development_metrics']['utility'] for a,z in zip(r['folds'],base['folds']))
            rows.append(dict(feature=j['dropped'][0],gain=gain,wins=wins))
        top3=[r['feature'] for r in sorted(rows,key=lambda r:(r['gain'],NEW.index(r['feature'])))[:3]]
        sets=[('mean_positive',[r['feature'] for r in rows if r['gain']>1e-9]),
              ('stable_positive',[r['feature'] for r in rows if r['gain']>1e-9 and r['wins']>=2]),
              ('keep_top3',[c for c in NEW if c not in top3])]
        decisions[family]=dict(singles=rows,top3_by_conditional_loss=top3,sets={})
        for label,dropped in sets:
            existing=next((j for j in p['jobs']+jobs if j['family']==family and set(j['dropped'])==set(dropped)),None)
            need=len(dropped)>=2 and existing is None
            if need:
                rid=b['tag']+'__'+label
                jobs.append(dict(run_id=rid,family=family,kind=label,dropped=dropped,features=[c for c in b['features'] if c not in dropped],config=b['config']))
            else:rid=existing['run_id'] if existing else b['run_id']
            decisions[family]['sets'][label]=dict(dropped=dropped,run_id=rid,new_fit=need)
    record=dict(manifest_sha256=sha256(HERE/'manifest.json'),decisions=decisions,conditional_jobs=jobs)
    path=HERE/'groups_lock.json'
    if path.exists():assert all(read(path)[k]==v for k,v in record.items())
    else:write_json(path,dict(locked_utc=engine.stamp(),**record))
    parallel(jobs,p['workers']);choices={}
    for family in p['baselines']:
        rows=candidates(p,family);win=min(rows,key=rank);pooled=min(rows,key=lambda r:(-metrics(r)['total'],*rank(r)))
        choices[family]=dict(score_leader=win['run_id'],pooled_leader=pooled['run_id'],features=win['features'],config=win['config'],ranked=[r['run_id'] for r in sorted(rows,key=rank)])
    path=HERE/'selection_lock.json'
    if path.exists():assert read(path)['selections']==choices
    else:write_json(path,dict(locked_utc=engine.stamp(),manifest_sha256=sha256(HERE/'manifest.json'),groups_lock_sha256=sha256(HERE/'groups_lock.json'),selections=choices,june_not_used=True))
    refresh('selection locked');print(json.dumps(choices,indent=2),flush=True)


def finalize():
    p=check();lock=read(HERE/'selection_lock.json');h=sha256(HERE/'selection_lock.json')
    d=pd.read_pickle(CACHE);june=d.loc[d.timestamp.ge('2025-06-01')&d.timestamp.lt('2025-07-01')]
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
    text=f'# Ablation of eleven newly engineered inputs\n\nStatus: {stage}; branches {n}/{len(jobs)}; new fits {3*len(jobs)}.\n\n'
    text+='Fixed CBE01 CB27 / XGE05 XGB26 parameters. Only new model input columns removed; all other feature values unchanged. Mean absolute official score per10000 is primary; pooled total shown separately. Positive deletion gain means the smaller input set scored better.\n\n'
    text+='| Family | Run | Removed inputs | Inputs | D1 score | D2 score | D3 score | Mean/10000 | Mean gain | Total score | Total gain | Wins |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for family,b in p['baselines'].items():
        base=read(ROOT/b['folder']/'result.json');bm=metrics(base)
        for r in sorted(candidates(p,family),key=rank):
            m=metrics(r);scores=[f['development_metrics']['utility'] for f in r['folds']];dropped=[c for c in b['features'] if c not in r['features']]
            wins=sum(a>z['development_metrics']['utility'] for a,z in zip(scores,base['folds']))
            text+=f'| {family} | {r["run_id"]} | '+(', '.join(dropped) or 'full baseline')+f' | {len(r["features"])} | '+' | '.join(map(str,scores))+f' | {m["mean"]:.2f} | {m["mean"]-bm["mean"]:+.2f} | {m["total"]} | {m["total"]-bm["total"]:+} | {wins}/3 |\n'
    if (HERE/'selection_lock.json').exists():
        text+='\n## Locked leaders and reused June diagnosis\n\n| Family | View | Run | June score | FP | FN |\n|---|---|---|---:|---:|---:|\n'
        for family,s in read(HERE/'selection_lock.json')['selections'].items():
            b=p['baselines'][family]
            for view,rid in [('baseline',b['run_id']),('mean leader',s['score_leader']),('pooled leader',s['pooled_leader'])]:
                folder=ROOT/b['folder'] if rid==b['run_id'] else HERE/'runs'/rid
                if (folder/'June_result.json').exists():
                    m=read(folder/'June_result.json')['selected'];text+=f'| {family} | {view} | {rid} | {m["utility"]} | {m["FP"]} | {m["FN"]} |\n'
    if (HERE/'qa/verification.json').exists():
        q=read(HERE/'qa/verification.json');text+=f'\nQA {q["passed"]}/{q["total_checks"]}; {q["prediction_rows_checked"]:,} saved prediction rows checked.\n'
    text+='\nInitial single/group/all-new deletions and deduplicated positive-drop unions/top-three-only probes are predeclared. Top-three is a heuristic chosen on reused development data, not an optimal subset proof. Choices locked before new June diagnosis. Neither development nor June is independent blind validation. No official test scoring or push.\n'
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8');write_json(HERE/'progress.json',dict(stage=stage,completed_branches=n,planned_branches=len(jobs),new_fits=3*len(jobs),updated_utc=engine.stamp()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',required=True,choices=['prepare','train','select','finalize','refresh']);stage=parser.parse_args().stage
    {'prepare':prepare,'train':train,'select':select,'finalize':finalize,'refresh':lambda:refresh('complete')}[stage]()
