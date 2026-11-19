"""Finite capacity search on fixed CB27/XGB26 engineered inputs; frozen before fitting."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import gc
import json
import platform
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAP = HERE.parent / 'capacity_comparison'
PRIOR = HERE.parent / 'selected_feature_engineering'
CACHE = PRIOR / 'feature_cache.pkl'
sys.path.insert(0, str(CAP))
import run_comparison as engine
from run_core import sha256, write_json, evaluate
from model_io import load_model, predict, suffix
DATA = None


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))


def prepare():
    for name in ['runs', 'qa']: (HERE/name).mkdir(parents=True, exist_ok=True)
    if (HERE/'manifest.json').exists(): check(); return
    current = read(PRIOR/'selected_models.json')
    assert read(PRIOR/'qa/verification.json')['all_passed']
    p = {k: current[k] for k in ['seed', 'categorical_features', 'catboost_fixed', 'xgboost_fixed', 'folds', 'utility']}
    p.update(experiment='v10_engineered_input_capacity_retuning', workers=4,
             primary='Maximum equal-window mean absolute official score/10000. Also lock/report pooled-score leader.',
             tie='Worst-window score/10000, smaller depth, fewer trees, stronger L2, run id.',
             stability='Report paired mean and positive-window count; no auxiliary-metric veto.',
             hypothesis='Engineered inputs may benefit from more trees, deeper trees or less constrained leaves. Test larger capacity against reused current baselines. Larger L2/min_child_weight constrain rather than enlarge capacity.',
             fixed='Exactly CB27/XGB26 ordered inputs, seed7406, previous fit/cal/dev windows, natural prevalence, weights/sampling/encoding unchanged.',
             thresholds='Exact tied-score maximum only on preceding calibration window; equal optimum fewer flags. No dev/June threshold search.',
             scope='Finite 9 CatBoost and 9 XGBoost configurations including two reused baselines. 16 new candidates, 48 fits. No adaptive grid, feature changes, or additional candidates.',
             june='Previously observed diagnostic. Only locked equal-window/pooled winners and baselines evaluated after both families locked. No reselection.',
             official_test='Never loaded or scored. No submission, upload or git push.',
             output='Markdown, JSON, necessary local model/prediction logs only.')
    p['baselines'] = {}; p['jobs'] = []
    cb = [
        ('CBE01',10,1200,30,.05,'more trees at unchanged learning rate'),
        ('CBE02',10,1600,30,.03,'more trees with smaller steps'),
        ('CBE03',12,800,30,.05,'deeper trees, unchanged budget'),
        ('CBE04',12,1200,30,.03,'deeper trees with more smaller steps'),
        ('CBE05',10,1200,10,.05,'more trees and weaker L2'),
        ('CBE06',12,800,60,.05,'deeper trees with stronger L2'),
        ('CBE07',10,1200,60,.05,'more trees with stronger L2'),
        ('CBE08',11,1000,30,.04,'intermediate depth and larger budget')]
    xgb = [
        ('XGE01',10,1800,30,5,.03,'more trees at unchanged learning rate'),
        ('XGE02',10,2000,30,5,.02,'more trees with smaller steps'),
        ('XGE03',12,1200,30,5,.03,'deeper trees, unchanged budget'),
        ('XGE04',12,1600,30,5,.02,'deeper trees with more smaller steps'),
        ('XGE05',10,1600,10,1,.03,'more trees and less constrained leaves'),
        ('XGE06',12,1200,60,10,.03,'deeper trees with stronger constraints'),
        ('XGE07',10,1600,60,10,.03,'more trees with stronger constraints'),
        ('XGE08',11,1600,30,5,.025,'intermediate depth and larger budget')]
    for family in ['catboost','xgboost']:
        old = current['models'][family]; rid = old['source_run']
        base = ROOT / old['source_folder']
        p['baselines'][family] = dict(folder=base.relative_to(ROOT).as_posix(),run_id=rid,features=old['features'],config=old['config'])
        assert read(base/'result.json')['features'] == old['features']
        assert read(base/'result.json')['config'] == old['config']
        assert len(old['features']) == (27 if family=='catboost' else 26)
        for row in cb if family=='catboost' else xgb:
            if family=='catboost':
                rid,depth,n,l2,lr,role=row
                config=dict(id=rid,depth=depth,iterations=n,l2_leaf_reg=l2,learning_rate=lr)
            else:
                rid,depth,n,l2,child,lr,role=row
                config=dict(id=rid,max_depth=depth,n_estimators=n,reg_lambda=l2,min_child_weight=child,learning_rate=lr)
            p['jobs'].append(dict(run_id=rid,family=family,config=config,features=old['features'],role=role))
    write_json(HERE/'protocol.json',p)
    paths=[HERE/'protocol.json',HERE/'run_retuning.py',PRIOR/'selected_models.json',PRIOR/'selection_lock.json',PRIOR/'qa/verification.json',
           PRIOR/'manifest.json',PRIOR/'protocol.json',PRIOR/'feature_definitions.py',PRIOR/'qa/feature_validation.json',CACHE,
           CAP/'run_comparison.py',CAP/'model_io.py',HERE.parent/'core_baseline/run_core.py',
           HERE.parent/'behavior_context/features.py',HERE.parent/'catboost_progression/features.py',
           HERE.parent/'behavior_context/qa/feature_validation.json',ROOT/'fraudTrain.csv']
    for b in p['baselines'].values(): paths.extend(x for x in (ROOT/b['folder']).iterdir() if x.is_file())
    write_json(HERE/'manifest.json',dict(started_utc=engine.stamp(),
        hashes={x.relative_to(ROOT).as_posix():sha256(x) for x in paths},
        runtime=dict(python=platform.python_version(),catboost=engine.catboost.__version__,xgboost=engine.xgboost.__version__,pandas=pd.__version__,numpy=np.__version__)))
    check(); refresh('prepared')
    print('Protocol frozen: 16 new configurations / 48 fits, plus two reused baselines.',flush=True)


def check():
    m=read(HERE/'manifest.json')
    assert all(sha256(ROOT/k)==v for k,v in m['hashes'].items()),'Frozen source/data/baseline changed'
    assert all(read(HERE.parent/'behavior_context/qa/feature_validation.json')['checks'].values())
    engine.HERE=HERE;engine.P=read(HERE/'protocol.json')
    return engine.P


def initialize():
    global DATA
    engine.HERE=HERE;engine.P=read(HERE/'protocol.json');DATA=pd.read_pickle(CACHE)


def fit_job(j):
    result=engine.fit_run(j['family'],j['run_id'],j['config'],j['features'],DATA)
    gc.collect();return result['run_id']


def train():
    p=check();groups={f:[j for j in p['jobs'] if j['family']==f] for f in p['baselines']}
    jobs=[groups[f][i] for i in range(max(map(len,groups.values()))) for f in groups if i<len(groups[f])]
    with ProcessPoolExecutor(max_workers=p['workers'],initializer=initialize) as pool:
        pending=[pool.submit(fit_job,j) for j in jobs]
        for future in as_completed(pending):
            print('COMPLETE '+future.result(),flush=True);refresh('running')
    refresh('training complete')


def metrics(r):
    v=[f['development_metrics']['utility_per_10000'] for f in r['folds']]
    return dict(mean=float(np.mean(v)),worst=float(min(v)),total=sum(f['development_metrics']['utility'] for f in r['folds']))


def rank(r):
    m=metrics(r);c=r['config']
    return (-m['mean'],-m['worst'],c.get('depth',c.get('max_depth')),c.get('iterations',c.get('n_estimators')),-c.get('l2_leaf_reg',c.get('reg_lambda')),r['run_id'])


def candidates(p,family):
    b=p['baselines'][family];rows=[read(ROOT/b['folder']/'result.json')]
    rows += [read(HERE/'runs'/j['run_id']/'result.json') for j in p['jobs'] if j['family']==family and (HERE/'runs'/j['run_id']/'result.json').exists()]
    return rows


def select():
    p=check();assert all((HERE/'runs'/j['run_id']/'result.json').exists() for j in p['jobs'])
    choices={}
    for family in p['baselines']:
        rows=candidates(p,family);winner=min(rows,key=rank)
        pooled=min(rows,key=lambda r:(-metrics(r)['total'],*rank(r)))
        choices[family]=dict(score_leader=winner['run_id'],pooled_leader=pooled['run_id'],features=winner['features'],config=winner['config'],ranked=[r['run_id'] for r in sorted(rows,key=rank)])
    path=HERE/'selection_lock.json'
    if path.exists(): assert read(path)['selections']==choices
    else:write_json(path,dict(locked_utc=engine.stamp(),manifest_sha256=sha256(HERE/'manifest.json'),selections=choices,june_not_used=True))
    refresh('selection locked');print(json.dumps(choices,indent=2),flush=True)


def finalize():
    p=check();lock=read(HERE/'selection_lock.json');h=sha256(HERE/'selection_lock.json')
    data=pd.read_pickle(CACHE);june=data.loc[data.timestamp.ge('2025-06-01')&data.timestamp.lt('2025-07-01')]
    for family,s in lock['selections'].items():
        for rid in dict.fromkeys([s['score_leader'],s['pooled_leader']]):
            if rid==p['baselines'][family]['run_id']:continue
            folder=HERE/'runs'/rid;path=folder/'June_result.json'
            if path.exists():assert read(path)['selection_lock_sha256']==h;continue
            r=read(folder/'result.json');model=load_model(folder/('D3'+suffix(family)),family)
            score=predict(model,june,read(folder/'D3_schema.json'),family);t=r['folds'][2]['threshold_decision']['threshold']
            pred=june[['ID','unix_time','is_fraud']].copy();pred['score']=score;pred['decision']=(score>=t).astype('int8')
            pred.to_csv(folder/'June_predictions.csv.gz',index=False,compression='gzip')
            write_json(path,dict(run_id=rid,selection_lock_sha256=h,role='reused_diagnostic_not_blind_test',selected=evaluate(june.is_fraud,score,t)))
    write_json(HERE/'results.json',dict(completed_utc=engine.stamp(),new_fits=3*len(p['jobs']),selections=lock['selections'],selection_lock_sha256=h,manifest_sha256=sha256(HERE/'manifest.json')))
    refresh('complete; QA pending')


def refresh(stage):
    p=read(HERE/'protocol.json');complete=sum((HERE/'runs'/j['run_id']/'result.json').exists() for j in p['jobs'])
    text='# Fixed-input parameter retuning\n\n'+f'Status: {stage}; complete configurations {complete}/{len(p["jobs"])}; new fits planned {3*len(p["jobs"])}.\n\n'
    text+='Fixed CB27 / XGB26 engineered input columns. Score = 50TP-100FN-5FP. Main rank is equal-window mean absolute score/10000; pooled total shown separately. Thresholds optimized only in preceding calibration windows. No official test predictions or Git push.\n\n'
    text+='More features do not imply a deeper optimum. Every new configuration tests equal/deeper trees and equal/larger tree budgets relative to its current engineered baseline; learning rate and constraints are varied in the predeclared finite grid. Larger L2/min_child_weight strengthen constraints. Full fixed grid is in protocol.json.\n\n'
    text+='| Family | Run | depth | Trees | LR | L2 | Child | D1 score | D2 score | D3 score | Mean/10000 | Mean gain | Total score | Total gain | Wins |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for family,b in p['baselines'].items():
        baseline=read(ROOT/b['folder']/'result.json');bm=metrics(baseline)
        for r in sorted(candidates(p,family),key=rank):
            m=metrics(r);c=r['config'];scores=[f['development_metrics']['utility'] for f in r['folds']]
            wins=sum(a>z['development_metrics']['utility'] for a,z in zip(scores,baseline['folds']))
            text+=f'| {family} | {r["run_id"]} | {c.get("depth",c.get("max_depth"))} | {c.get("iterations",c.get("n_estimators"))} | {c.get("learning_rate",p[family+"_fixed"]["learning_rate"])} | {c.get("l2_leaf_reg",c.get("reg_lambda"))} | {c.get("min_child_weight","-")} | '+ ' | '.join(map(str,scores))+f' | {m["mean"]:.2f} | {m["mean"]-bm["mean"]:+.2f} | {m["total"]} | {m["total"]-bm["total"]:+} | {wins}/3 |\n'
    if (HERE/'selection_lock.json').exists():
        text+='\n## Locked leaders and June reused diagnosis\n\n| Family | View | Run | June score | FP | FN |\n|---|---|---|---:|---:|---:|\n'
        for family,s in read(HERE/'selection_lock.json')['selections'].items():
            b=p['baselines'][family]
            for view,rid in [('baseline',b['run_id']),('equal-window leader',s['score_leader']),('pooled leader',s['pooled_leader'])]:
                folder=ROOT/b['folder'] if rid==b['run_id'] else HERE/'runs'/rid
                path=folder/'June_result.json'
                if path.exists():
                    m=read(path)['selected'];text+=f'| {family} | {view} | {rid} | {m["utility"]} | {m["FP"]} | {m["FN"]} |\n'
    if (HERE/'qa/verification.json').exists():
        q=read(HERE/'qa/verification.json');text+=f'\nQA: {q["passed"]}/{q["total_checks"]}; {q["prediction_rows_checked"]:,} saved prediction rows checked.\n'
    text+='\nDevelopment windows and June have been repeatedly observed. Candidate ranking is research selection, not independent validation. Inputs are fixed; no old drops are restored and no third-tier variables are tested in this round.\n'
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8')
    write_json(HERE/'progress.json',dict(stage=stage,completed_configurations=complete,planned_configurations=len(p['jobs']),new_fits_planned=3*len(p['jobs']),updated_utc=engine.stamp()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',required=True,choices=['prepare','train','select','finalize','refresh'])
    stage=parser.parse_args().stage
    {'prepare':prepare,'train':train,'select':select,'finalize':finalize,'refresh':lambda:refresh('complete')}[stage]()
