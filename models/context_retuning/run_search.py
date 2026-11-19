"""Finite capacity grid on fixed latest CB40/XGB40, with reusable fold checkpoints."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import argparse, copy, json, sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PRIOR=HERE.parent/'new_context'
sys.path.insert(0,str(PRIOR))
import run as engine
from run_core import write_json,sha256,select_threshold,evaluate,check_cost_logic
from model_io import parameters

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def prepare():
    for name in ['runs','qa']:(HERE/name).mkdir(parents=True,exist_ok=True)
    if (HERE/'protocol.json').exists():return
    source=HERE.parent/'context_addback'
    assert read(source/'qa/verification.json')['all_passed']
    current=read(source/'selected_models.json')
    p={k:current[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    p.update(baseline_models=copy.deepcopy(current['models']),workers=6,jobs=[],
        grid_axes=dict(catboost=dict(depth=[10,11,12],iterations=[1000,1400],l2_leaf_reg=[10,30,60]),
            xgboost=dict(max_depth=[10,11,12],n_estimators=[1600,2200],reg_lambda=[10,30],min_child_weight=[1,5])),
        scope='42 grid configurations including two reused baseline centers;40 new configurations/120 fits. Fixed ordered40 inputs per family.',
        primary='Highest equal-window mean absolute competition score/10000; pooled-score leader also recorded.',
        tie='Lower depth, fewer trees, stronger L2, then run_id; score always primary.',
        fixed='Learning rates CB.05/XGB.03, seed7406, unweighted losses, sampling, categorical adapters, forward folds and prior-calibration exact tied-score threshold unchanged. Six processes, four native threads each.',
        boundaries='No adaptive extension, feature edits, class weights, test reading, submission, native weight sealing or push.',
        june='Only locked mean/pooled winners and baseline diagnostic after all development rankings frozen; no reselection.',
        limitations='Development and June repeatedly inspected; search gains are not independent validation.')
    for family,b in p['baseline_models'].items():
        assert len(b['features'])==40
        before=read(ROOT/b['source_folder']/'result.json')
        assert before['features']==b['features'] and before['config']==b['config']
        assert parameters(p,family,b['config'])==before['folds'][0]['parameters']
        axes=p['grid_axes'][family];keys=list(axes);skipped=0
        for i,values in enumerate(product(*(axes[k] for k in keys)),1):
            config={**b['config'],**dict(zip(keys,values))}
            if all(config[k]==b['config'][k] for k in keys):skipped+=1;continue
            config['id']=('CB' if family=='catboost' else 'XG')+f'R{i:02d}'
            p['jobs'].append(dict(family=family,run_id=family+'__'+config['id'],config=config,features=b['features']))
        assert skipped==1
    assert len(p['jobs'])==40
    p.update(total_configurations=40,total_fits=120)
    write_json(HERE/'protocol.json',p)
    paths=[HERE/'protocol.json',HERE/'run_search.py',source/'selected_models.json',source/'qa/verification.json',
        PRIOR/'run.py',PRIOR/'features.py',PRIOR/'new_features.pkl',engine.BASE,
        HERE.parent/'capacity_comparison/model_io.py',HERE.parent/'core_baseline/run_core.py',ROOT/'fraudTrain.csv']
    paths += [ROOT/b['source_folder']/'result.json' for b in p['baseline_models'].values()]
    write_json(HERE/'manifest.json',dict(hashes={x.relative_to(ROOT).as_posix():sha256(x) for x in paths},started_utc=pd.Timestamp.now(tz='UTC').isoformat()))

def check():
    for name,h in read(HERE/'manifest.json')['hashes'].items():assert sha256(ROOT/name)==h,name
    check_cost_logic()

def initialize():
    engine.HERE=HERE
    p=read(HERE/'protocol.json');base=pd.read_pickle(engine.BASE);new=pd.read_pickle(PRIOR/'new_features.pkl')
    assert np.array_equal(base.ID,new.ID)
    needed=list(dict.fromkeys(['ID','timestamp','is_fraud']+[c for b in p['baseline_models'].values() for c in b['features']]))
    data=base[[c for c in needed if c in base.columns]].copy()
    for c in needed:
        if c not in data.columns:data[c]=new[c].to_numpy()
    engine.DATA=data
    print('WORKER_READY',flush=True)

def fit(job):
    engine.HERE=HERE
    return engine.fit_job(job)

def progress(stage):
    p=read(HERE/'protocol.json')
    write_json(HERE/'progress.json',dict(stage=stage,
        completed_configurations=sum((HERE/'runs'/j['run_id']/'result.json').exists() for j in p['jobs']),
        total_configurations=p['total_configurations'],completed_fits=sum(len(list((HERE/'runs'/j['run_id']).glob('D*_result.json'))) for j in p['jobs']),
        total_fits=p['total_fits'],updated_utc=pd.Timestamp.now(tz='UTC').isoformat()))

def train():
    p=read(HERE/'protocol.json')
    jobs=sorted(p['jobs'],key=lambda j:(j['config'].get('depth',j['config'].get('max_depth')),j['run_id']))
    jobs=[j for j in jobs if not (HERE/'runs'/j['run_id']/'result.json').exists()]
    with ProcessPoolExecutor(max_workers=p['workers'],initializer=initialize) as pool:
        for future in as_completed([pool.submit(fit,j) for j in jobs]):
            print('COMPLETE '+future.result(),flush=True);progress('training')

def metrics(r):
    values=[f['development_metrics']['utility_per_10000'] for f in r['folds']]
    return dict(mean=float(np.mean(values)),normalized=values,total=sum(f['development_metrics']['utility'] for f in r['folds']))

def complexity(r):
    c=r['config'];return (c.get('depth',c.get('max_depth')),c.get('iterations',c.get('n_estimators')),-c.get('l2_leaf_reg',c.get('reg_lambda')),r['run_id'])

def select():
    p=read(HERE/'protocol.json');results={};choices={}
    for family,b in p['baseline_models'].items():
        bm=metrics(read(ROOT/b['source_folder']/'result.json'))
        rows=[dict(family=family,run_id='baseline',features=b['features'],config=b['config'],source_folder=b['source_folder'],**bm)]
        for j in p['jobs']:
            if j['family']==family:
                rows.append({**j,**metrics(read(HERE/'runs'/j['run_id']/'result.json')), 'source_folder':'models/context_retuning/runs/'+j['run_id']})
        for r in rows:
            diff=np.array(r['normalized'])-bm['normalized']
            r.update(mean_gain=float(diff.mean()),total_gain=r['total']-bm['total'],window_gains=diff.tolist(),wins=int((diff>1e-9).sum()))
        rows.sort(key=lambda r:(-r['mean'],*complexity(r)))
        pooled=min(rows,key=lambda r:(-r['total'],*complexity(r)))
        choices[family]=dict(mean_winner=rows[0]['run_id'],pooled_winner=pooled['run_id'])
        results[family]=dict(baseline=bm,ranked=rows)
    write_json(HERE/'selection_lock.json',dict(selections=choices,june_not_used=True))
    write_json(HERE/'development_results.json',results)
    progress('development locked; QA pending')

def verify_and_finalize():
    p=read(HERE/'protocol.json');results=read(HERE/'development_results.json');lock=read(HERE/'selection_lock.json')['selections']
    data=pd.read_pickle(engine.BASE);folds_checked=0;rows_checked=0
    for j in p['jobs']:
        family=j['family'];b=p['baseline_models'][family];folder=HERE/'runs'/j['run_id'];r=read(folder/'result.json')
        assert r['features']==b['features'] and r['config']==j['config']
        before=read(ROOT/b['source_folder']/'result.json')
        for f,record,base in zip(p['folds'],r['folds'],before['folds']):
            assert record['parameters']==parameters(p,family,j['config']) and record['fit_n']==base['fit_n']
            a=np.load(folder/(f['name']+'_scores.npz'))
            cal=data.loc[data.timestamp.ge(f['fit_end'])&data.timestamp.lt(f['threshold_end'])]
            dev=data.loc[data.timestamp.ge(f['dev_start'])&data.timestamp.lt(f['dev_end'])]
            assert np.array_equal(cal.ID,a['cal_id']) and np.array_equal(dev.ID,a['dev_id'])
            assert np.isfinite(a['cal']).all() and np.isfinite(a['dev']).all()
            dec=select_threshold(cal.is_fraud,a['cal']);assert dec==record['threshold_decision']
            y=dev.is_fraud.to_numpy();pred=a['dev']>=dec['threshold'];m=record['development_metrics']
            tp=int(((y==1)&pred).sum());fp=int(((y==0)&pred).sum());fn=int(((y==1)&~pred).sum())
            assert (tp,fp,fn)==(m['TP'],m['FP'],m['FN']) and m['utility']==50*tp-100*fn-5*fp
            assert m['utility_per_10000']==m['utility']*10000/len(dev)
            folds_checked+=1;rows_checked+=len(cal)+len(dev)
    assert folds_checked==120
    june=data.loc[data.timestamp.ge('2025-06-01')&data.timestamp.lt('2025-07-01')]
    registry={k:p[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    registry.update(models={},native_weights_saved=False,selection_basis=p['primary'],limitations=p['limitations'])
    text='# 固定40/40输入的容量搜索\n\n42组网格配置（2组复用基线），新增120次拟合；6进程，每模型4线程。等窗口平均score/万笔为主，汇总总分为辅。未启用类别加权。\n'
    flat=[]
    for family,out in results.items():
        text+=f'\n## {family}\n\n|配置|参数|平均/万笔|增量/万笔|总分增量|提分窗|\n|---|---|---:|---:|---:|---:|\n'
        for r in out['ranked']:
            if r['run_id'] in {'baseline',lock[family]['mean_winner'],lock[family]['pooled_winner']}:
                folder=ROOT/r['source_folder'];native=read(folder/'result.json');a=np.load(folder/'June_scores.npz')
                assert np.array_equal(june.ID,a['ID'])
                r['june_diagnostic']=evaluate(june.is_fraud,a['score'],native['folds'][-1]['threshold_decision']['threshold'])
            text+=f'|{r["run_id"]}|{json.dumps(r["config"])}|{r["mean"]:.2f}|{r["mean_gain"]:+.2f}|{r["total_gain"]:+}|{r["wins"]}/3|\n'
            flat.append(dict(family=family,run_id=r['run_id'],**{k:r[k] for k in ['mean','mean_gain','total','total_gain','wins']},**{f'D{i+1}_gain':v for i,v in enumerate(r['window_gains'])}))
        best=out['ranked'][0];registry['models'][family]={k:best[k] for k in ['features','config','source_folder','run_id','mean','mean_gain']}
        text+=f'\n均值候选：{lock[family]["mean_winner"]}；总分候选：{lock[family]["pooled_winner"]}。逐窗增量及六月复用诊断见results.json，不据六月重选。\n'
    text+='\n这些是反复使用的本地开发窗口，不是独立验证。未读取官方test、未生成或提交预测、未保存原生权重、未push。固定源码/参数/schema/紧凑概率保留用于审计；不能仅因输入增加就断言需要更复杂模型。\n'
    write_json(HERE/'qa/verification.json',dict(all_passed=True,folds_checked=folds_checked,prediction_rows_checked=rows_checked,checks='Frozen hashes, fixed ordered features, exact declared hyperparameters, fit row counts, score IDs, calibration thresholds, confusion counts and utility.'))
    write_json(HERE/'results.json',results);write_json(HERE/'selected_models.json',registry)
    pd.DataFrame(flat).to_csv(HERE/'search_scores.csv',index=False,encoding='utf-8-sig')
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8')
    progress('complete; QA passed')
    write_json(HERE/'execution_context.json',dict(status='complete; QA passed',workers=6,total_fits=120))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    prepare();check();progress('prepared; preflight passed')
    if not args.prepare_only:
        train();select();verify_and_finalize();check();print('ALL_COMPLETE',flush=True)
