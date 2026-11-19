"""CatBoost depth8/10 x raw category x global frequency factorial; fixed other parameters."""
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
    source=HERE.parent/'context_retuning'
    assert read(source/'qa/verification.json')['all_passed']
    current=read(source/'selected_models.json')
    p={k:current[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    from features import GROUPS
    frequency=GROUPS['global_frequency']
    baseline=copy.deepcopy(current['models']['catboost'])
    assert len(baseline['features'])==40 and 'category' not in baseline['features']
    assert not set(frequency).intersection(baseline['features']) and len(frequency)==20
    assert baseline['config']==dict(id='CBG02',depth=10,iterations=1000,l2_leaf_reg=30,learning_rate=.05)
    p.update(baseline_models={'catboost':baseline},workers=6,jobs=[],
        factorial_axes=dict(depth=[8,10],category_enabled=[False,True],frequency_enabled=[False,True]),
        frequency_features=frequency,
        scope='CatBoost2x2x2 factorial,8 configurations including reused depth10/category-off/frequency-off baseline;7 new configurations/21 fits. XGBoost unchanged.',
        primary='Highest equal-window mean absolute competition score/10000; also record pooled-score leader.',
        tie='Shallower, fewer inputs, then run_id; score always primary.',
        fixed='1000 trees, learning_rate.05,L2=30,seed7406,unweighted loss,all remaining parameters,forward folds,fit-only categorical adaptation and prior calibration unchanged.6 processes x4 native threads.',
        thresholds='Exact tied-score utility maximum on preceding calibration; equal utility fewer flags.',
        boundaries='No adaptive combinations, feature recomputation, other HPO, fusion, validation-policy change, test access, prediction/submission, native weights or Git push.',
        june='Only locked winners and baseline diagnostic after development ranking. No reselection.',
        limitations='Development/June repeatedly inspected; interaction contrasts are descriptive local effects, not significance tests.')
    baseline['category_enabled']=False;baseline['frequency_enabled']=False
    for i,(depth,cat,freq) in enumerate(product([8,10],[False,True],[False,True]),1):
        if (depth,cat,freq)==(10,False,False):continue
        config={**baseline['config'],'id':f'CBI{i:02d}','depth':depth}
        features=baseline['features']+(['category'] if cat else [])+(frequency if freq else [])
        p['jobs'].append(dict(family='catboost',run_id=f'cb_d{depth}_category{int(cat)}_frequency{int(freq)}',config=config,features=features,category_enabled=cat,frequency_enabled=freq))
    assert len(p['jobs'])==7
    p.update(total_configurations=7,total_fits=21)
    write_json(HERE/'protocol.json',p)
    paths=[HERE/'protocol.json',HERE/'run_interaction.py',source/'selected_models.json',source/'qa/verification.json',
        PRIOR/'run.py',PRIOR/'features.py',PRIOR/'new_features.pkl',PRIOR/'qa/feature_checks.json',engine.BASE,
        HERE.parent/'capacity_comparison/model_io.py',HERE.parent/'core_baseline/run_core.py',ROOT/'fraudTrain.csv',
        ROOT/baseline['source_folder']/'result.json']
    paths += list((ROOT/baseline['source_folder']).glob('D*_scores.npz'))
    write_json(HERE/'manifest.json',dict(hashes={x.relative_to(ROOT).as_posix():sha256(x) for x in paths},started_utc=pd.Timestamp.now(tz='UTC').isoformat()))

def check():
    for name,h in read(HERE/'manifest.json')['hashes'].items():assert sha256(ROOT/name)==h,name
    check_cost_logic()

def initialize():
    engine.HERE=HERE
    p=read(HERE/'protocol.json');base=pd.read_pickle(engine.BASE);new=pd.read_pickle(PRIOR/'new_features.pkl')
    assert np.array_equal(base.ID,new.ID)
    needed=list(dict.fromkeys(['ID','timestamp','is_fraud']+[c for b in list(p['baseline_models'].values())+p['jobs'] for c in b['features']]))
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
    return (r['config']['depth'],len(r['features']),r['run_id'])


def select():
    p=read(HERE/'protocol.json');results={};choices={}
    for family,b in p['baseline_models'].items():
        bm=metrics(read(ROOT/b['source_folder']/'result.json'))
        rows=[dict(family=family,run_id='baseline',features=b['features'],config=b['config'],source_folder=b['source_folder'],category_enabled=False,frequency_enabled=False,**bm)]
        for j in p['jobs']:
            if j['family']==family:
                rows.append({**j,**metrics(read(HERE/'runs'/j['run_id']/'result.json')), 'source_folder':'models/category_frequency_depth/runs/'+j['run_id']})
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
        assert r['features']==j['features'] and r['config']==j['config']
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
            assert np.isclose(m['utility_per_10000'],m['utility']*10000/len(dev),rtol=0,atol=1e-9)
            folds_checked+=1;rows_checked+=len(cal)+len(dev)
    assert folds_checked==21
    june=data.loc[data.timestamp.ge('2025-06-01')&data.timestamp.lt('2025-07-01')]
    registry={k:p[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    registry.update(models={},native_weights_saved=False,selection_basis=p['primary'],limitations=p['limitations'])
    text='# CatBoost深度×category×全局频率交互\n\n8组完整因子配置（1组复用基线），新增21次拟合；6进程，每模型4线程。等窗口平均score/万笔为主，汇总总分为辅。未启用类别加权。\n'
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
    write_json(HERE/'execution_context.json',dict(status='complete; QA passed',workers=6,total_fits=21))

def interaction_report():
    p=read(HERE/'protocol.json');out=read(HERE/'results.json')['catboost'];rows=out['ranked']
    cells={(r['config']['depth'],r['category_enabled'],r['frequency_enabled']):r for r in rows}
    assert len(cells)==8
    def score(depth,cat,freq):return np.array(cells[(depth,cat,freq)]['normalized'])
    effects=[]
    def add(name,condition,value):effects.append(dict(effect=name,condition=condition,window_effects=value.tolist(),mean_effect=float(value.mean())))
    for depth in [8,10]:
        for freq in [False,True]:add('category_addition',dict(depth=depth,frequency_enabled=freq),score(depth,True,freq)-score(depth,False,freq))
        for cat in [False,True]:add('frequency_addition',dict(depth=depth,category_enabled=cat),score(depth,cat,True)-score(depth,cat,False))
        value=score(depth,True,True)-score(depth,False,True)-score(depth,True,False)+score(depth,False,False)
        add('category_x_frequency',dict(depth=depth),value)
    for cat,freq in product([False,True],[False,True]):add('depth8_minus_depth10',dict(category_enabled=cat,frequency_enabled=freq),score(8,cat,freq)-score(10,cat,freq))
    value=(score(8,True,True)-score(8,False,True)-score(8,True,False)+score(8,False,False))-(score(10,True,True)-score(10,False,True)-score(10,True,False)+score(10,False,False))
    add('depth_x_category_x_frequency',{},value)
    write_json(HERE/'interaction_effects.json',dict(unit='score per10000',contrasts=effects,interpretation='Paired contrasts within same development windows; descriptive, not independent significance.'))
    best=rows[0]
    text='# CatBoost交互实验结论\n\n完整2×2×2因子设计，8配置，21次新增拟合。1000树、LR.05、L2=30、seed7406和前推校准规则固定。当前40项基线保留；不改XGBoost。\n\n'
    text+=f'基线平均{out["baseline"]["mean"]:.2f}/万笔；最佳已测试{best["run_id"]}，{len(best["features"])}项，均值{best["mean"]:.2f}，增量{best["mean_gain"]:+.2f}，总分增量{best["total_gain"]:+}，{best["wins"]}/3窗改善。\n\n'
    text+='|深度|category|全局频率20项|输入数|平均/万笔|增量/万笔|总分增量|提分窗|\n|---:|---|---|---:|---:|---:|---:|---:|\n'
    for (depth,cat,freq),r in sorted(cells.items()):text+=f'|{depth}|{cat}|{freq}|{len(r["features"])}|{r["mean"]:.2f}|{r["mean_gain"]:+.2f}|{r["total_gain"]:+}|{r["wins"]}/3|\n'
    text+='\n## 条件效应\n\n|比较|条件|平均变化/万笔|\n|---|---|---:|\n'
    for e in effects:text+=f'|{e["effect"]}|{json.dumps(e["condition"])}|{e["mean_effect"]:+.2f}|\n'
    text+='\n差异中的差异仅用于描述条件依赖，不是因果或统计显著性结论；不能从单项收益相加推断联合收益。完整逐窗变化见results.json/interaction_effects.json。六月仅锁定后复用诊断，开发反复被观察，公开/隐藏分数未知。无官方test读取、新提交、融合或其他调参；未封存原生权重。\n'
    (HERE/'FINDINGS.md').write_text(text,encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    prepare();check();progress('prepared; preflight passed')
    if not args.prepare_only:
        train();select();verify_and_finalize();interaction_report();check();print('ALL_COMPLETE',flush=True)
