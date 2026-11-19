"""Earlier two engineering rounds ablated conditionally on current CB41/XGB40. Six worker processes; historical evidence remains unchanged."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy,json,sys,time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];PRIOR=HERE.parent/'new_context'
sys.path.insert(0,str(PRIOR))
import run as engine
from features import GROUPS,ALL
from run_core import write_json,sha256,select_threshold,evaluate,check_cost_logic

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

ROUND1=['count_1h','distinct_merchants_1h','amount_to_mean_7d','mean_7d_to_past_mean','hour_unusualness','category_past_share','amount_to_shrunk_category_mean']

def prepare():
    for name in ['runs','qa']:(HERE/name).mkdir(parents=True,exist_ok=True)
    if (HERE/'protocol.json').exists():return
    current=read(HERE.parent/'context_ablation/selected_models.json')
    earlier=read(HERE.parent/'selected_feature_engineering/selected_models.json')
    p={k:current[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    p.update(baseline_models=copy.deepcopy(current['models']),workers=6,jobs=[],groups={},
        scope='Earlier two engineering rounds, retained inputs only: CB17/XGB15 single deletions, two round groups and their union per family;38 configurations/114 fits. Current CB41/XGB40 baselines reused.',
        fixed='All model hyperparameters, unweighted objectives, four native threads, seed, ordered rows, forward folds and fit-only vocab unchanged.',
        primary='Equal-window mean absolute score/10000; pooled total secondary.',
        thresholds='Exact tied-score utility maximum on prior calibration; equal utility fewer flags.',
        near_zero=dict(mean_absolute_change_max=5.,each_window_absolute_change_max=10.),
        stable_improvement='Mean gain>5 and at least2/3 windows improve.',
        semantics='Input-column removal only; dependent representations remain unchanged. Singles are not mechanically combined.',
        preserved='Prior experiments and current selected registry unchanged. Latest15 context fields remain in every candidate.',
        official_test='Never loaded; no upload, prediction submission, HPO or native model sealing.',
        june='Previously inspected diagnostic only after development lock; no reselection.')
    for family,b in p['baseline_models'].items():
        r1=[c for c in ROUND1 if c in b['features']]
        r2=[c for c in earlier['feature_definitions'] if c in b['features']]
        assert (len(r1),len(r2))==((7,10) if family=='catboost' else (5,10))
        assert len(b['features'])==(41 if family=='catboost' else 40)
        groups={'round1_behavior':r1,'round2_engineering':r2,'both_earlier_rounds':r1+r2}
        p['groups'][family]=groups
        for kind,name,removed in [('single',c,[c]) for c in r1+r2]+[('group',k,v) for k,v in groups.items()]:
            p['jobs'].append(dict(family=family,run_id=family+'__'+kind+'__'+name,kind=kind,
                removed_name=name,removed_features=removed,config=b['config'],
                features=[c for c in b['features'] if c not in removed]))
    assert len(p['jobs'])==38
    write_json(HERE/'protocol.json',p)
    paths=[HERE/'run_ablation.py',HERE/'protocol.json',PRIOR/'run.py',PRIOR/'features.py',
        PRIOR/'new_features.pkl',PRIOR/'qa/feature_checks.json',engine.BASE,
        HERE.parent/'context_ablation/selected_models.json',HERE.parent/'context_ablation/qa/verification.json',
        HERE.parent/'selected_feature_engineering/selected_models.json',HERE.parent/'behavior_context/features.py',
        HERE.parent/'capacity_comparison/model_io.py',HERE.parent/'core_baseline/run_core.py',ROOT/'fraudTrain.csv']
    paths += [ROOT/b['source_folder']/'result.json' for b in p['baseline_models'].values()]
    write_json(HERE/'manifest.json',dict(hashes={x.relative_to(ROOT).as_posix():sha256(x) for x in paths},started_utc=pd.Timestamp.now(tz='UTC').isoformat()))

def check():
    for name,value in read(HERE/'manifest.json')['hashes'].items():assert sha256(ROOT/name)==value,name
    check_cost_logic()

def initialize():
    engine.HERE=HERE
    base=pd.read_pickle(engine.BASE);new=pd.read_pickle(PRIOR/'new_features.pkl')
    assert np.array_equal(base.ID,new.ID)
    p=read(HERE/'protocol.json')
    needed=list(dict.fromkeys(['ID','timestamp','is_fraud']+[c for b in p['baseline_models'].values() for c in b['features']]))
    keep=[c for c in needed if c in base.columns]
    base=base[keep].copy()
    for c in needed:
        if c not in base.columns:base[c]=new[c].to_numpy()
    engine.DATA=base
    print('WORKER_READY',flush=True)

def fit(job):
    engine.HERE=HERE
    return engine.fit_job(job)

def progress(stage):
    p=read(HERE/'protocol.json')
    complete=sum((HERE/'runs'/j['run_id']/'result.json').exists() for j in p['jobs'])
    folds=sum(len(list((HERE/'runs'/j['run_id']).glob('D*_result.json'))) for j in p['jobs'])
    write_json(HERE/'progress.json',dict(stage=stage,completed_configurations=complete,total_configurations=38,
        completed_fits=folds,total_fits=114,updated_utc=pd.Timestamp.now(tz='UTC').isoformat()))

def train():
    p=read(HERE/'protocol.json')
    # All candidates fixed before results; interleave families for balanced CPU use.
    jobs=sorted(p['jobs'],key=lambda j:(j['kind']!='group',j['removed_name'],j['family']))
    jobs=[j for j in jobs if not (HERE/'runs'/j['run_id']/'result.json').exists()]
    with ProcessPoolExecutor(max_workers=p['workers'],initializer=initialize) as pool:
        for future in as_completed([pool.submit(fit,j) for j in jobs]):
            print('COMPLETE '+future.result(),flush=True);progress('training')

def metrics(r):
    folds=r['folds'];values=np.array([f['development_metrics']['utility'] for f in folds])
    normalized=np.array([f['development_metrics']['utility_per_10000'] for f in folds])
    return dict(scores=values.tolist(),normalized=normalized.tolist(),mean=float(normalized.mean()),total=int(values.sum()))

def select():
    p=read(HERE/'protocol.json');results={};choices={}
    for family,b in p['baseline_models'].items():
        baseline=read(ROOT/b['source_folder']/'result.json');bm=metrics(baseline)
        rows=[]
        for job in p['jobs']:
            if job['family']!=family:continue
            r=read(HERE/'runs'/job['run_id']/'result.json');m=metrics(r)
            diff=np.array(m['normalized'])-bm['normalized']
            near=bool(abs(float(diff.mean()))<=5 and np.max(np.abs(diff))<=10)
            row={**job,**m,'mean_gain':float(diff.mean()),'total_gain':m['total']-bm['total'],
                 'window_gains':diff.tolist(),'raw_score_gains':(np.array(m['scores'])-bm['scores']).tolist(),
                 'wins':int((diff>1e-9).sum()),'near_zero':near,
                 'stable_improvement':bool(diff.mean()>5 and (diff>1e-9).sum()>=2)}
            row['classification']=('stable_improvement' if row['stable_improvement'] else 'near_zero' if near else
                'mean_up_inconsistent' if row['mean_gain']>0 else 'mean_down')
            rows.append(row)
        rows.sort(key=lambda r:(-r['mean'],len(r['features']),r['run_id']))
        baseline_entry=dict(run_id='baseline',mean=bm['mean'],features=b['features'],config=b['config'])
        overall=min([baseline_entry]+rows,key=lambda r:(-r['mean'],len(r['features']),r['run_id']))
        best_single=next(r for r in rows if r['kind']=='single');best_group=next(r for r in rows if r['kind']=='group')
        choices[family]=dict(winner=overall['run_id'],features=overall['features'],config=overall['config'],
            best_single=best_single['run_id'],best_group=best_group['run_id'],
            individually_stable_removals=[r['removed_features'][0] for r in rows if r['kind']=='single' and r['stable_improvement']],
            individually_near_zero=[r['removed_features'][0] for r in rows if r['kind']=='single' and r['near_zero']])
        results[family]=dict(baseline=bm,ranked=rows)
    write_json(HERE/'selection_lock.json',dict(selections=choices,june_not_used=True))
    write_json(HERE/'development_results.json',results)
    progress('development locked; QA pending')

def verify_and_finalize():
    p=read(HERE/'protocol.json');results=read(HERE/'development_results.json')
    data=pd.read_pickle(engine.BASE);folds_checked=0;rows_checked=0
    for family,out in results.items():
        b=p['baseline_models'][family];base=read(ROOT/b['source_folder']/'result.json')
        for row in out['ranked']:
            folder=HERE/'runs'/row['run_id'];r=read(folder/'result.json')
            assert row['features']==[c for c in b['features'] if c not in row['removed_features']]
            assert r['config']==b['config'] and r['features']==row['features']
            for f,record,before in zip(p['folds'],r['folds'],base['folds']):
                assert record['parameters']==before['parameters']
                assert record['fit_n']==before['fit_n']
                a=np.load(folder/(f['name']+'_scores.npz'))
                cal=data.loc[data.timestamp.ge(f['fit_end'])&data.timestamp.lt(f['threshold_end'])]
                dev=data.loc[data.timestamp.ge(f['dev_start'])&data.timestamp.lt(f['dev_end'])]
                assert np.array_equal(cal.ID,a['cal_id']) and np.array_equal(dev.ID,a['dev_id'])
                dec=select_threshold(cal.is_fraud,a['cal']);assert dec==record['threshold_decision']
                y=dev.is_fraud.to_numpy();pred=a['dev']>=dec['threshold']
                tp=int(((y==1)&pred).sum());fp=int(((y==0)&pred).sum());fn=int(((y==1)&~pred).sum())
                m=record['development_metrics'];assert (tp,fp,fn)==(m['TP'],m['FP'],m['FN'])
                assert m['utility']==50*tp-100*fn-5*fp
                folds_checked+=1;rows_checked+=len(cal)+len(dev)
            june=data.loc[data.timestamp.ge('2025-06-01')&data.timestamp.lt('2025-07-01')]
            a=np.load(folder/'June_scores.npz');assert np.array_equal(june.ID,a['ID'])
            row['june_diagnostic']=evaluate(june.is_fraud,a['score'],r['folds'][-1]['threshold_decision']['threshold'])
    assert folds_checked==114
    write_json(HERE/'qa/verification.json',dict(all_passed=True,folds_checked=folds_checked,
        prediction_rows_checked=rows_checked,checks='Frozen hashes, unweighted identical parameters, exact deletion sets, fit_n, score IDs, exact previous-calibration thresholds, TP/FP/FN/utility.'))
    write_json(HERE/'results.json',results)
    flattened=[]
    for family,out in results.items():
        for row in out['ranked']:
            flattened.append({k:row[k] for k in ['family','run_id','kind','removed_name','mean','mean_gain','total','total_gain','wins','near_zero','stable_improvement','classification']}|
                dict(features=len(row['features']),D1_gain=row['window_gains'][0],D2_gain=row['window_gains'][1],D3_gain=row['window_gains'][2]))
    pd.DataFrame(flattened).to_csv(HERE/'ablation_scores.csv',index=False,encoding='utf-8-sig')
    text='# 早期两轮特征工程消融：固定未加权参数\n\n保留当前CB41/XGB40背景。早期两轮保留输入逐项删除、分轮删除及两轮联合删除，共38分支/114次拟合。平均score/万笔为主；阈值只用此前校准。\n\n'
    text+='近似持平：平均变化±5/万笔且每窗变化均±10/万笔内。这是实践容差，不是统计等效。稳定提分：平均>5/万笔且至少2/3窗提高。所有小幅正增益仍完整报告。单删/组删不是逐步删除，不能机械合并所有可删项。\n'
    for family,out in results.items():
        text+=f'\n## {family}\n\n完整baseline平均{out["baseline"]["mean"]:.2f}/万笔，总分{out["baseline"]["total"]}。\n\n'
        text+='|类型|删除项/组|剩余输入|平均/万笔|增量/万笔|D1变化/万笔|D2变化/万笔|D3变化/万笔|总分增量|提分窗|近似持平|\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n'
        for r in out['ranked']:
            text+=f'|{r["kind"]}|{r["removed_name"]}|{len(r["features"])}|{r["mean"]:.2f}|{r["mean_gain"]:+.2f}|'+ '|'.join(f'{x:+.2f}' for x in r['window_gains'])+f'|{r["total_gain"]:+}|{r["wins"]}/3|{r["near_zero"]}|\n'
    text+='\n完整结果/六月复用诊断见results.json。开发排序在六月计算前锁定，未据六月改选。开发/六月反复使用，不能宣称独立泛化或统计显著。官方test未读，无新提交分数。只删除模型输入，其他依赖原始信息的派生项保持不变。原生模型不另存，保留紧凑概率/参数/schema与审计。\n'
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8')
    progress('complete; QA passed')

if __name__=='__main__':
    prepare();check();progress('prepared');train();select();verify_and_finalize();check()
    print('ALL_COMPLETE',flush=True)
