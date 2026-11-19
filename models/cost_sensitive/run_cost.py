"""Score-derived 30:1 weighted Logloss, paired with existing unweighted61/60."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,sys,copy
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];PRIOR=HERE.parent/'new_context'
sys.path.insert(0,str(PRIOR))
import run as engine
from run_core import write_json,sha256,select_threshold,evaluate,check_cost_logic

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def prepare():
    for name in ['runs','qa']:(HERE/name).mkdir(parents=True,exist_ok=True)
    if (HERE/'protocol.json').exists():return
    old=read(PRIOR/'selected_models.json');old_results=read(PRIOR/'results.json')
    p={k:old[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    p.update(baseline_models=old['models'],jobs=[],workers=2,
        objective='Weighted Logloss; negative weight1, positive weight30. This is a cost-sensitive surrogate, not the discontinuous official score.',
        derivation='score=50*P-150*FN-5*FP; fixed P implies minimizing30*FN+FP.',
        scope='Only positive-class cost changes. Exact61/60 input sets, other hyperparameters, seed, row order, forward windows, fit-only vocab and preceding-calibration threshold rule fixed. Two configurations, six fits; reuse unweighted baseline metrics.',
        resampling='None; natural prevalence, every fit row retained; no sample_weight argument.',
        imbalance='No automatic inverse-prevalence weights. Do not multiply30 by negative/positive class-count ratio.',
        selection='Equal-window mean absolute score/10000 primary. Pooled total and positive-window count also reported. No auxiliary veto.',
        thresholds='Select exact tied-score maximum on preceding unweighted calibration labels only, fewer flags on ties. Weighted outputs are not original posterior probabilities; no forced0.5 or1/31 cutoff.',
        june='Reused diagnosis after development decisions locked; no reselection.',
        official_test='Never read. No new submission, upload, model sealing or Git push.')
    for family,b in p['baseline_models'].items():
        assert len(b['features'])==(61 if family=='catboost' else 60)
        b['expected_june_score']=old_results[family][0]['june_diagnostic']['utility']
        config=copy.deepcopy(b['config'])
        config['class_weights' if family=='catboost' else 'scale_pos_weight']=[1.,30.] if family=='catboost' else 30.
        p['jobs'].append(dict(family=family,run_id=family+'__cost30',group='cost30',config=config,features=b['features']))
    write_json(HERE/'protocol.json',p)
    paths=[HERE/'run_cost.py',HERE/'protocol.json',PRIOR/'run.py',PRIOR/'features.py',PRIOR/'new_features.pkl',
           PRIOR/'selected_models.json',PRIOR/'results.json',PRIOR/'qa/feature_checks.json',
           engine.BASE,HERE.parent/'capacity_comparison/model_io.py',HERE.parent/'core_baseline/run_core.py',ROOT/'fraudTrain.csv']
    paths += [ROOT/b['source_folder']/'result.json' for b in p['baseline_models'].values()]
    write_json(HERE/'manifest.json',dict(hashes={x.relative_to(ROOT).as_posix():sha256(x) for x in paths}))
    write_json(HERE/'imbalance_audit.json',dict(
        prior_catboost=dict(loss='Logloss',class_weights=None,auto_class_weights='None',effective_class_weights=[1,1]),
        prior_xgboost=dict(objective='binary:logistic',scale_pos_weight=1,subsample=1),
        prior_fit_call='model.fit(transform(fit,schema,family),fit.is_fraud); no sample_weight or class resampling',
        prior_score_alignment='Score-based preceding calibration threshold and development model selection only; unweighted training.',
        new_catboost=dict(class_weights=[1,30]),new_xgboost=dict(scale_pos_weight=30),
        distinction='Cost ratio30 derives from score, not prevalence. No automatic balancing, SMOTE or inverse-frequency multiplication.'))

def check():
    for path,value in read(HERE/'manifest.json')['hashes'].items():assert sha256(ROOT/path)==value,path
    check_cost_logic()

def initialize():
    engine.HERE=HERE
    base=pd.read_pickle(engine.BASE);new=pd.read_pickle(PRIOR/'new_features.pkl')
    assert np.array_equal(base.ID,new.ID)
    for c in engine.ALL:base[c]=new[c].to_numpy()
    engine.DATA=base

def fit(job):
    engine.HERE=HERE
    return engine.fit_job(job)

def summarize():
    p=read(HERE/'protocol.json');data=pd.read_pickle(engine.BASE);results={};choices={};checked=0;rows_checked=0
    for job in p['jobs']:
        family=job['family'];b=p['baseline_models'][family]
        baseline=read(ROOT/b['source_folder']/'result.json');candidate=read(HERE/'runs'/job['run_id']/'result.json')
        assert candidate['features']==b['features'] and len(candidate['folds'])==3
        expected=copy.deepcopy(b['config']);key='class_weights' if family=='catboost' else 'scale_pos_weight'
        assert {k:v for k,v in candidate['config'].items() if k!=key}==expected
        scores={}
        for kind,r in [('unweighted',baseline),('cost30',candidate)]:
            scores[kind]=dict(scores=[f['development_metrics']['utility'] for f in r['folds']],
                mean=float(np.mean([f['development_metrics']['utility_per_10000'] for f in r['folds']])),
                total=sum(f['development_metrics']['utility'] for f in r['folds']))
        diffs=np.array(scores['cost30']['scores'])-scores['unweighted']['scores']
        winner='cost30' if scores['cost30']['mean']>scores['unweighted']['mean'] else 'unweighted'
        choices[family]=dict(winner=winner,features=b['features'],config=candidate['config'] if winner=='cost30' else b['config'])
        results[family]=dict(baseline=scores['unweighted'],cost30=scores['cost30'],
            mean_gain=scores['cost30']['mean']-scores['unweighted']['mean'],
            total_gain=scores['cost30']['total']-scores['unweighted']['total'],wins=int((diffs>0).sum()),
            development_decision=winner,fold_records=candidate['folds'])
    write_json(HERE/'selection_lock.json',dict(selections=choices,june_not_used=True))
    for family,r in results.items():
        folder=HERE/'runs'/(family+'__cost30')
        for f,record in zip(p['folds'],r['fold_records']):
            a=np.load(folder/(f['name']+'_scores.npz'))
            cal=data.loc[data.timestamp.ge(f['fit_end'])&data.timestamp.lt(f['threshold_end'])]
            dev=data.loc[data.timestamp.ge(f['dev_start'])&data.timestamp.lt(f['dev_end'])]
            assert np.array_equal(cal.ID,a['cal_id']) and np.array_equal(dev.ID,a['dev_id'])
            dec=select_threshold(cal.is_fraud,a['cal']);assert dec==record['threshold_decision']
            y=dev.is_fraud.to_numpy();decision=a['dev']>=dec['threshold']
            tp=int(((y==1)&decision).sum());fp=int(((y==0)&decision).sum());fn=int(((y==1)&~decision).sum())
            m=record['development_metrics'];assert (tp,fp,fn)==(m['TP'],m['FP'],m['FN'])
            assert 50*tp-100*fn-5*fp==m['utility']
            before=read(ROOT/p['baseline_models'][family]['source_folder']/(f['name']+'_result.json'))
            newparams=copy.deepcopy(record['parameters']);key='class_weights' if family=='catboost' else 'scale_pos_weight'
            assert newparams.pop(key)==([1.,30.] if family=='catboost' else 30.)
            oldparams=copy.deepcopy(before['parameters']);oldparams.pop(key,None)
            assert newparams==oldparams
            assert record['fit_n']==before['fit_n'];checked+=1;rows_checked+=len(cal)+len(dev)
        june=data.loc[data.timestamp.ge('2025-06-01')&data.timestamp.lt('2025-07-01')]
        a=np.load(folder/'June_scores.npz');assert np.array_equal(june.ID,a['ID'])
        r['june_diagnostic']=dict(baseline_score=p['baseline_models'][family]['expected_june_score'],
            cost30=evaluate(june.is_fraud,a['score'],r['fold_records'][-1]['threshold_decision']['threshold']))
    assert checked==6
    write_json(HERE/'results.json',results)
    write_json(HERE/'qa/verification.json',dict(all_passed=True,folds_checked=checked,
        prediction_rows_checked=rows_checked,only_class_weight_changed=True,checks='IDs, exact cal threshold, confusion matrix, utility, all nonweight parameters, fit row counts, source hashes'))
    text='# Score成本加权对照\n\n固定CB61/XGB60输入与其他参数。两模型正例权重30、负例1；复用无权重baseline；前期校准按原始score选阈值，不对校准/开发指标加权。6次拟合。\n\n'
    text+='|模型|无权重平均/万笔|30倍权重平均/万笔|平均增量|D1增量|D2增量|D3增量|总分增量|提分窗|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for family,r in results.items():
        diffs=np.array(r['cost30']['scores'])-r['baseline']['scores']
        text+=f'|{family}|{r["baseline"]["mean"]:.2f}|{r["cost30"]["mean"]:.2f}|{r["mean_gain"]:+.2f}|'+ '|'.join(f'{x:+}' for x in diffs)+f'|{r["total_gain"]:+}|{r["wins"]}/3|\n'
    text+='\n## 六月复用诊断（开发选择锁定后计算，不重选）\n\n|模型|无权重score|加权score|加权FP|加权FN|\n|---|---:|---:|---:|---:|\n'
    for family,r in results.items():
        j=r['june_diagnostic'];m=j['cost30']
        text+=f'|{family}|{j["baseline_score"]}|{m["utility"]}|{m["FP"]}|{m["FN"]}|\n'
    text+='\n成本目标：score=50P−150FN−5FP，等价于最小化30FN+FP；加权Logloss是其平滑替代，不是直接优化离散score。没有额外乘以类别数量比例、没有自动Balanced/SMOTE或重采样。加权输出不能按原始欺诈概率解释，也不强制阈值0.5或1/31。\n\n本地开发/六月反复复用，不是独立盲测或公开榜新分数。只比较当前两个权重设置，没有搜索最佳权重。保留代码、参数、schema与紧凑概率，不新增原生模型封存副本。QA见qa/verification.json；原有特征审计复用new_context已通过的记录。\n'
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8')

if __name__=='__main__':
    prepare();check()
    p=read(HERE/'protocol.json')
    with ProcessPoolExecutor(max_workers=2,initializer=initialize) as pool:
        for future in as_completed([pool.submit(fit,j) for j in p['jobs']]):print('COMPLETE '+future.result(),flush=True)
    summarize();check();print('ALL_COMPLETE',flush=True)
