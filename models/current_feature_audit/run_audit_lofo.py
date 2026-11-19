"""Brief training-only feature audit, then fixed current-public-model single drops."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import hashlib
import importlib.util
import os
import sys
import traceback
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SPEC=importlib.util.spec_from_file_location('current_lofo_timed_engine',HERE.parent/'block_lightweight/run_lightweight.py')
timed=importlib.util.module_from_spec(SPEC);sys.modules[SPEC.name]=timed;SPEC.loader.exec_module(timed)
timed.HERE=HERE;engine=timed.engine;engine.HERE=HERE


def initialize():timed.initialize()


def eda(p):
    """Full-column quality stats; deterministic200k sample for associations/VIF."""
    meta=engine.META;n=len(meta['ID']);rng=np.random.default_rng(7406)
    sample=np.sort(rng.choice(n,min(200000,n),replace=False))
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','unix_time','is_fraud']).set_index('ID').loc[meta['ID']]
    np.testing.assert_array_equal(raw.is_fraud,meta['y'])
    months=pd.to_datetime(raw.unix_time,unit='s').dt.to_period('M').astype(str).to_numpy()
    smonth=months[sample];categorical=set(p['categorical_features']);output={}
    for family,b in p['models'].items():
        stats=[];sampled={};digests={};missing_groups={}
        for c in b['features']:
            a=np.load(p['columns'][c]['path'],mmap_mode='r');cat=c in categorical
            if cat:
                s=pd.Series(a);missing=s.isna().to_numpy()|s.astype(str).isin(['nan','None','<NA>']).to_numpy()
                counts=s.value_counts(dropna=False);dominant=float(counts.iloc[0]/n)
                row=dict(feature=c,role='categorical',missing_rate=float(missing.mean()),unique=int(s.nunique()),dominant_share=dominant,infinite_count=0)
                digest=hashlib.sha256(pd.util.hash_pandas_object(s,index=False).to_numpy().tobytes()).hexdigest()
            else:
                values=np.asarray(a,dtype='float64');missing=np.isnan(values);valid=values[np.isfinite(values)]
                counts=pd.Series(values).value_counts(dropna=False)
                q=np.quantile(valid,[0,.01,.25,.5,.75,.99,.999,1]).tolist() if len(valid) else [None]*8
                row=dict(feature=c,role='numeric',missing_rate=float(missing.mean()),unique=int(len(counts)-int(missing.any())),
                    dominant_share=float(counts.iloc[0]/n),infinite_count=int(np.isinf(values).sum()),
                    quantiles=dict(zip(['min','p01','p25','median','p75','p99','p999','max'],q)))
                canonical=np.nan_to_num(values,nan=0.0);canonical[canonical==0]=0.0
                digest=hashlib.sha256(canonical.tobytes()+missing.tobytes()).hexdigest()
                sampled[c]=values[sample]
                sampled_series=pd.Series(values[sample])
                med=sampled_series.groupby(smonth).median();miss=pd.Series(missing[sample]).groupby(smonth).mean()
                iqr=(q[4]-q[2]) if q[4] is not None else 0
                row['monthly_median_range_over_iqr']=float((med.max()-med.min())/iqr) if iqr>0 else None
                row['monthly_missing_rate_range']=float(miss.max()-miss.min())
                row['monthly_sample_medians']={str(k):(float(v) if pd.notna(v) else None) for k,v in med.items()}
            row['missing_rate_normal']=float(missing[meta['y']==0].mean())
            row['missing_rate_fraud']=float(missing[meta['y']==1].mean())
            row['near_constant_99_9pct']=row['dominant_share']>=.999
            stats.append(row);digests.setdefault((row['role'],digest),[]).append(c)
            if missing.any():missing_groups.setdefault(hashlib.sha256(missing.tobytes()).hexdigest(),[]).append(c)
        data=pd.DataFrame(sampled);pearson=data.corr(method='pearson');spearman=data.corr(method='spearman')
        pairs=[]
        for i,c in enumerate(data):
            for j in range(i+1,len(data.columns)):
                other=data.columns[j];r=pearson.loc[c,other];s=spearman.loc[c,other]
                if (pd.notna(r) and abs(r)>=.9) or (pd.notna(s) and abs(s)>=.9):
                    pairs.append(dict(a=c,b=other,pearson=float(r) if pd.notna(r) else None,spearman=float(s) if pd.notna(s) else None))
        pairs.sort(key=lambda v:max(abs(v['pearson'] or 0),abs(v['spearman'] or 0)),reverse=True)
        # Median-imputed, standardized correlation VIF; diagnostic only.
        imputed=data.fillna(data.median()).dropna(axis=1);imputed=imputed.loc[:,imputed.std()>0]
        corr=imputed.corr().to_numpy();names=imputed.columns.tolist();vifs=[]
        for i,c in enumerate(names):
            idx=[j for j in range(len(names)) if j!=i]
            r2=float(corr[i,idx]@np.linalg.pinv(corr[np.ix_(idx,idx)],rcond=1e-10)@corr[idx,i])
            infinite=r2>=1-1e-10
            vifs.append(dict(feature=c,vif=None if infinite else float(1/max(1-r2,1e-15)),effectively_infinite=infinite))
        vifs.sort(key=lambda v:float('inf') if v['effectively_infinite'] else v['vif'],reverse=True)
        eig=np.linalg.eigvalsh(corr)
        output[family]=dict(inputs=len(b['features']),rows=n,sample_rows=len(sample),stats=stats,high_correlation_pairs=pairs,
            exact_duplicates=[cols for cols in digests.values() if len(cols)>1],shared_missing_patterns=[cols for cols in missing_groups.values() if len(cols)>1],
            vif=vifs,standardized_correlation_min_eigenvalue=float(eig.min()),
            standardized_condition_number=None if eig.min()<=1e-10 else float(eig.max()/eig.min()),
            vif_note='Numeric columns only;200k deterministic training rows, median imputation, standardized correlation regression. Nonlinear/structural relations can inflate VIF; not a deletion rule for trees.',
            correlation_note='Pairwise-complete200k training sample; abs(Pearson) or abs(Spearman)>=.9. Categorical encodings excluded; no official test used.')
        pearson.to_json(HERE/'eda'/f'{family}_pearson.json',indent=2);spearman.to_json(HERE/'eda'/f'{family}_spearman.json',indent=2)
        assert all(v['infinite_count']==0 for v in stats)
        print('EDA_COMPLETE',family,flush=True)
    engine.write_json(HERE/'eda/results.json',output)
    lines=['# 当前已提交模型：简要特征审计','','仅使用1402996笔已标注训练数据。质量统计使用全部行；相关性、VIF和跨月中位数使用固定seed7406的200000行样本。分类列不强行当连续值计算VIF。无official test。',
        '', '树模型不会像无正则线性回归那样因共线性直接失去可识别性；但相关列可能增加冗余、分散重要性或增加筛选不稳定。相关性/VIF只是线索，不能代替单删score检验。']
    for f,value in output.items():
        lines += ['',f'## {f}：{value["inputs"]}项','',f'精确重复组：{value["exact_duplicates"]}；无穷值：0。',
            '', '|特征|缺失率|最常见值占比|不同值数|', '|---|---:|---:|---:|']
        for v in sorted(value['stats'],key=lambda r:(-r['missing_rate'],-r['dominant_share']))[:8]:
            lines.append(f"|{v['feature']}|{v['missing_rate']:.3%}|{v['dominant_share']:.3%}|{v['unique']}|")
        lines += ['', '|相关变量对|Pearson|Spearman|','|---|---:|---:|']
        for v in value['high_correlation_pairs'][:12]:
            lines.append(f"|{v['a']} / {v['b']}|{v['pearson'] if v['pearson'] is not None else 'NA'}|{v['spearman'] if v['spearman'] is not None else 'NA'}|")
        lines += ['', 'VIF最高项（中位数填补后的数值列诊断，不是线性模型假设或删除建议）：']
        for v in value['vif'][:8]:lines.append(f"- {v['feature']}: {'近奇异/无穷' if v['effectively_infinite'] else format(v['vif'],'.1f')}")
        drift=sorted([v for v in value['stats'] if v.get('monthly_median_range_over_iqr') is not None],key=lambda r:-r['monthly_median_range_over_iqr'])[:5]
        lines += ['', '跨月中位数跨度/global IQR较大的列（描述性漂移，不代表无效）：']
        for v in drift:lines.append(f"- {v['feature']}: {v['monthly_median_range_over_iqr']:.2f}")
    lines += ['', '所有分布、每月中位数、标签分组缺失率与缺失模式见results.json。个人历史冷启动缺失与接近常数的has_customer_history可能带信息，不能当数据坏掉直接删。金额派生比值的非线性依赖也不一定被Pearson/VIF捕捉。本轮随后对全部当前输入做固定参数单删，不按EDA隐性过滤。']
    (HERE/'eda/EDA.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def source_score(folder,job,k):
    p=engine.read(HERE/'protocol.json');r=engine.read(folder/'result.json');a=np.load(folder/'scores.npz');mask=engine.META['fold']==k
    assert r['job']['features']==job['features'] and r['parameters']==engine.parameters(p,job['family'],job['config'])
    assert r['fit_n']==int((~mask).sum()) and r['validation_n']==int(mask.sum())
    assert r['score_sha256']==engine.sha256(folder/'scores.npz') and r['schema_sha256']==engine.sha256(folder/'schema.json')
    assert r['native_sha256']==engine.sha256(folder/'native_parameters.json')
    np.testing.assert_array_equal(a['ID'],engine.META['ID'][mask]);np.testing.assert_array_equal(a['y'],engine.META['y'][mask])
    return a['score'],r


def prepare():
    if (HERE/'manifest.json').exists():engine.verify_sources();assert engine.read(HERE/'qa/preflight.json')['all_passed'];return
    HERE.mkdir(exist_ok=True)
    for name in ['runs','qa','eda']:(HERE/name).mkdir(exist_ok=True)
    prediction=ROOT/'outputs/submission_oof_best_20261024';assert engine.read(prediction/'results.json')['all_passed']
    source=HERE.parent/'block_positive_iteration3';assert engine.read(source/'qa/completion.json')['all_passed']
    pred=engine.read(prediction/'protocol.json');prior=engine.read(source/'protocol.json');initialize()
    p={k:prior[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns']}
    p.update(models=pred['models'],workers=6,threads_per_fit=4,jobs=[],reused={},
        primary='Pooled6block actual official total score at each branch own tie-safe OOF threshold; original submitted-feature baseline included.',
        design='Only current40CB/41XGB single-column drops. Fixed original params/seeds/loss/OOF and remaining column values. No new features, weights, tuning, merged removals or followup training.',
        near_zero='Abs pooled gain/10000<=5 and every abs(block gain/10000)<=10; practical tolerance, not statistical equivalence.',
        small_loss='Diagnostic flag only: -0.1%<=relative pooled-score change<0 versus fixed original baseline. No automatic adoption or cumulative tolerance.',
        eda='Full quality/exact-duplicate stats; deterministic200k sample Pearson/Spearman, numeric median-imputed VIF, monthly median drift; not a selection veto.',
        no_official_test_or_kaggle_or_push=True)
    for f,b in p['models'].items():
        for c in b['features']:
            p['jobs'].append(dict(family=f,run_id=f+'__drop__'+c,kind='single',changed=c,
                features=[v for v in b['features'] if v!=c],config=b['config']))
    assert len(p['jobs'])==81 and p['models']['xgboost']['config']['n_estimators']==1200
    # Reuse only exact ordered feature list AND complete constructor parameter matches.
    candidates=[]
    stages=['block_feature_selection_fast','block_positive_followup','block_positive_iteration3']
    for stage in stages:
        for file in (HERE.parent/stage/'runs').glob('*/block0/result.json'):
            r=engine.read(file);candidates.append((file.parent.parent,r))
    for job in p['jobs']:
        expected=engine.parameters(p,job['family'],job['config'])
        match=next((folder for folder,r in candidates if r['job']['family']==job['family'] and r['job']['features']==job['features'] and r['parameters']==expected),None)
        if match:p['reused'][job['run_id']]=match.relative_to(ROOT).as_posix()
    p['planned_total_fold_evaluations']=486;p['planned_new_fits']=(81-len(p['reused']))*6
    engine.write_json(HERE/'protocol.json',p)
    baselines={};paths=[Path(__file__),HERE/'protocol.json',prediction/'protocol.json',prediction/'results.json',
        source/'protocol.json',source/'qa/completion.json',ROOT/'fraudTrain.csv',
        HERE.parent/'block_lightweight/run_lightweight.py',HERE.parent/'block_feature_selection/run_block_selection.py',
        ROOT/'models/capacity_comparison/model_io.py',ROOT/'models/core_baseline/run_core.py']
    baseline_folders=dict(catboost=HERE.parent/'block_positive_followup/runs'/p['models']['catboost']['run_id'],
                         xgboost=source/'runs'/p['models']['xgboost']['run_id'])
    for f,b in p['models'].items():
        scores=np.empty(len(engine.META['ID']),dtype=float)
        for k in range(6):
            folder=baseline_folders[f]/f'block{k}';scores[engine.META['fold']==k],_=source_score(folder,dict(family=f,features=b['features'],config=b['config']),k)
            paths += [folder/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
        value=engine.summarize_scores(scores,dict(family=f,run_id=f+'__baseline',kind='baseline',changed=None,features=b['features'],config=b['config']))
        assert value['metrics']==b['metrics'] and value['threshold_choice']==b['threshold_choice'];baselines[f]=value
    for job in p['jobs']:
        if job['run_id'] in p['reused']:
            folder=ROOT/p['reused'][job['run_id']]
            for k in range(6):
                source_score(folder/f'block{k}',job,k)
                paths += [folder/f'block{k}'/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    paths += [HERE.parent/'block_feature_selection/columns'/f'{k}.npy' for k in ['ID','y','fold']]
    paths += [Path(p['columns'][c]['path']) for c in {c for b in p['models'].values() for c in b['features']}]
    old=engine.read(source/'manifest.json')['hashes']
    for path in paths:
        key=path.relative_to(ROOT).as_posix()
        if key in old:assert engine.sha256(path)==old[key]
    assert engine.sha256(ROOT/'fraudTrain.csv')==pred['hashes'][str(ROOT/'fraudTrain.csv')]
    engine.write_json(HERE/'baselines.json',baselines)
    engine.update('training-only brief EDA')
    eda(p)
    paths += [HERE/'baselines.json',HERE/'eda/results.json',HERE/'eda/EDA.md']
    engine.write_json(HERE/'manifest.json',dict(created_utc=engine.stamp(),hashes={x.relative_to(ROOT).as_posix():engine.sha256(x) for x in paths}))
    engine.write_json(HERE/'qa/preflight.json',dict(all_passed=True,rows=1402996,baselines={f:b['metrics']['utility'] for f,b in baselines.items()},
        configurations=81,total_fold_evaluations=486,new_fits=p['planned_new_fits'],reused_drop_fits=6*len(p['reused']),baseline_fits_reused=12,
        actual_submitted_parameters=True,eda_training_only=True,no_test_access=True))
    (HERE/'README.md').write_text('''# 当前公开提交模型：简要EDA与全量单删

固定CB40 depth7/600（public141160、OOF483335）和XGB41 depth5/1200（public145385、OOF494305），并非此前1000树速度版。使用当前提交的确切输入、六块OOF、seed/参数/未加权loss。

先训练集简要EDA：全行缺失、无穷、唯一/常数、精确重复、共同缺失模式；固定200000行Pearson/Spearman、数值列中位数填补VIF和跨月中位数漂移。分类列不当连续值计算VIF。报告eda/EDA.md和JSON，无HTML/图，不读official test。

随后当前每项独立单删：CB40、XGB41共81配置486折评估。与历史完全相同参数+有序输入的折概率/计时直接复用并验证hash；剩余新拟合数见protocol。6进程×4线程、逐配置同时6折，父进程顺序预建/探测目录，成功折断点复用。逐折纯训练/预测/适配/整折耗时记录。

主排序pooled官方score，每分支独立tie-safe选择OOF阈值；原基线包括在内，不设辅助指标隐性否决。另标记近似持平（pooled±5且每块±10/万笔）和小幅损失（相对固定原score不超过0.1%），仅作为冗余候选，不自动采用负增益或合并删除。相关性/VIF只作线索，EDA不提前删除输入。全部完成后FINDINGS/results/selected_models/timings汇总。

不自动联合删除、加变量、改参数、加权、额外高分复核、生成test预测、Kaggle上传查分、push或封存。OOF重复选择/未来标签训练早期块仍非独立未来验证，不能宣称public提升。
''',encoding='utf-8')
    engine.update('prepared; EDA and preflight passed',planned_new_fits=p['planned_new_fits'])


def validate(job,k):
    p=engine.read(HERE/'protocol.json')
    if job['run_id'] in p['reused']:return source_score(ROOT/p['reused'][job['run_id']]/f'block{k}',job,k)
    score=engine.validate_fold(job,k);return score,engine.read(HERE/'runs'/job['run_id']/f'block{k}'/'result.json')


def train():
    p=engine.read(HERE/'protocol.json')
    for job in p['jobs']:
        if job['run_id'] in p['reused']:continue
        for k in range(6):
            folder=HERE/'runs'/job['run_id']/f'block{k}';folder.mkdir(parents=True,exist_ok=True)
            probe=folder/'.write_probe';probe.write_text('directory QA',encoding='utf-8');probe.unlink()
    with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
        for job in p['jobs']:
            engine.update('current-input single-drop training',planned_new_fits=p['planned_new_fits'],current_run=job['run_id'])
            pending=[]
            for k in range(6):
                if job['run_id'] in p['reused'] or (HERE/'runs'/job['run_id']/f'block{k}'/'result.json').exists():validate(job,k)
                else:pending.append(k)
            for future in as_completed([pool.submit(timed.fit,job,k) for k in pending]):
                print('FOLD_COMPLETE',*future.result(),flush=True)
                engine.update('current-input single-drop training',planned_new_fits=p['planned_new_fits'],current_run=job['run_id'])


def finish():
    engine.verify_sources();p=engine.read(HERE/'protocol.json');baselines=engine.read(HERE/'baselines.json');results={f:[] for f in baselines};timings=[]
    for job in p['jobs']:
        score=np.empty(len(engine.META['ID']),dtype=float);records=[]
        for k in range(6):
            score[engine.META['fold']==k],r=validate(job,k);records.append(r)
            timings.append(dict(family=job['family'],run_id=job['run_id'],fold=k,reused=job['run_id'] in p['reused'],
                **{v:r[v] for v in ['training_seconds','inference_seconds','preparation_seconds','fold_wall_seconds','started_utc','ended_utc']}))
        value=engine.summarize_scores(score,job);b=baselines[job['family']]
        value['gain']=value['metrics']['utility']-b['metrics']['utility'];value['gain_per_10000']=value['gain']/len(score)*10000
        value['relative_score_change']=value['gain']/b['metrics']['utility']
        value['block_gains_per_10000']=[v['utility_per_10000']-old['utility_per_10000'] for v,old in zip(value['block_metrics'],b['block_metrics'])]
        value['positive_blocks']=sum(v>0 for v in value['block_gains_per_10000'])
        value['near_zero']=abs(value['gain_per_10000'])<=5 and max(abs(v) for v in value['block_gains_per_10000'])<=10
        value['small_score_loss']= -.001<=value['relative_score_change']<0
        value['mean_training_seconds']=float(np.mean([r['training_seconds'] for r in records]))
        value['reused']=job['run_id'] in p['reused'];results[job['family']].append(value)
    selected={};lines=['# 当前提交模型：单删结果','','全部固定参数单删，主排序pooled官方OOF score，原基线保留；近似持平/小损失不是统计等效，也不自动合并删除。','',
        '|模型|删除变量|score增益|提分块数|近似持平|小损失≤0.1%|训练秒/折|','|---|---|---:|---:|---|---|---:|']
    for f,values in results.items():
        values.sort(key=lambda r:(-r['metrics']['utility'],r['run_id']))
        selected[f]=sorted([baselines[f]]+values,key=lambda r:(-r['metrics']['utility'],len(r['features']),r['run_id']))[0]
        for v in values:lines.append(f"|{f}|{v['changed']}|{v['gain']:+}|{v['positive_blocks']}/6|{v['near_zero']}|{v['small_score_loss']}|{v['mean_training_seconds']:.2f}|")
    lines+=['','EDA线索见eda/EDA.md；VIF/相关性不作为自动删除理由。全量单删只发现条件冗余，不证明同时删多个可叠加。计时含历史复用折，负载差异会影响耗时；本地OOF反复选择不是网站分数。没有新test预测/上传/额外联合训练。']
    engine.write_json(HERE/'results.json',results);engine.write_json(HERE/'selected_models.json',dict(models=selected,basis='Best actually tested single drop or original; no combined removals.',no_public_score=True))
    pd.DataFrame(timings).to_csv(HERE/'timings.csv',index=False);(HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    engine.verify_sources();engine.write_json(HERE/'qa/completion.json',dict(all_passed=True,configurations=81,fold_evaluations=486,new_fits=p['planned_new_fits'],
        reused_drop_fits=6*len(p['reused']),prediction_rows_checked=81*1402996,no_test_access=True,timings_sha256=engine.sha256(HERE/'timings.csv')))
    engine.update('complete; all QA passed',total_new_fits=p['planned_new_fits'])
    context=engine.read(HERE/'execution_context.json') if (HERE/'execution_context.json').exists() else {};context.update(status='complete; all QA passed',completed_utc=engine.stamp());engine.write_json(HERE/'execution_context.json',context)
    note='\n\n## Current-input EDA/LOFO complete\n\nmodels/current_feature_audit/训练集简要EDA及当前CB40/XGB41固定参数全量单删完成，qa/completion.json通过。EDA见eda/EDA.md；全部增益/近似持平/小损失与耗时见FINDINGS/results/timings。未机械合并、未额外训练/权重/变量/test预测/提交/push。\n'
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
        with path.open('a',encoding='utf-8') as handle:handle.write(note)
    print('CAMPAIGN_ALL_COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:prepare();initialize();engine.verify_sources();train();finish()
    except Exception:
        engine.write_json(HERE/'failure.json',dict(time_utc=engine.stamp(),traceback=traceback.format_exc(),successful_folds_preserved=True));engine.update('failed; see failure.json');raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
