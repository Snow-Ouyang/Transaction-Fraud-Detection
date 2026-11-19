"""Read-only TP/TN/FP/FN profiles on frozen expanding-prefix outer predictions."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for v in iter(lambda:f.read(1048576),b''):h.update(v)
    return h.hexdigest()
def clean(v):return float(v) if np.isfinite(v) else None
def quantiles(v):
    x=np.asarray(v,dtype='float64');x=x[np.isfinite(x)]
    return dict(n=int(len(v)),finite_n=len(x),missing_fraction=float(1-len(x)/len(v)) if len(v) else None,
        **{name:clean(np.quantile(x,q)) if len(x) else None for name,q in [('min',0),('q10',.1),('q25',.25),('median',.5),('q75',.75),('q90',.9),('q99',.99),('max',1)]})
def percentile(value,sorted_reference):
    return float((np.searchsorted(sorted_reference,value,'left')+np.searchsorted(sorted_reference,value,'right'))/(2*len(sorted_reference))) if np.isfinite(value) and len(sorted_reference) else np.nan

def load_data():
    selected_path=ROOT/'models/xgb30_small_retune/selected_model.json';p_path=ROOT/'models/xgb30_small_retune/protocol.json';selected=read(selected_path)['model'];p=read(p_path)
    assert len(selected['features'])==30 and selected['pooled']['utility']==260755
    meta=ROOT/'models/block_feature_selection/columns';ids=np.load(meta/'ID.npy');y=np.load(meta/'y.npy');fold=np.load(meta/'fold.npy');positions=np.flatnonzero(fold>=3)
    base_path=ROOT/'models/selected_feature_engineering/feature_cache.pkl';base=pd.read_pickle(base_path);np.testing.assert_array_equal(base.ID,ids)
    d=base.iloc[positions][['ID','unix_time','customer_key','category','hour','merchant','amt']].copy().reset_index(drop=True);d['y']=y[positions];d['block']=fold[positions];d['time']=pd.to_datetime(d.unix_time,unit='s');d['month']=d.time.dt.strftime('%Y-%m');d['band']=d.hour.astype(int)//6
    d['p']=np.nan;d['threshold']=np.nan;paths=[Path(__file__),selected_path,p_path,base_path]+[meta/f'{k}.npy' for k in ['ID','y','fold']]
    runsource=ROOT/'models/xgb29_behavior_campaign'
    for f in selected['folds']:
        k=f['outer_block'];j=next(x for x in selected['jobs'] if x['spec']==dict(kind='prefix',k=k));folder=runsource/'runs'/j['run_id'];r=read(folder/'result.json');scores=np.load(folder/'scores.npz')
        assert r['job']==j and j['features']==selected['features'] and r['fit_n']==int((fold<k).sum())
        for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json','native_sha256')]:assert sha(folder/name)==r[key]
        np.testing.assert_array_equal(scores['ID'],ids[fold==k]);mask=d.block.eq(k);d.loc[mask,'p']=scores['score'];d.loc[mask,'threshold']=f['threshold_choice']['threshold'];paths += [folder/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    assert d.p.notna().all() and d.p.between(0,1).all();d['pred']=(d.p>=d.threshold).astype('int8');d['group']=np.select([(d.y==1)&(d.pred==1),(d.y==0)&(d.pred==0),(d.y==0)&(d.pred==1)],['TP','TN','FP'],default='FN')
    assert d.group.value_counts().to_dict()=={'TN':714497,'TP':5259,'FP':239,'FN':10}
    assert 50*int((d.group=='TP').sum())-100*int((d.group=='FN').sum())-5*int((d.group=='FP').sum())==260755
    d['ratio']=d.p/d.threshold;d['margin']=d.p-d.threshold;eps=1e-12;d['logit_margin']=np.log(np.clip(d.p,eps,1-eps)/np.clip(1-d.p,eps,1))-np.log(d.threshold/(1-d.threshold))
    numeric=[];categorical=[];unknown={}
    for col in selected['features']:
        path=Path(p['columns'][col]['path']);d[col]=np.load(path,mmap_mode='r')[positions];paths.append(path)
        if col in p['categorical_features']:categorical.append(col)
        else:numeric.append(col)
    for col in categorical:
        flags=np.zeros(len(d),dtype=bool)
        for f in selected['folds']:
            k=f['outer_block'];j=next(x for x in selected['jobs'] if x['spec']['k']==k);schema=read(runsource/'runs'/j['run_id']/'schema.json');mask=d.block.eq(k);flags[mask]=~d.loc[mask,col].astype(str).isin(schema['categorical'][col])
        unknown[col]={g:int(flags[d.group.eq(g)].sum()) for g in ['TP','TN','FP','FN']}
    # Class/fold amount deciles based solely on correct controls;used only for post-hoc matching.
    d['amount_bin']=0
    for (block,label),ix in d.groupby(['block','y'],sort=False).indices.items():
        correct=d.loc[ix,'group'].isin(['TP','TN']).to_numpy();edges=np.unique(np.quantile(d.loc[np.asarray(ix)[correct],'amt'],np.arange(.1,1,.1)));d.loc[ix,'amount_bin']=np.searchsorted(edges,d.loc[ix,'amt'].to_numpy(),side='right')
    return d,selected,numeric,categorical,unknown,paths

def matching(d):
    error_indices=d.index[d.group.isin(['FP','FN'])].to_numpy();controls=d.loc[d.group.isin(['TP','TN'])]
    levels=[['block','y','category','band','amount_bin'],['block','y','category','amount_bin'],['block','y','category'],['block','y']]
    lookups=[controls.groupby(cols,observed=True,sort=False).groups for cols in levels];matches={};details=[]
    for i in error_indices:
        row=d.loc[i];pool=None;level=None
        for n,(cols,lookup) in enumerate(zip(levels,lookups),1):
            key=tuple(row[c] for c in cols);candidate=np.asarray(lookup.get(key,[]),dtype=int);candidate=candidate[d.loc[candidate,'customer_key'].to_numpy()!=row.customer_key]
            if len(candidate)>=20:pool=candidate;level=n;break
        assert pool is not None
        amount=np.log1p(d.loc[pool,'amt'].to_numpy(dtype='float64'));hour=d.loc[pool,'hour'].astype(int).to_numpy();delta=np.abs(hour-int(row.hour));circular=np.minimum(delta,24-delta)/12
        distance=np.abs(amount-np.log1p(float(row.amt)))+circular;order=np.lexsort((d.loc[pool,'ID'].to_numpy(),distance));chosen=pool[order[:50]];matches[int(i)]=chosen
        assert (d.loc[chosen,'y']==row.y).all() and (d.loc[chosen,'block']==row.block).all() and d.loc[chosen,'group'].isin(['TP','TN']).all() and not d.loc[chosen,'customer_key'].eq(row.customer_key).any()
        details.append(dict(error_ID=int(row.ID),group=row.group,level=level,controls=len(chosen),control_IDs=[int(v) for v in d.loc[chosen,'ID']]))
    return matches,details

def feature_profiles(d,numeric,categorical,matches):
    groups=['TP','TN','FP','FN'];profiles={};comparisons=[];case_percentiles={int(i):[] for i in matches}
    for col in numeric:
        arr=d[col].to_numpy(dtype='float64');profiles[col]={g:quantiles(arr[d.group.eq(g)]) for g in groups}
        for wrong,correct in [('FP','TN'),('FN','TP')]:
            wi=d.index[d.group.eq(wrong)].to_numpy();a=arr[wi];b=arr[d.group.eq(correct)];af=a[np.isfinite(a)];bf=np.sort(b[np.isfinite(b)]);raw_pct=[percentile(x,bf) for x in af]
            matched_pct=[];diffs=[]
            for i in wi:
                ref=arr[matches[int(i)]];ref=np.sort(ref[np.isfinite(ref)]);pct=percentile(arr[i],ref)
                if np.isfinite(pct):
                    matched_pct.append(pct);diffs.append(float(arr[i]-np.median(ref)));case_percentiles[int(i)].append(dict(feature=col,value=clean(arr[i]),control_median=clean(np.median(ref)),matched_percentile=pct,controls_finite=len(ref)))
            row=dict(feature=col,comparison=wrong+'_vs_'+correct,wrong_n=len(wi),wrong_median=clean(np.median(af)) if len(af) else None,correct_median=clean(np.median(bf)) if len(bf) else None,raw_rank_biserial=clean(2*np.mean(raw_pct)-1) if raw_pct else None,raw_KS=clean(ks_2samp(af,bf,method='asymp').statistic) if len(af) and len(bf) else None,wrong_missing_fraction=float(np.mean(~np.isfinite(a))),correct_missing_fraction=float(np.mean(~np.isfinite(b))),matched_valid_cases=len(matched_pct),matched_median_percentile=clean(np.median(matched_pct)) if matched_pct else None,matched_mean_rank_biserial=clean(2*np.mean(matched_pct)-1) if matched_pct else None,matched_median_difference=clean(np.median(diffs)) if diffs else None,matched_tail_fraction=clean(np.mean((np.array(matched_pct)<=.1)|(np.array(matched_pct)>=.9))) if matched_pct else None)
            comparisons.append(row)
    catprofiles={}
    for col in categorical:
        counts=pd.crosstab(d[col].astype(str),d.group);records=[]
        for value,row in counts.iterrows():
            fp=int(row.get('FP',0));tn=int(row.get('TN',0));fn=int(row.get('FN',0));tp=int(row.get('TP',0));records.append(dict(value=value,FP=fp,TN=tn,FN=fn,TP=tp,FPR=fp/(fp+tn) if fp+tn else None,FNR=fn/(fn+tp) if fn+tp else None))
        catprofiles[col]=records
    for i in case_percentiles:case_percentiles[i].sort(key=lambda x:(-abs(x['matched_percentile']-.5),x['feature']))
    return profiles,comparisons,catprofiles,case_percentiles

def probability_profiles(d):
    groups={g:{name:quantiles(d.loc[d.group.eq(g),name].to_numpy()) for name in ['p','ratio','margin','logit_margin']} for g in ['TP','TN','FP','FN']}
    errors=dict(FN_ratio_below_01=int(((d.group=='FN')&(d.ratio<.1)).sum()),FN_ratio_05_to_1=int(((d.group=='FN')&d.ratio.ge(.5)&d.ratio.lt(1)).sum()),FP_ratio_1_to_2=int(((d.group=='FP')&d.ratio.ge(1)&d.ratio.lt(2)).sum()),FP_probability_ge_05=int(((d.group=='FP')&d.p.ge(.5)).sum()),FP_probability_ge_09=int(((d.group=='FP')&d.p.ge(.9)).sum()))
    bins=np.unique(np.r_[0,1e-5,1e-4,.001,.005,.01,d.threshold.unique(),.05,.1,.2,.5,.8,.95,1.00000001]);bucket=pd.cut(d.p,bins,right=False,include_lowest=True);reliability=[]
    for label,g in d.groupby(bucket,observed=True):reliability.append(dict(bin=str(label),n=len(g),mean_model_output=float(g.p.mean()),observed_fraud_rate=float(g.y.mean()),TP=int(g.group.eq('TP').sum()),FP=int(g.group.eq('FP').sum()),FN=int(g.group.eq('FN').sum()),TN=int(g.group.eq('TN').sum())))
    return dict(groups=groups,error_distance_counts=errors,descriptive_output_bins=reliability,thresholds_by_block={str(k):float(g.threshold.iloc[0]) for k,g in d.groupby('block')})

def context_tables(d):
    tables={}
    for col in ['category','month','band']:
        rows=[]
        for name,g in d.groupby(col,observed=True,sort=True):
            counts=g.group.value_counts();fp=int(counts.get('FP',0));tn=int(counts.get('TN',0));fn=int(counts.get('FN',0));tp=int(counts.get('TP',0));rows.append(dict(value=str(name),n=len(g),FP=fp,TN=tn,FN=fn,TP=tp,FPR=fp/(fp+tn) if fp+tn else None,FNR=fn/(fn+tp) if fn+tp else None))
        tables[col]=rows
    return tables

def main():
    HERE.mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True)
    d,model,numeric,categorical,unknown,paths=load_data();matches,matchdetails=matching(d);profiles,comparisons,catprofiles,case_pct=feature_profiles(d,numeric,categorical,matches);prob=probability_profiles(d);context=context_tables(d)
    errors=[]
    for i in d.index[d.group.isin(['FP','FN'])]:
        row=d.loc[i];errors.append(dict(ID=int(row.ID),group=row.group,time=str(row.time),block=int(row.block),category=str(row.category),merchant=str(row.merchant),amount=float(row.amt),model_output=float(row.p),threshold=float(row.threshold),output_to_threshold=float(row.ratio),past_count=clean(row.past_count),category_history_count=clean(row.category_history_count),top_matched_extremes=case_pct[int(i)][:5]))
    write(HERE/'probability_profiles.json',prob);write(HERE/'numeric_profiles.json',profiles);write(HERE/'feature_comparisons.json',comparisons);write(HERE/'categorical_profiles.json',catprofiles);write(HERE/'context_rates.json',context);write(HERE/'error_cases.json',errors);write(HERE/'matched_controls.json',matchdetails)
    counts=d.group.value_counts().to_dict();write(HERE/'summary.json',dict(groups=counts,local_score=260755,probability=prob,unknown_categories=unknown,matching_level_counts={str(k):sum(x['level']==k for x in matchdetails) for k in range(1,5)},method='post-hoc true-class/outer-block/category/time-band/amount matched correct controls;exclude same customer;minimum20,maximum50;per-error equal weight in rank effects',no_training=True,no_threshold_tuning=True,no_official_test=True))
    write(HERE/'manifest.json',dict(hashes={str(p.relative_to(ROOT)):sha(p) for p in dict.fromkeys(paths)}))
    lines=['# 当前30项模型：误判分布与输出分数诊断','','范围：仅使用五个严格前推模型在共同2024Q4/2025Q1/2025Q2的外层预测；无新训练、阈值搜索、官方test或提交。历史月份已反复用于选择，本次为事后描述。', '',f"总计{len(d)}行，TP5259/TN714497/FP239/FN10，官方score260755。",'', '## 输出分数与阈值距离','','输出值未作独立概率校准，不能直接视为真实欺诈概率；每行使用其原外层阈值，绝不在错误样本上重选阈值。','', '|组别|n|输出q10|输出中位数|输出q90|输出/阈值中位数|','|---|---:|---:|---:|---:|---:|']
    for g in ['TN','FP','FN','TP']:
        x=prob['groups'][g];lines.append(f"|{g}|{counts[g]}|{x['p']['q10']:.6g}|{x['p']['median']:.6g}|{x['p']['q90']:.6g}|{x['ratio']['median']:.4g}|")
    lines+=['',f"原阈值：{prob['thresholds_by_block']}。错误距离计数：{prob['error_distance_counts']}。",'', '## 原始分布与条件配对','','各错误样本与同真实类别、同外层块的正确样本配对，优先同原类别/6小时段/金额十分位，不足20个则逐级放宽；排除同客户，最多50个，按log金额与圆形小时距离选取。配对只用于事后分析，不进入训练，也不保证因果可比。金额/时段已用于匹配，其差异会被刻意缩小。FN只有10行，无显著性/因果结论，不报告大样本p值。', '', '每个错误等权；matched percentile为该错误值在自身配对对照中的百分位，.5接近对照中位；rank effect=mean(2*percentile−1)，正值错误组偏高。以下按配对后绝对rank effect排序，非模型特征重要性。']
    for comp in ['FP_vs_TN','FN_vs_TP']:
        rows=sorted([r for r in comparisons if r['comparison']==comp],key=lambda r:-abs(r['matched_mean_rank_biserial'] or 0))
        lines += ['',f'### {comp}','','|变量|错误中位数|原正确组中位数|原rank effect|配对rank effect|配对尾部占比|','|---|---:|---:|---:|---:|---:|']
        for r in rows[:12]:
            def fmt(v):return 'NA' if v is None else f'{v:.5g}'
            lines.append('|'+r['feature']+'|'+'|'.join(fmt(r[k]) for k in ['wrong_median','correct_median','raw_rank_biserial','matched_mean_rank_biserial','matched_tail_fraction'])+'|')
    lines += ['', '## 类别分母校正后的误差率','','类别不是当前模型直接输入，此表仅诊断；必须同时看正常/欺诈样本分母，不能只按错误次数判断高风险。','','|类别|正常n|FP|FPR|欺诈n|FN|FNR|','|---|---:|---:|---:|---:|---:|---:|']
    for r in context['category']:
        fpr="NA" if r["FPR"] is None else f"{r['FPR']:.5%}";fnr="NA" if r["FNR"] is None else f"{r['FNR']:.4%}"
        lines.append(f"|{r['value']}|{r['FP']+r['TN']}|{r['FP']}|{fpr}|{r['FN']+r['TP']}|{r['FN']}|{fnr}|")
    lines += ['', '## 十笔漏报逐笔检查','','|ID|记录时间|类别|金额|输出|输出/阈值|历史笔数|类别历史笔数|','|---:|---|---|---:|---:|---:|---:|---:|']
    for r in errors:
        if r['group']=='FN':lines.append(f"|{r['ID']}|{r['time']}|{r['category']}|{r['amount']:.2f}|{r['model_output']:.6g}|{r['output_to_threshold']:.4g}|{r['past_count']}|{r['category_history_count']}|")
    lines += ['',f'分类未知水平数量：{unknown}。配对回退层级：'+str({str(k):sum(x['level']==k for x in matchdetails) for k in range(1,5)})+'。', '', '完整30项四组分位数与缺失率：numeric_profiles.json；全部28项数值比较：feature_comparisons.json；hour/merchant水平计数与误差率：categorical_profiles.json；category/month/band分母率：context_rates.json；全部249个错误及其最异常配对特征：error_cases.json；匹配控制ID：matched_controls.json。', '', '分布不同既可能是模型已学到的类别边界，也可能来自样本构成、稀少事件或遗漏信息。任何下一步特征/权重/模型/阈值变更均需单独实验；本分析未改变当前30项和已提交预测。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/verification.json',dict(all_passed=True,rows=len(d),groups=counts,score_reproduced_exactly=260755,features=30,numeric_features=len(numeric),categorical_features=len(categorical),outer_prediction_IDs_and_hashes_verified=True,all_errors_matched=len(matches)==249,matched_same_truth_and_outerblock=True,matched_same_customer_excluded=True,maximum50_controls=True,no_training=True,no_threshold_changes=True,no_official_test=True))
    print('ERROR_PROFILE_QA_PASSED',json.dumps(counts),flush=True)

if __name__=='__main__':main()
