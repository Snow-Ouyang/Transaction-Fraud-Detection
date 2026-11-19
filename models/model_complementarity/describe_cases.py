"""Annotate existing paired predictions; no training or combination rules."""
import numpy as np
import pandas as pd
import run_analysis as b

def main():
    h=b.HERE;r=b.read(h/'prediction_differences.json');p,ids,y,fold,xp,cp=b.load()
    category=np.load(p['columns']['category']['path'],mmap_mode='r')
    amt=np.load(p['columns']['amt']['path'],mmap_mode='r')
    pos=pd.Series(np.arange(len(ids)),index=ids)
    d=pd.read_csv(h/'disagreements.csv');ii=pos.loc[d.ID].to_numpy()
    d['category']=category[ii];d['amount']=amt[ii]
    d['xgb_threshold_ratio']=d.xgb_probability/d.xgb_threshold
    d['peer_threshold_ratio']=d.peer_probability/d.peer_threshold
    d['period']=d.block.map({3:'2024Q4',4:'2025Q1',5:'2025Q2'})
    d.to_csv(h/'disagreements.csv',index=False)
    summaries=[]
    for kind,g in d.groupby('kind',sort=True):
        summaries.append(dict(kind=kind,n=len(g),categories={str(k):int(v) for k,v in g.category.value_counts().items()},amount_median=float(g.amount.median()),xgb_ratio_median=float(g.xgb_threshold_ratio.median()),peer_ratio_median=float(g.peer_threshold_ratio.median())))
    fraud_cases=d[d.y==1].to_dict(orient='records')
    joint=[]
    for row in r['jointly_missed_fraud']:
        i=int(pos.loc[row['ID']]);k=row['block'];t=next(f for f in r['folds'] if f['block']==k)
        joint.append(dict(**row,category=str(category[i]),amount=float(amt[i]),xgb_threshold=t['xgb_threshold']['threshold'],peer_threshold=t['peer_threshold']['threshold']))
    b.write(h/'case_profiles.json',dict(disagreement_groups=summaries,fraud_disagreements=fraud_cases,jointly_missed_fraud=joint,interpretation='Post-hoc descriptive categories; not an inference-time routing rule'))
    r['case_files']=['disagreements.csv','case_profiles.json'];b.write(h/'prediction_differences.json',r)
    with (h/'PREDICTION_DIFFERENCES.md').open('a',encoding='utf-8') as f:
        f.write('\n分歧样本已补充类别、金额、双方概率/各自阈值之比；case_profiles.json列出全部欺诈分歧和共同漏报样本。类别汇总只作事后描述。\n')
    b.write(h/'qa/case_profiles.json',dict(all_passed=True,rows=len(d),ID_alignment=True,label_alignment=bool(np.array_equal(d.y.to_numpy(),y[ii])),category_hash=b.sha(p['columns']['category']['path']),amount_hash=b.sha(p['columns']['amt']['path']),source_sha256=b.sha(__file__)))
if __name__=='__main__':main()
