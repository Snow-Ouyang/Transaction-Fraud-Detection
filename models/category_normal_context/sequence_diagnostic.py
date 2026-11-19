"""Retrospective sequence inspection of all ten XGB false negatives and controls."""
import numpy as np
import pandas as pd
import run_experiment as e

def main():
    meta=e.metadata()
    source=e.read(e.ROOT/'models/xgb30_small_retune/selected_model.json')['model']
    probabilities=np.full(len(meta['ID']),np.nan)
    thresholds=np.full(len(meta['ID']),np.nan)
    for job in source['jobs']:
        k=job['spec']['k']
        scores=np.load(e.ROOT/'models/xgb29_behavior_campaign/runs'/job['run_id']/'scores.npz')
        probabilities[meta['fold']==k]=scores['score']
    for k in range(2,6):
        cm=(meta['fold']>=1)&(meta['fold']<k)
        thresholds[meta['fold']==k]=e.select_threshold(meta['y'][cm],probabilities[cm])['threshold']
    outer=meta['fold']>=3
    missed=np.flatnonzero(outer&(meta['y']==1)&(probabilities<thresholds))
    assert len(missed)==10
    raw=pd.read_csv(e.ROOT/'fraudTrain.csv',usecols=['ID','cc_num','unix_time','amt','category','is_fraud'],dtype={'cc_num':'string'})
    raw=raw.set_index('ID').loc[meta['ID']].reset_index()
    raw['month']=pd.to_datetime(raw.unix_time,unit='s').dt.to_period('M').astype(str)
    histories={key:np.asarray(indices) for key,indices in raw.groupby('cc_num',sort=False).groups.items()}
    for key,indices in histories.items():
        histories[key]=indices[np.argsort(raw.loc[indices,'unix_time'].to_numpy(),kind='stable')]
    records=[]
    for case_index in missed:
        case=raw.iloc[case_index]
        normal=raw[(raw.is_fraud==0)&raw.month.eq(case.month)&raw.category.eq(case.category)&raw.cc_num.ne(case.cc_num)]
        distance=np.abs(np.log1p(normal.amt)-np.log1p(case.amt))
        controls=normal.loc[distance.sort_values(kind='stable').index[:5]].index.to_numpy()
        for index in [case_index,*controls]:
            row=raw.iloc[index]
            history=histories[row.cc_num]
            times=raw.loc[history,'unix_time'].to_numpy()
            end=np.searchsorted(times,row.unix_time,side='left')
            previous=history[max(0,end-10):end]
            assert np.all(raw.loc[previous,'unix_time']<row.unix_time)
            before_24h=previous[raw.loc[previous,'unix_time'].to_numpy()>=row.unix_time-86400]
            records.append(dict(case_ID=int(case.ID),ID=int(row.ID),is_case=bool(index==case_index),amount=float(row.amt),category=row.category,
                previous10_n=len(previous),previous10_frauds=int(raw.loc[previous,'is_fraud'].sum()),previous24h_of10_frauds=int(raw.loc[before_24h,'is_fraud'].sum()),
                previous10_forward_flags=int(np.sum(probabilities[previous]>=thresholds[previous])),
                prior_transactions=[dict(ID=int(raw.iloc[j].ID),seconds_before=int(row.unix_time-raw.iloc[j].unix_time),amount=float(raw.iloc[j].amt),category=raw.iloc[j].category,label=int(raw.iloc[j].is_fraud),forward_probability=float(probabilities[j]) if np.isfinite(probabilities[j]) else None) for j in previous]))
    cases=[r for r in records if r['is_case']]
    controls=[r for r in records if not r['is_case']]
    summary=dict(case_n=len(cases),control_n=len(controls),cases_with_prior10_fraud=sum(r['previous10_frauds']>0 for r in cases),controls_with_prior10_fraud=sum(r['previous10_frauds']>0 for r in controls),cases_with_prior_forward_flag=sum(r['previous10_forward_flags']>0 for r in cases),controls_with_prior_forward_flag=sum(r['previous10_forward_flags']>0 for r in controls))
    e.write(e.HERE/'sequence_diagnostic.json',dict(summary=summary,records=records,limitations='Post-hoc matched cases. Past fraud labels describe sequences only. Earlier forward flags use thresholds available in their own quarter. Unavailable early probabilities remain missing. First ten history events strictly exclude same-second transactions. No sequence classifier selected from these cases.'))
    print('SEQUENCE_DIAGNOSTIC',summary)
if __name__=='__main__':
    main()
