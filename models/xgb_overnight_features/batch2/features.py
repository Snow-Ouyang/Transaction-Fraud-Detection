"""Second batch: robust sequence statistics and conditional transitions."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd

spec=importlib.util.spec_from_file_location('overnight_first_features',Path(__file__).resolve().parents[1]/'features.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
FIELDS=base.FIELDS
CONTEXTS={'person_cat_weekday':['customer_key','category','weekday'],'person_merchant_weekend':['customer_key','merchant','weekend']}
GLOBALS={'cat_weekday':['category','weekday'],'cell_band':['cell','band']}
QMETRICS=['median_logratio','median_relative','iqr_z','iqr_relative','percentile','above_q90']
TRANS=['category_transition_surprise','category_repeat_run','merchant_repeat_run','amount_up_run','log_gap_vs_median20']

def catalog():
    out=[]
    for name,keys in CONTEXTS.items():
        out += [dict(name=f'n2_{name}_{m}',family='conditional_new',keys=keys,metric=m) for m in base.CONTEXT_METRICS]
    for name,keys in GLOBALS.items():
        out += [dict(name=f'n2_global_{name}_{m}',family='global_new',keys=keys,metric=m) for m in base.GLOBAL_METRICS]
    for k in [20,50,100]:
        out += [dict(name=f'n2_robust{k}_{m}',family='robust',k=k,metric=m) for m in QMETRICS]
    out += [dict(name=f'n2_sequence_{m}',family='transition',metric=m) for m in TRANS]
    return out

def build(frame):
    d=base.enrich(frame);a=d.amt.to_numpy(dtype='float64');n=len(d);out={}
    personal,_,_=base.grouped(d,['customer_key']);_,_,pm,ps=personal();nc7,_,_,_=personal(7*86400)
    for name,keys in CONTEXTS.items():
        stats,recency,_=base.grouped(d,keys);count,total,mean,std=stats();n7,s7,_,_=stats(7*86400)
        sm=(total+5*pm)/(count+5);sec=np.nan_to_num(count*(std*std+mean*mean),nan=0.)
        sd=np.sqrt(np.maximum(0,(sec+5*(ps*ps+pm*pm))/(count+5)-sm*sm))
        values=[np.log1p(count),np.log1p(a)-np.log1p(sm),(a-sm)/(sd+1),np.log1p(recency),np.log1p(n7),(n7+.5)/(nc7+1),np.log1p(a)-np.log1p((s7+5*pm)/(n7+5))]
        for m,v in zip(base.CONTEXT_METRICS,values):out[f'n2_{name}_{m}']=v
    for name,keys in GLOBALS.items():
        stats,_,_=base.grouped(d,keys);n7,_,m7,s7=stats(7*86400);n30,_,m30,s30=stats(30*86400)
        values=[np.log1p(a)-np.log1p(m7),(a-m7)/(s7+1),np.log1p(a)-np.log1p(m30),(a-m30)/(s30+1),np.log((n7+.5)/((n30-n7)*7/23+.5))]
        for m,v in zip(base.GLOBAL_METRICS,values):out[f'n2_global_{name}_{m}']=v
    for k in [20,50,100]:
        for m in QMETRICS:out[f'n2_robust{k}_{m}']=np.full(n,np.nan)
    for m in TRANS:out[f'n2_sequence_{m}']=np.full(n,np.nan)
    t=d.unix_time.to_numpy();cc=d.category.to_numpy();mm=d.merchant.to_numpy()
    for idx in d.groupby('customer_key',observed=True,sort=False).indices.values():
        tt=t[idx];aa=a[idx];cs=cc[idx];ms=mm[idx];hi=np.searchsorted(tt,tt,side='left');valid=hi>0;prev=np.maximum(hi-1,0)
        for k in [20,50,100]:
            series=pd.Series(aa);q25=series.rolling(k,min_periods=1).quantile(.25).to_numpy()[prev];q50=series.rolling(k,min_periods=1).median().to_numpy()[prev]
            q75=series.rolling(k,min_periods=1).quantile(.75).to_numpy()[prev];q90=series.rolling(k,min_periods=1).quantile(.9).to_numpy()[prev]
            values=[np.log1p(aa)-np.log1p(q50),aa/(q50+1),(aa-q50)/(q75-q25+1),(q75-q25)/(q50+1),np.full(len(idx),np.nan),(aa>q90).astype(float)]
            for m,v in zip(QMETRICS,values):out[f'n2_robust{k}_{m}'][idx]=np.where(valid,v,np.nan)
        starts=np.r_[0,np.flatnonzero(tt[1:]!=tt[:-1])+1];ends=np.r_[starts[1:],len(idx)]
        transitions={};origins={};lastcats=None;lastmerchants=None;lastamount=None;crun=mrun=urun=0;gaps=[]
        for j,(s,e) in enumerate(zip(starts,ends)):
            ix=idx[s:e]
            for k in [20,50,100]:
                if s:
                    history=aa[max(0,s-k):s]
                    out[f'n2_robust{k}_percentile'][ix]=[np.mean(history<v) for v in aa[s:e]]
            currentcats=set(cs[s:e]);currentmerchants=set(ms[s:e]);currentamount=float(np.mean(aa[s:e]))
            if j:
                # Previous block must be unambiguous to define a transition source.
                if len(lastcats)==1:
                    origin=next(iter(lastcats));den=origins.get(origin,0)
                    out['n2_sequence_category_transition_surprise'][ix]=[-np.log((transitions.get((origin,v),0)+1)/(den+14)) for v in cs[s:e]]
                out['n2_sequence_category_repeat_run'][ix]=[crun if len(lastcats)==1 and v in lastcats else 0 for v in cs[s:e]]
                out['n2_sequence_merchant_repeat_run'][ix]=[mrun if len(lastmerchants)==1 and v in lastmerchants else 0 for v in ms[s:e]]
                out['n2_sequence_amount_up_run'][ix]=[urun+1 if v>lastamount else 0 for v in aa[s:e]]
                if gaps:out['n2_sequence_log_gap_vs_median20'][ix]=np.log1p(tt[s]-tt[starts[j-1]])-np.log1p(np.median(gaps[-20:]))
                # Current transition becomes history only after ALL current-second queries.
                if len(lastcats)==1:
                    origin=next(iter(lastcats))
                    for v in cs[s:e]:transitions[(origin,v)]=transitions.get((origin,v),0)+1;origins[origin]=origins.get(origin,0)+1
                gaps.append(tt[s]-tt[starts[j-1]])
            crun=crun+1 if lastcats==currentcats and len(currentcats)==1 else 1
            mrun=mrun+1 if lastmerchants==currentmerchants and len(currentmerchants)==1 else 1
            urun=urun+1 if lastamount is not None and currentamount>lastamount else 0
            lastcats=currentcats;lastmerchants=currentmerchants;lastamount=currentamount
    result=pd.DataFrame(out);assert set(result)=={s['name'] for s in catalog()} and not np.isinf(result.to_numpy()).any();return result

def literal(frame,i):
    d=base.enrich(frame);r=d.iloc[i];a=float(r.amt);t=int(r.unix_time);past=d.loc[(d.customer_key==r.customer_key)&(d.unix_time<t)]
    pm=past.amt.mean();ps=past.amt.std(ddof=0);np7=int((past.unix_time>=t-7*86400).sum());out={}
    for name,keys in CONTEXTS.items():
        z=past
        for key in keys:
            if key!='customer_key':z=z.loc[z[key].map(lambda x:x==r[key])]
        count=len(z);sm=(z.amt.sum()+5*pm)/(count+5);sd=np.sqrt(max(0,(np.square(z.amt).sum()+5*(ps*ps+pm*pm))/(count+5)-sm*sm)) if len(past) else np.nan
        z7=z.loc[z.unix_time>=t-7*86400]
        vals=[np.log1p(count),np.log1p(a)-np.log1p(sm),(a-sm)/(sd+1),np.log1p(t-z.unix_time.max()) if count else np.nan,
              np.log1p(len(z7)),(len(z7)+.5)/(np7+1),np.log1p(a)-np.log1p((z7.amt.sum()+5*pm)/(len(z7)+5))]
        for m,v in zip(base.CONTEXT_METRICS,vals):out[f'n2_{name}_{m}']=v
    for name,keys in GLOBALS.items():
        z=d.loc[d.unix_time<t]
        for key in keys:z=z.loc[z[key].map(lambda x:x==r[key])]
        z7=z.loc[z.unix_time>=t-7*86400];z30=z.loc[z.unix_time>=t-30*86400]
        vals=[np.log1p(a)-np.log1p(z7.amt.mean()),(a-z7.amt.mean())/(z7.amt.std(ddof=0)+1),np.log1p(a)-np.log1p(z30.amt.mean()),(a-z30.amt.mean())/(z30.amt.std(ddof=0)+1),np.log((len(z7)+.5)/((len(z30)-len(z7))*7/23+.5))]
        for m,v in zip(base.GLOBAL_METRICS,vals):out[f'n2_global_{name}_{m}']=v
    for k in [20,50,100]:
        aa=past.amt.tail(k).to_numpy(dtype='float64')
        if len(aa):
            q25,q50,q75,q90=np.quantile(aa,[.25,.5,.75,.9]);vals=[np.log1p(a)-np.log1p(q50),a/(q50+1),(a-q50)/(q75-q25+1),(q75-q25)/(q50+1),np.mean(aa<a),float(a>q90)]
        else:vals=[np.nan]*6
        for m,v in zip(QMETRICS,vals):out[f'n2_robust{k}_{m}']=v
    for m in TRANS:out[f'n2_sequence_{m}']=np.nan
    blocks=[b for _,b in past.groupby('unix_time',sort=True)]
    if blocks:
        last=blocks[-1];lc=set(last.category);lm=set(last.merchant);la=last.amt.mean()
        if len(lc)==1:
            origin=next(iter(lc));pairs=[]
            for previous,current in zip(blocks[:-1],blocks[1:]):
                if set(previous.category)=={origin}:pairs+=current.category.tolist()
            out['n2_sequence_category_transition_surprise']=-np.log((pairs.count(r.category)+1)/(len(pairs)+14))
        c_run=m_run=0
        for b in reversed(blocks):
            if set(b.category)=={r.category}:c_run+=1
            else:break
        for b in reversed(blocks):
            if set(b.merchant)=={r.merchant}:m_run+=1
            else:break
        up=0
        for previous,current in reversed(list(zip(blocks[:-1],blocks[1:]))):
            if current.amt.mean()>previous.amt.mean():up+=1
            else:break
        out['n2_sequence_category_repeat_run']=c_run;out['n2_sequence_merchant_repeat_run']=m_run
        out['n2_sequence_amount_up_run']=up+1 if a>la else 0
        if len(blocks)>=2:
            times=[b.unix_time.iloc[0] for b in blocks];out['n2_sequence_log_gap_vs_median20']=np.log1p(t-times[-1])-np.log1p(np.median(np.diff(times)[-20:]))
    return out
