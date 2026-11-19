"""Direct conditional sequence probabilities and amounts: no labels/identity inputs."""
import numpy as np
import pandas as pd
FIELDS=['ID','unix_time','customer_key','category','merchant','hour','weekday','amt']
SIGNALS=['amt']
CONTEXTS={
 'transition1':['customer_key','previous_category'],
 'transition2':['customer_key','previous2_category','previous_category'],
 'transition_band':['customer_key','previous_category','band'],
 'transition_gap':['customer_key','previous_category','gap_bin'],
 'transition_amount_direction':['customer_key','previous_category','amount_direction'],
 'previous_merchant':['customer_key','previous_merchant'],
}

def catalog(batch):
    ops=['surprise7','surprise30','lift7','lift30','odds_drift7_30','log_support30','recency_relative'] if batch==1 else ['log_amount_delta7','log_amount_delta30','log_amount_z7','log_amount_z30']
    assert batch in [1,2]
    return [dict(name=f'tc{batch}_{context}_{op}',context=context,op=op) for context in CONTEXTS for op in ops]

def descriptions():
    return {
      'surprise7':'-log conditional current-category probability over strict past7d,5 personal category-prior pseudo-observations.',
      'surprise30':'As surprise7 but past30d.',
      'lift7':'log(smoothed conditional category probability7d / smoothed personal category probability30d).',
      'lift30':'As lift7 but conditional past30d.',
      'odds_drift7_30':'Conditional category log-odds7d minus log-odds30d.',
      'log_support30':'log1p past30d count of current category in this origin/context.',
      'recency_relative':'log1p seconds since same conditional pair minus log1p seconds since customer previous distinct second.',
      'log_amount_delta7':'Current log1p amount minus conditional pair past7d mean,shrunk by20 personal log-amount pseudo-observations.',
      'log_amount_delta30':'As delta7 but past30d.',
      'log_amount_z7':'Conditional log-amount delta7 / (shrunk population std+1e-3).',
      'log_amount_z30':'As z7 but past30d.',
    }

def enrich(frame):
    assert set(frame)==set(FIELDS),'Only label-free whitelist allowed'
    d=frame.reset_index(drop=True);assert d.ID.is_unique and d.unix_time.is_monotonic_increasing
    d=d.sort_values(['unix_time','ID'],kind='stable');restore=d.index.to_numpy();d=d.reset_index(drop=True).copy()
    n=len(d);t=d.unix_time.to_numpy();a=d.amt.to_numpy(dtype='float64');cats=d.category.astype(str).to_numpy();merchants=d.merchant.astype(str).to_numpy()
    prev=np.full(n,'__EMPTY_OR_AMBIGUOUS__',dtype=object);prev2=prev.copy();pm=prev.copy();gap=np.full(n,np.nan);direction=np.zeros(n,dtype='int8')
    for ix in d.groupby('customer_key',sort=False).indices.values():
        tt=t[ix];starts=np.r_[0,np.flatnonzero(np.diff(tt)!=0)+1];ends=np.r_[starts[1:],len(ix)]
        lastcat=last2cat=lastmerchant='__EMPTY_OR_AMBIGUOUS__';lasttime=None;lastamount=None
        for lo,hi in zip(starts,ends):
            jj=ix[lo:hi];prev[jj]=lastcat;prev2[jj]=last2cat;pm[jj]=lastmerchant
            if lasttime is not None:gap[jj]=t[jj]-lasttime;direction[jj]=np.sign(a[jj]-lastamount).astype('int8')
            cc=set(cats[jj]);mm=set(merchants[jj]);last2cat=lastcat;lastcat=next(iter(cc)) if len(cc)==1 else '__EMPTY_OR_AMBIGUOUS__';lastmerchant=next(iter(mm)) if len(mm)==1 else '__EMPTY_OR_AMBIGUOUS__'
            lasttime=tt[lo];lastamount=float(np.mean(a[jj]))
    d['previous_category']=prev;d['previous2_category']=prev2;d['previous_merchant']=pm;d['gap']=gap;d['gap_bin']=np.digitize(gap,[300,3600,21600,86400]);d['amount_direction']=direction;d['band']=d.hour.astype(int)//6
    return d,restore

def grouped(d,keys):
    ids=pd.factorize(pd.MultiIndex.from_frame(d[keys]),sort=False)[0].astype('int64');t=d.unix_time.to_numpy(dtype='int64');a=np.log1p(d.amt.to_numpy(dtype='float64'));order=np.lexsort((t,ids));inv=np.argsort(order)
    tt=t[order];gg=ids[order];aa=a[order];span=int(t.max()-t.min())+100*86400+1;codes=gg*span+(tt-int(t.min()))+40*86400
    starts=np.r_[0,np.flatnonzero(np.diff(gg)!=0)+1];start=np.repeat(starts,np.diff(np.r_[starts,len(d)]));hi=np.searchsorted(codes,codes,'left')
    sums=pd.Series(aa).groupby(gg,sort=False).cumsum().to_numpy();squares=pd.Series(aa*aa).groupby(gg,sort=False).cumsum().to_numpy()
    def prefix(v,j):return np.where(j>start,v[np.maximum(j-1,0)],0.)
    def stats(seconds=None):
        lo=start if seconds is None else np.maximum(start,np.searchsorted(codes,codes-seconds,'left'));count=hi-lo;su=prefix(sums,hi)-prefix(sums,lo);sq=prefix(squares,hi)-prefix(squares,lo)
        mean=np.divide(su,count,out=np.full(len(d),np.nan),where=count>0);var=np.maximum(0,np.divide(sq,count,out=np.full(len(d),np.nan),where=count>0)-mean*mean)
        return tuple(v[inv] for v in [count,su,sq,mean,np.sqrt(var)])
    previous_time=np.where(hi>start,tt[np.maximum(hi-1,0)],np.nan)[inv]
    return stats,previous_time

def build(frame,batch):
    d,restore=enrich(frame);out={};personal,_=grouped(d,['customer_key']);pc,_,_,mu,sd=personal();cat,_=grouped(d,['customer_key','category']);ncat30=cat(30*86400)[0];n30=personal(30*86400)[0];prior=(ncat30+.5)/(n30+7)
    a=np.log1p(d.amt.to_numpy(dtype='float64'));t=d.unix_time.to_numpy()
    for context,keys in CONTEXTS.items():
        origin,_=grouped(d,keys);pair,previous=grouped(d,keys+['category']);n7=origin(7*86400)[0];n30o=origin(30*86400)[0];num7,su7,sq7,_,_=pair(7*86400);num30,su30,sq30,_,_=pair(30*86400)
        if batch==1:
            p7=np.clip((num7+5*prior)/(n7+5),1e-9,1-1e-9);p30=np.clip((num30+5*prior)/(n30o+5),1e-9,1-1e-9)
            values=dict(surprise7=-np.log(p7),surprise30=-np.log(p30),lift7=np.log(p7/prior),lift30=np.log(p30/prior),odds_drift7_30=np.log(p7/(1-p7))-np.log(p30/(1-p30)),log_support30=np.log1p(num30),recency_relative=np.log1p(t-previous)-np.log1p(d.gap.to_numpy()))
        else:
            values={}
            for label,num,su,sq in [('7',num7,su7,sq7),('30',num30,su30,sq30)]:
                m=(su+20*mu)/(num+20);v=np.maximum(0,(sq+20*(sd*sd+mu*mu))/(num+20)-m*m)
                values['log_amount_delta'+label]=a-m;values['log_amount_z'+label]=(a-m)/(np.sqrt(v)+1e-3)
        for op,v in values.items():out[f'tc{batch}_{context}_{op}']=v
    return pd.DataFrame(out,index=restore).sort_index().replace([np.inf,-np.inf],np.nan)

def literal(frame,i,batch):
    row=frame.iloc[i];local=frame.loc[frame.customer_key.eq(row.customer_key)].sort_values(['unix_time','ID'],kind='stable').reset_index(drop=True)
    e,_=enrich(local);j=int(np.flatnonzero(e.ID.to_numpy()==row.ID)[0]);current=e.iloc[j];history=e.loc[e.unix_time.lt(current.unix_time)];h30=history.loc[history.unix_time.ge(current.unix_time-30*86400)]
    prior=(int(h30.category.astype(str).eq(str(current.category)).sum())+.5)/(len(h30)+7);logs=np.log1p(history.amt.to_numpy(dtype='float64'));mu=float(np.mean(logs)) if len(logs) else np.nan;sd=float(np.std(logs)) if len(logs) else np.nan
    last=float(history.unix_time.max()) if len(history) else np.nan;out={}
    for context,keys in CONTEXTS.items():
        mask=np.ones(len(history),dtype=bool)
        for key in keys:mask &= history[key].astype(str).eq(str(current[key])).to_numpy()
        origin=history.loc[mask];pair=origin.loc[origin.category.astype(str).eq(str(current.category))];a7=pair.loc[pair.unix_time.ge(current.unix_time-7*86400)];a30=pair.loc[pair.unix_time.ge(current.unix_time-30*86400)];o7=origin.loc[origin.unix_time.ge(current.unix_time-7*86400)];o30=origin.loc[origin.unix_time.ge(current.unix_time-30*86400)]
        if batch==1:
            p7=float(np.clip((len(a7)+5*prior)/(len(o7)+5),1e-9,1-1e-9));p30=float(np.clip((len(a30)+5*prior)/(len(o30)+5),1e-9,1-1e-9));previous=float(pair.unix_time.max()) if len(pair) else np.nan
            vals=dict(surprise7=-np.log(p7),surprise30=-np.log(p30),lift7=np.log(p7/prior),lift30=np.log(p30/prior),odds_drift7_30=np.log(p7/(1-p7))-np.log(p30/(1-p30)),log_support30=np.log1p(len(a30)),recency_relative=np.log1p(current.unix_time-previous)-np.log1p(current.unix_time-last))
        else:
            vals={}
            for label,sub in [('7',a7),('30',a30)]:
                v=np.log1p(sub.amt.to_numpy(dtype='float64'));m=(v.sum()+20*mu)/(len(v)+20);variance=max(0,((v*v).sum()+20*(sd*sd+mu*mu))/(len(v)+20)-m*m);delta=np.log1p(float(current.amt))-m
                vals['log_amount_delta'+label]=delta;vals['log_amount_z'+label]=delta/(np.sqrt(variance)+1e-3)
        for op,value in vals.items():out[f'tc{batch}_{context}_{op}']=value if np.isfinite(value) else np.nan
    return out
