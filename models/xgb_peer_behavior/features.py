"""Third-tier peer attributes contextualize existing behavior, never labels."""
import numpy as np
import pandas as pd

PEERS=['demographic','occupation','region','population']
TARGETS=['personal_amount_logratio','short_amount_regime','category_diversity5','recent_cadence_scale','home_logdistance']
FIELDS=['ID','unix_time','band']+PEERS+TARGETS
ALPHA=20.;SECONDS=7*86400

def catalog():
    return [dict(name=f'pb_{peer}_{target}_{metric}',peer=peer,target=target,metric=metric,
                 window_seconds=SECONDS,prior_strength=ALPHA,group_keys=[peer,'band'])
            for peer in PEERS for target in TARGETS for metric in ['delta','z']]

def moments(d,keys,values):
    """Groupwise compensated sums, valid-value counts, same-second exclusion."""
    t=d.unix_time.to_numpy(dtype='int64');g=pd.factorize(pd.MultiIndex.from_frame(d[keys]),sort=False)[0].astype('int64')
    order=np.lexsort((t,g));inverse=np.empty(len(d),dtype='int64');inverse[order]=np.arange(len(d))
    tt=t[order];gg=g[order];v=np.asarray(values,dtype='float64')[order];valid=np.isfinite(v);x=np.where(valid,v,0.)
    span=int(t.max()-t.min())+40*86400+1;code=gg*span+tt-int(t.min())+10*86400
    starts=np.r_[0,np.flatnonzero(gg[1:]!=gg[:-1])+1];left=np.repeat(starts,np.diff(np.r_[starts,len(d)]))
    hi=np.searchsorted(code,code,side='left');lo=np.maximum(left,np.searchsorted(code,code-SECONDS,side='left'))
    def window_sum(a):
        cs=pd.Series(a).groupby(gg,sort=False).cumsum().to_numpy()
        return np.where(hi>left,cs[np.maximum(hi-1,0)],0)-np.where(lo>left,cs[np.maximum(lo-1,0)],0)
    count=window_sum(valid.astype('int64'));total=window_sum(x);square=window_sum(x*x)
    return tuple(a[inverse] for a in [count,total,square])

def build(frame):
    assert set(frame)==set(FIELDS),'Label-free whitelist only'
    d=frame.reset_index(drop=True);assert d.ID.is_unique and d.unix_time.is_monotonic_increasing
    output={}
    for target in TARGETS:
        value=d[target].to_numpy(dtype='float64');gn,gs,gq=moments(d,['band'],value)
        gm=np.divide(gs,gn,out=np.full(len(d),np.nan),where=gn>0)
        gsecond=np.divide(gq,gn,out=np.full(len(d),np.nan),where=gn>0)
        for peer in PEERS:
            n,s,q=moments(d,[peer,'band'],value)
            mean=(s+ALPHA*gm)/(n+ALPHA);second=(q+ALPHA*gsecond)/(n+ALPHA)
            std=np.sqrt(np.maximum(0,second-mean*mean));delta=value-mean
            output[f'pb_{peer}_{target}_delta']=delta
            output[f'pb_{peer}_{target}_z']=delta/(std+.1)
    result=pd.DataFrame(output);assert set(result)=={s['name'] for s in catalog()} and not np.isinf(result.to_numpy()).any()
    return result

def literal(frame,i):
    r=frame.iloc[i];past=frame.loc[frame.unix_time.lt(r.unix_time)&frame.unix_time.ge(r.unix_time-SECONDS)&frame.band.eq(r.band)]
    result={}
    for target in TARGETS:
        values=past[target].astype('float64');values=values.loc[np.isfinite(values)]
        gm=values.mean();gq=np.square(values).mean()
        for peer in PEERS:
            joint=past.loc[past[peer].eq(r[peer]),target].astype('float64');joint=joint.loc[np.isfinite(joint)]
            mean=(joint.sum()+ALPHA*gm)/(len(joint)+ALPHA)
            second=(np.square(joint).sum()+ALPHA*gq)/(len(joint)+ALPHA)
            std=np.sqrt(max(0,second-mean*mean)) if np.isfinite(mean) else np.nan
            delta=float(r[target])-mean
            result[f'pb_{peer}_{target}_delta']=delta;result[f'pb_{peer}_{target}_z']=delta/(std+.1)
    return result
