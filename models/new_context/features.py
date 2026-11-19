"""New label-free context. Every history window is [t-window,t)."""
from collections import Counter
from bisect import bisect_left, insort
import numpy as np
import pandas as pd

GROUPS = {
    'global_frequency': [f'global_{dim}_{kind}_{days}d'
                         for dim in ['category','merchant','hour','state','job']
                         for days in [1,7] for kind in ['share','logcount']],
    'global_category_amount': ['global_category_logmean_7d','logamt_vs_global_category_7d'],
    'personal_history': ['personal_sum_24h','personal_max_prior','amt_over_personal_max',
                         'personal_std_prior','personal_amt_z','personal_nmerch_24h',
                         'personal_ncat_24h','seconds_same_category','personal_amt_rank',
                         'personal_night_share'],
    'geography': ['home_merchant_km','previous_merchant_km','merchant_speed_kmh'],
}
ALL = sum(GROUPS.values(), [])
INPUTS = ['ID','unix_time','customer_key','amt','category','merchant','hour','state','job',
          'lat','long','merch_lat','merch_long']


def haversine(a,b,c,d):
    a,b,c,d = [np.radians(np.asarray(x,dtype=float)) for x in [a,b,c,d]]
    z=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    return 6371.0088*2*np.arcsin(np.sqrt(np.clip(z,0,1)))


def build(frame):
    assert set(frame.columns)==set(INPUTS), 'Whitelist excludes labels and other information'
    d=frame.reset_index(drop=True)
    t=d.unix_time.to_numpy(dtype=np.int64); amount=d.amt.to_numpy(dtype=float)
    assert np.all(t[1:]>=t[:-1])
    out=pd.DataFrame(index=d.index,columns=ALL,dtype=float)
    for days in [1,7]:
        left=np.searchsorted(t,t-days*86400,side='left')
        right=np.searchsorted(t,t,side='left')
        total=right-left
        for dim in ['category','merchant','hour','state','job']:
            for idx in d.groupby(dim,sort=False,observed=True).indices.values():
                tt=t[idx]; lo=np.searchsorted(tt,tt-days*86400,side='left')
                hi=np.searchsorted(tt,tt,side='left'); count=hi-lo
                out.loc[idx,f'global_{dim}_share_{days}d']=(count+.5)/(total[idx]+1.)
                out.loc[idx,f'global_{dim}_logcount_{days}d']=np.log1p(count)
                if dim=='category' and days==7:
                    prefix=np.r_[0.,np.cumsum(np.log1p(amount[idx]))]
                    mean=np.divide(prefix[hi]-prefix[lo],count,
                                   out=np.full(len(idx),np.nan),where=count>0)
                    out.loc[idx,'global_category_logmean_7d']=mean
                    out.loc[idx,'logamt_vs_global_category_7d']=np.log1p(amount[idx])-mean
    out['home_merchant_km']=haversine(d.lat,d['long'],d.merch_lat,d.merch_long)
    for idx in d.groupby('customer_key',sort=False,observed=True).indices.values():
        tt=t[idx]; aa=amount[idx]; n=len(idx)
        hi=np.searchsorted(tt,tt,side='left')
        lo=np.searchsorted(tt,tt-86400,side='left')
        cs=np.r_[0.,np.cumsum(aa)]; sq=np.r_[0.,np.cumsum(aa*aa)]
        out.loc[idx,'personal_sum_24h']=cs[hi]-cs[lo]
        means=np.divide(cs[hi],hi,out=np.full(n,np.nan),where=hi>0)
        var=np.divide(sq[hi],hi,out=np.full(n,np.nan),where=hi>0)-means*means
        std=np.sqrt(np.maximum(0,var)) # population standard deviation of strict prior rows
        out.loc[idx,'personal_std_prior']=std
        out.loc[idx,'personal_amt_z']=(aa-means)/(std+1.)
        mx=np.r_[np.nan,np.maximum.accumulate(aa)][hi]
        out.loc[idx,'personal_max_prior']=mx
        out.loc[idx,'amt_over_personal_max']=np.divide(aa,mx,out=np.full(n,np.nan),where=mx>0)
        night=np.isin(d.hour.iloc[idx].astype(int),[22,23,0,1,2,3]).astype(int)
        nightcs=np.r_[0,np.cumsum(night)]
        out.loc[idx,'personal_night_share']=np.divide(nightcs[hi],hi,out=np.full(n,np.nan),where=hi>0)
        # Same-second previous merchant locations are averaged; no arbitrary ID choice.
        ml=d.merch_lat.to_numpy()[idx]; mn=d.merch_long.to_numpy()[idx]
        starts=np.r_[0,np.flatnonzero(tt[1:]!=tt[:-1])+1]; ends=np.r_[starts[1:],n]
        prevlat=np.full(n,np.nan); prevlon=prevlat.copy(); prevtime=prevlat.copy()
        history=[]; merchants=Counter(); categories=Counter(); left=0
        nm=np.zeros(n);nc=np.zeros(n);ranks=np.full(n,np.nan)
        mm=d.merchant.to_numpy()[idx]; cc=d.category.to_numpy()[idx]
        for j,(start,end) in enumerate(zip(starts,ends)):
            while left<start and tt[left]<tt[start]-86400:
                merchants[mm[left]]-=1; categories[cc[left]]-=1
                if not merchants[mm[left]]: del merchants[mm[left]]
                if not categories[cc[left]]: del categories[cc[left]]
                left+=1
            nm[start:end]=len(merchants)
            nc[start:end]=len(categories)
            if history:
                ranks[start:end]=[bisect_left(history,x)/len(history) for x in aa[start:end]]
            if j:
                ps,pe=starts[j-1],ends[j-1]
                prevlat[start:end]=np.mean(ml[ps:pe]);prevlon[start:end]=np.mean(mn[ps:pe])
                prevtime[start:end]=tt[ps]
            for k in range(start,end):
                merchants[mm[k]]+=1;categories[cc[k]]+=1;insort(history,aa[k])
        distance=haversine(prevlat,prevlon,ml,mn)
        out.loc[idx,'personal_nmerch_24h']=nm
        out.loc[idx,'personal_ncat_24h']=nc
        out.loc[idx,'personal_amt_rank']=ranks
        out.loc[idx,'previous_merchant_km']=distance
        out.loc[idx,'merchant_speed_kmh']=distance/((tt-prevtime)/3600.)
    for idx in d.groupby(['customer_key','category'],sort=False,observed=True).indices.values():
        tt=t[idx]; prev=np.searchsorted(tt,tt,side='left')-1
        out.loc[idx,'seconds_same_category']=np.where(prev>=0,tt-tt[np.maximum(prev,0)],np.nan)
    assert not np.isinf(out.to_numpy()).any()
    return out
