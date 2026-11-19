"""Independent brute-force history checks, including ties and cold starts."""
import numpy as np
import pandas as pd
from features import ALL,INPUTS,build

def distance(a,b,c,d):
    # Independent scalar geometry via atan2 rather than production arcsin.
    a,b,c,d=np.deg2rad([a,b,c,d])
    z=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    return 6371.0088*2*np.arctan2(np.sqrt(np.clip(z,0,1)),np.sqrt(np.clip(1-z,0,1)))

def reference(d,i):
    r=d.iloc[i];h=d.loc[d.unix_time<r.unix_time]
    p=h.loc[h.customer_key==r.customer_key];values={}
    for days in [1,7]:
        w=h.loc[h.unix_time>=r.unix_time-days*86400]
        for dim in ['category','merchant','hour','state','job']:
            count=int((w[dim]==r[dim]).sum())
            values[f'global_{dim}_share_{days}d']=(count+.5)/(len(w)+1.)
            values[f'global_{dim}_logcount_{days}d']=np.log1p(count)
    wc=h.loc[(h.unix_time>=r.unix_time-7*86400)&(h.category==r.category)]
    mean=np.log1p(wc.amt).mean()
    values['global_category_logmean_7d']=mean
    values['logamt_vs_global_category_7d']=np.log1p(r.amt)-mean
    w=p.loc[p.unix_time>=r.unix_time-86400]
    values['personal_sum_24h']=w.amt.sum()
    values['personal_max_prior']=p.amt.max()
    values['amt_over_personal_max']=r.amt/p.amt.max() if len(p) and p.amt.max()>0 else np.nan
    values['personal_std_prior']=p.amt.std(ddof=0)
    values['personal_amt_z']=(r.amt-p.amt.mean())/(p.amt.std(ddof=0)+1)
    values['personal_nmerch_24h']=w.merchant.nunique()
    values['personal_ncat_24h']=w.category.nunique()
    same=p.loc[p.category==r.category]
    values['seconds_same_category']=r.unix_time-same.unix_time.max() if len(same) else np.nan
    values['personal_amt_rank']=float((p.amt<r.amt).mean()) if len(p) else np.nan
    values['personal_night_share']=float(p.hour.astype(int).isin([22,23,0,1,2,3]).mean()) if len(p) else np.nan
    values['home_merchant_km']=distance(r.lat,r['long'],r.merch_lat,r.merch_long)
    last=p.loc[p.unix_time==p.unix_time.max()]
    prev=distance(last.merch_lat.mean(),last.merch_long.mean(),r.merch_lat,r.merch_long) if len(last) else np.nan
    values['previous_merchant_km']=prev
    values['merchant_speed_kmh']=prev/((r.unix_time-last.unix_time.max())/3600) if len(last) else np.nan
    return np.array([values[c] for c in ALL])

def full_audit(d,out):
    rng=np.random.default_rng(7406)
    equal=np.flatnonzero(d.unix_time.duplicated(False))
    points=np.unique(np.r_[0,1,2,rng.choice(len(d),36,replace=False),equal[:8]])
    for i in points:
        np.testing.assert_allclose(out.iloc[i].to_numpy(dtype=float),reference(d,int(i)),rtol=1e-8,atol=1e-7,equal_nan=True)
    return dict(all_passed=True,brute_force_points=len(points),features_per_point=len(ALL),
                same_second_points=int(sum(d.unix_time.duplicated(False).iloc[points])),
                synthetic_tests='cold-start, same-second order invariance, future-prefix invariance, boundaries, label whitelist')

def audit(real):
    # Deliberately include ties within a customer, repeated amounts and exact day boundaries.
    d=real.iloc[:12].copy().reset_index(drop=True)
    d['unix_time']=[0,0,1,100,3600,86400,86400,86401,604800,604800,604801,700000]
    d['customer_key']=[1,1,1,2,1,1,1,2,1,1,1,2]
    d['amt']=[10,20,10,40,80,10,30,60,2,900,10,15]
    d['hour']=pd.Series([0,0,0,1,1,0,0,0,0,0,0,2]).astype(str)
    out=build(d)
    for i in range(len(d)):
        np.testing.assert_allclose(out.iloc[i].to_numpy(dtype=float),reference(d,i),rtol=1e-8,atol=1e-7,equal_nan=True)
    prefix=build(d.iloc[:8])
    np.testing.assert_allclose(prefix,out.iloc[:8],equal_nan=True)
    order=[1,0,2,3,4,6,5,7,9,8,10,11]
    shuffled=build(d.iloc[order].reset_index(drop=True))
    np.testing.assert_allclose(shuffled.to_numpy()[np.argsort(order)],out,equal_nan=True)
    try:build(d.assign(is_fraud=0))
    except AssertionError:pass
    else:raise AssertionError('Label whitelist failure')
