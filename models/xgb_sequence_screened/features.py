"""Sequence structure beyond transaction levels, strict current-second exclusion."""
from collections import Counter
import numpy as np
import pandas as pd

FIELDS=['ID','unix_time','customer_key','amt','category','merchant','merch_lat','merch_long']
DEFINITIONS={
 'sq_category_js5_vs20':'Jensen-Shannon distance in bits between last5 categories and preceding20 (disjoint), at least5 older rows.',
 'sq_merchant_js5_vs20':'Same distribution drift for merchants, last5 vs preceding20.',
 'sq_category_switch_shift':'Category switch fraction in last5 completed transitions minus preceding20, at least3 transitions in each.',
 'sq_merchant_return_aba20':'Fraction of last20 complete triples forming A-B-A with A!=B.',
 'sq_amount_order_corr10':'Pearson correlation of log1p(amount) with chronological position over last10 rows, at least3.',
 'sq_amount_gap_corr20':'Correlation of log1p(amount) with log1p(positive preceding-row gap) over last20 pairs, at least3 valid.',
 'sq_amount_alternation20':'Fraction of last20 valid adjacent nonzero amount-change pairs whose signs reverse.',
 'sq_amount_lag_corr20':'Correlation of log1p amounts and their one-row lag over last20 completed pairs, at least3 valid.',
 'sq_gap_cv20':'Population std/mean of last20 completed distinct-second positive gaps, at least3.',
 'sq_gap_compression_corr10':'Correlation of prior log gaps with chronological position over last10 completed distinct-second gaps, at least3.',
 'sq_current_gap_rank20':'Fraction of last20 completed distinct-second gaps strictly less than current gap, at least3.',
 'sq_gap_median_shift':'log1p(median last5 completed gaps) minus log1p(median preceding20 gaps), at least3 in each.',
 'sq_amount_repeat_fraction20':'1 - distinct integer-cent amounts/number of last20 rows, at least5.',
 'sq_current_amount_seen20':'Fraction of last20 earlier rows with same rounded integer-cent amount as current row, at least5.',
 'sq_path_efficiency5':'Straight-line distance between first/last of last5 locations divided by path length, min3 rows; stationary path=0.',
 'sq_nearest_prior10_logkm':'log1p smallest haversine distance current location to last10 earlier merchant locations), at least3.',
}

def catalog():return [dict(name=k,definition=v,family='personal_sequence') for k,v in DEFINITIONS.items()]

def corr(x,y):
    x=np.asarray(x,dtype='float64');y=np.asarray(y,dtype='float64');v=np.isfinite(x)&np.isfinite(y);x=x[v];y=y[v]
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:return np.nan
    return float(np.corrcoef(x,y)[0,1])

def js(a,b):
    if len(a)<5 or len(b)<5:return np.nan
    ca=Counter(a);cb=Counter(b);keys=list(ca.keys()|cb.keys());p=np.array([ca[k]/len(a) for k in keys]);q=np.array([cb[k]/len(b) for k in keys]);m=(p+q)/2
    return float((np.sum(p[p>0]*np.log2(p[p>0]/m[p>0]))+np.sum(q[q>0]*np.log2(q[q>0]/m[q>0])))/2)

def km(a,b,c,d):
    a,b,c,d=[np.radians(np.asarray(v,dtype='float64')) for v in [a,b,c,d]]
    z=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    return 12742.0176*np.arcsin(np.sqrt(np.clip(z,0,1)))

def build(frame):
    assert set(frame)==set(FIELDS),'Only label-free sequence inputs'
    d=frame.reset_index(drop=True);assert d.ID.is_unique and d.unix_time.is_monotonic_increasing
    output={k:np.full(len(d),np.nan) for k in DEFINITIONS};t=d.unix_time.to_numpy();a=d.amt.to_numpy(dtype='float64')
    cc=d.category.to_numpy();mm=d.merchant.to_numpy();la=d.merch_lat.to_numpy(dtype='float64');ln=d.merch_long.to_numpy(dtype='float64')
    for idx in d.groupby('customer_key',sort=False,observed=True).indices.values():
        tt=t[idx];aa=a[idx];cats=cc[idx];merchants=mm[idx];lat=la[idx];lon=ln[idx];n=len(idx)
        hi=np.searchsorted(tt,tt,side='left');prev=np.maximum(hi-1,0);logs=np.log1p(aa);amount=pd.Series(logs);position=pd.Series(np.arange(n,dtype='float64'))
        gaps=np.r_[np.nan,np.diff(tt).astype('float64')];loggap=np.log1p(np.where(gaps>0,gaps,np.nan))
        values={
          'sq_amount_order_corr10':amount.rolling(10,min_periods=3).corr(position).to_numpy(),
          'sq_amount_gap_corr20':amount.rolling(20,min_periods=3).corr(pd.Series(loggap)).to_numpy(),
          'sq_amount_lag_corr20':amount.rolling(20,min_periods=3).corr(amount.shift(1)).to_numpy(),
        }
        signs=np.sign(np.r_[np.nan,np.diff(aa)]);valid=(signs!=0)&np.isfinite(signs)&np.r_[False,(signs[:-1]!=0)&np.isfinite(signs[:-1])]
        alt=np.where(valid,signs*np.r_[np.nan,signs[:-1]]<0,np.nan).astype('float64')
        values['sq_amount_alternation20']=pd.Series(alt).rolling(20,min_periods=3).mean().to_numpy()
        aba=np.full(n,np.nan)
        if n>=3:aba[2:]=((merchants[2:]==merchants[:-2])&(merchants[1:-1]!=merchants[:-2])).astype(float)
        values['sq_merchant_return_aba20']=pd.Series(aba).rolling(20,min_periods=1).mean().to_numpy()
        switches=np.r_[np.nan,(cats[1:]!=cats[:-1]).astype(float)];ss=pd.Series(switches)
        values['sq_category_switch_shift']=(ss.rolling(5,min_periods=3).mean()-ss.shift(5).rolling(20,min_periods=3).mean()).to_numpy()
        for name,v in values.items():output[name][idx]=np.where(hi>0,v[prev],np.nan)
        for k in range(n):
            end=k+1;last=cats[max(0,end-5):end];older=cats[max(0,end-25):max(0,end-5)]
            output['sq_category_js5_vs20'][idx[k]]=js(last,older)
            output['sq_merchant_js5_vs20'][idx[k]]=js(merchants[max(0,end-5):end],merchants[max(0,end-25):max(0,end-5)])
        # JSD above is indexed by history endpoint; map to strict history query.
        for name in ['sq_category_js5_vs20','sq_merchant_js5_vs20']:
            v=output[name][idx].copy();output[name][idx]=np.where(hi>0,v[prev],np.nan)
        cents=np.rint(aa*100).astype('int64');unique=pd.Series(cents).rolling(20,min_periods=5).apply(lambda x:len(set(x)),raw=True).to_numpy()
        count=np.minimum(np.arange(n)+1,20);repeat=1-unique/count;output['sq_amount_repeat_fraction20'][idx]=np.where(hi>0,repeat[prev],np.nan)
        starts=np.r_[0,np.flatnonzero(tt[1:]!=tt[:-1])+1];ends=np.r_[starts[1:],n];ut=tt[starts];gg=np.r_[np.nan,np.diff(ut).astype('float64')]
        gs=pd.Series(gg);order=pd.Series(np.arange(len(ut),dtype='float64'))
        cv=(gs.rolling(20,min_periods=3).std(ddof=0)/gs.rolling(20,min_periods=3).mean()).to_numpy()
        compression=pd.Series(np.log1p(gg)).rolling(10,min_periods=3).corr(order).to_numpy()
        medianchange=(np.log1p(gs.rolling(5,min_periods=3).median())-np.log1p(gs.shift(5).rolling(20,min_periods=3).median())).to_numpy()
        for j,(s,e) in enumerate(zip(starts,ends)):
            ix=idx[s:e]
            if j:
                output['sq_gap_cv20'][ix]=cv[j-1];output['sq_gap_compression_corr10'][ix]=compression[j-1];output['sq_gap_median_shift'][ix]=medianchange[j-1]
                hist=gg[max(0,j-20):j];hist=hist[np.isfinite(hist)]
                if len(hist)>=3:output['sq_current_gap_rank20'][ix]=np.mean(hist<gg[j])
            history=cents[max(0,s-20):s]
            if len(history)>=5:output['sq_current_amount_seen20'][ix]=[np.mean(history==v) for v in cents[s:e]]
            if s>=3:
                lo=max(0,s-5);path=float(np.sum(km(lat[lo:s-1],lon[lo:s-1],lat[lo+1:s],lon[lo+1:s])))
                efficiency=float(km(lat[lo],lon[lo],lat[s-1],lon[s-1]))/path if path>0 else 0.
                output['sq_path_efficiency5'][ix]=efficiency
                lo=max(0,s-10)
                for k in range(s,e):output['sq_nearest_prior10_logkm'][idx[k]]=np.log1p(np.min(km(lat[lo:s],lon[lo:s],lat[k],lon[k])))
    out=pd.DataFrame(output);out=out.replace([np.inf,-np.inf],np.nan);return out

def literal(frame,i):
    r=frame.iloc[i];p=frame.loc[frame.customer_key.eq(r.customer_key)&frame.unix_time.lt(r.unix_time)]
    a=p.amt.to_numpy(dtype='float64');v=np.log1p(a);n=len(p);c=p.category.to_numpy();m=p.merchant.to_numpy();t=p.unix_time.to_numpy();out={k:np.nan for k in DEFINITIONS}
    out['sq_category_js5_vs20']=js(c[-5:],c[max(0,n-25):max(0,n-5)])
    out['sq_merchant_js5_vs20']=js(m[-5:],m[max(0,n-25):max(0,n-5)])
    sw=(c[1:]!=c[:-1]).astype(float)
    if len(sw)>=8:out['sq_category_switch_shift']=np.mean(sw[-5:])-np.mean(sw[max(0,len(sw)-25):-5])
    if n>=3:out['sq_merchant_return_aba20']=float(np.mean(((m[2:]==m[:-2])&(m[1:-1]!=m[:-2]))[-20:]))
    out['sq_amount_order_corr10']=corr(v[-10:],np.arange(n)[-10:])
    gaps=np.r_[np.nan,np.diff(t).astype('float64')] if n else np.array([])
    out['sq_amount_gap_corr20']=corr(v[-20:],np.log1p(np.where(gaps[-20:]>0,gaps[-20:],np.nan)))
    if n:out['sq_amount_lag_corr20']=corr(v[-20:],np.r_[np.nan,v[:-1]][-20:])
    signs=np.sign(np.diff(a));turns=[]
    for j in range(max(1,len(signs)-20),len(signs)):
        if signs[j]!=0 and signs[j-1]!=0:turns.append(float(signs[j]*signs[j-1]<0))
    if len(turns)>=3:out['sq_amount_alternation20']=float(np.mean(turns))
    unique_times=np.unique(t);g=np.diff(unique_times).astype('float64')
    if len(g)>=3:
        out['sq_gap_cv20']=float(np.std(g[-20:])/np.mean(g[-20:]))
        out['sq_gap_compression_corr10']=corr(np.log1p(g[-10:]),np.arange(len(g))[-10:])
        out['sq_current_gap_rank20']=float(np.mean(g[-20:]<int(r.unix_time)-unique_times[-1]))
    if len(g)>=8:out['sq_gap_median_shift']=np.log1p(np.median(g[-5:]))-np.log1p(np.median(g[max(0,len(g)-25):-5]))
    if n>=5:
        cents=np.rint(a[-20:]*100).astype('int64');out['sq_amount_repeat_fraction20']=1-len(set(cents))/len(cents)
        out['sq_current_amount_seen20']=float(np.mean(cents==int(np.rint(float(r.amt)*100))))
    if n>=3:
        lat=p.merch_lat.to_numpy(dtype='float64');lon=p.merch_long.to_numpy(dtype='float64');lo=max(0,n-5)
        path=float(np.sum(km(lat[lo:n-1],lon[lo:n-1],lat[lo+1:n],lon[lo+1:n])))
        out['sq_path_efficiency5']=float(km(lat[lo],lon[lo],lat[-1],lon[-1]))/path if path>0 else 0.
        out['sq_nearest_prior10_logkm']=np.log1p(np.min(km(lat[-10:],lon[-10:],r.merch_lat,r.merch_long)))
    return out
