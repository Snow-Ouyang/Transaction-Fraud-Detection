"""Finite error-informed hypotheses;label-free,strict earlier-second histories."""
import numpy as np
import pandas as pd
FIELDS=['ID','unix_time','customer_key','amt','category','merchant','hour']
SIGNALS=['amt']
SHIFT=['recent_above_old75_fraction','plateau_run_above_old75','rise_x_return_to_old75','rise_x_new_level_distance','rise_x_plateau_stability','rise_x_new_category_share','stable_shift_current_new_category','rise_x_oldmerchant_retention']

def catalog(batch):
    assert batch==1;out=[]
    for ceiling in [30,50]:
        for hours in [6,24]:
            for op in ['small_logcount','small_samecategory_share','small_merchant_diversity']:
                out.append(dict(name=f'ef_small{ceiling}_{hours}h_{op}',op=op,ceiling=ceiling,hours=hours))
    for hours in [6,24]:
        for op in ['near_amount_logcount','near_amount_merchant_diversity']:out.append(dict(name=f'ef_near50_{hours}h_{op}',op=op,hours=hours))
    out += [dict(name='ef_shift_'+op,op=op) for op in SHIFT]
    return out

def descriptions():
    return dict(small_logcount='If current amount<=ceiling,log1p number of prior-window amounts<=ceiling;otherwise0.',
      small_samecategory_share='If current small,(same-category prior small count+.5)/(all prior small count+7);otherwise0.',
      small_merchant_diversity='If current small,distinct merchants/prior small count,min2 historical small transactions;otherwise0.',
      near_amount_logcount='If current<=50,log1p prior-window count within max(2,15%current amount) of current amount;otherwise0.',
      near_amount_merchant_diversity='If current<=50,distinct merchants/number of similar amounts in window,min2;otherwise0.',
      recent_above_old75_fraction='Fraction last5 amounts above preceding disjoint20 q75;require5recent/10older.',
      plateau_run_above_old75='Number of consecutive ending prior amounts above disjoint preceding20 q75,capped5.',
      rise_x_return_to_old75='Positive log(mean recent5+1)-log(mean old20+1) times current amount<=old20 q75.',
      rise_x_new_level_distance='Positive rise times abs(log(current+1)-median(log recent5))/(median absolute log deviation+.1).',
      rise_x_plateau_stability='Positive rise/(population std(log recent5)+.1).',
      rise_x_new_category_share='Positive rise times fraction recent5 categories absent from old20 categories.',
      stable_shift_current_new_category='rise/(std(log recent5)+.1) times current category present recent5 but absent old20.',
      rise_x_oldmerchant_retention='Positive rise times fraction recent5 merchants present among old20 merchants.')

def build(frame,batch):
    assert batch==1 and set(frame)==set(FIELDS),'Label-free whitelist only'
    d=frame.reset_index(drop=True);assert d.ID.is_unique and d.unix_time.is_monotonic_increasing
    d=d.sort_values(['unix_time','ID'],kind='stable');restore=d.index.to_numpy();d=d.reset_index(drop=True)
    out={s['name']:np.full(len(d),np.nan) for s in catalog(1)};t=d.unix_time.to_numpy();a=d.amt.to_numpy(dtype='float64');cat=d.category.astype(str).to_numpy();merchant=d.merchant.astype(str).to_numpy()
    for ix in d.groupby('customer_key',sort=False).indices.values():
        tt=t[ix];aa=a[ix];cc=cat[ix];mm=merchant[ix];starts=np.r_[0,np.flatnonzero(np.diff(tt)!=0)+1];ends=np.r_[starts[1:],len(ix)]
        for s,e in zip(starts,ends):
            for hours in [6,24]:
                lo=int(np.searchsorted(tt,tt[s]-hours*3600,'left'));ha=aa[lo:s];hc=cc[lo:s];hm=mm[lo:s]
                for ceiling in [30,50]:
                    selected=ha<=ceiling;smallcats=hc[selected];smallmerchants=hm[selected];n=int(selected.sum());div=len(set(smallmerchants))/n if n>=2 else np.nan
                    for j in range(s,e):
                        active=aa[j]<=ceiling;gi=ix[j]
                        out[f'ef_small{ceiling}_{hours}h_small_logcount'][gi]=np.log1p(n) if active else 0.
                        out[f'ef_small{ceiling}_{hours}h_small_samecategory_share'][gi]=(np.sum(smallcats==cc[j])+.5)/(n+7) if active else 0.
                        out[f'ef_small{ceiling}_{hours}h_small_merchant_diversity'][gi]=div if active else 0.
                for j in range(s,e):
                    if aa[j]<=50:
                        near=np.abs(ha-aa[j])<=max(2.,.15*aa[j]);n=int(near.sum());count=np.log1p(n);div=len(set(hm[near]))/n if n>=2 else np.nan
                    else:count=div=0.
                    out[f'ef_near50_{hours}h_near_amount_logcount'][ix[j]]=count;out[f'ef_near50_{hours}h_near_amount_merchant_diversity'][ix[j]]=div
            if s>=15:
                recent=aa[s-5:s];older=aa[max(0,s-25):s-5];q75=float(np.quantile(older,.75));rise=max(0.,np.log1p(np.mean(recent))-np.log1p(np.mean(older)));logs=np.log1p(recent);std=float(np.std(logs));median=float(np.median(logs));mad=float(np.median(np.abs(logs-median)))
                above=recent>q75;run=0
                for value in above[::-1]:
                    if not value:break
                    run+=1
                oldcats=set(cc[max(0,s-25):s-5]);recentcats=set(cc[s-5:s]);oldmerchants=set(mm[max(0,s-25):s-5]);newshare=np.mean([c not in oldcats for c in cc[s-5:s]]);retention=np.mean([m in oldmerchants for m in mm[s-5:s]])
                for j in range(s,e):
                    values=[float(np.mean(above)),float(run),rise*float(aa[j]<=q75),rise*abs(np.log1p(aa[j])-median)/(mad+.1),rise/(std+.1),rise*newshare,rise/(std+.1)*float(cc[j] in recentcats and cc[j] not in oldcats),rise*retention]
                    for op,v in zip(SHIFT,values):out['ef_shift_'+op][ix[j]]=v
    return pd.DataFrame(out,index=restore).sort_index().replace([np.inf,-np.inf],np.nan)

def literal(frame,i,batch):
    row=frame.iloc[i];p=frame.loc[frame.customer_key.eq(row.customer_key)&frame.unix_time.lt(row.unix_time)].sort_values(['unix_time','ID'],kind='stable');out={}
    for spec in catalog(1):
        op=spec['op']
        if 'hours' in spec:
            h=p.loc[p.unix_time.ge(row.unix_time-spec['hours']*3600)]
            if op.startswith('small_'):
                if float(row.amt)>spec['ceiling']:v=0.
                else:
                    z=h.loc[h.amt.le(spec['ceiling'])];n=len(z)
                    if op=='small_logcount':v=np.log1p(n)
                    elif op=='small_samecategory_share':v=(int(z.category.astype(str).eq(str(row.category)).sum())+.5)/(n+7)
                    else:v=z.merchant.nunique()/n if n>=2 else np.nan
            elif float(row.amt)>50:v=0.
            else:
                z=h.loc[(h.amt-float(row.amt)).abs().le(max(2.,.15*float(row.amt)))];n=len(z);v=np.log1p(n) if op=='near_amount_logcount' else z.merchant.nunique()/n if n>=2 else np.nan
        elif len(p)<15:v=np.nan
        else:
            r=p.iloc[-5:];o=p.iloc[max(0,len(p)-25):-5];ra=r.amt.to_numpy(dtype='float64');oa=o.amt.to_numpy(dtype='float64');q=float(np.quantile(oa,.75));rise=max(0.,np.log1p(ra.mean())-np.log1p(oa.mean()));logs=np.log1p(ra);sd=float(np.std(logs));median=float(np.median(logs));mad=float(np.median(np.abs(logs-median)))
            if op=='recent_above_old75_fraction':v=float(np.mean(ra>q))
            elif op=='plateau_run_above_old75':
                v=0
                for x in ra[::-1]:
                    if x<=q:break
                    v+=1
            elif op=='rise_x_return_to_old75':v=rise*float(row.amt<=q)
            elif op=='rise_x_new_level_distance':v=rise*abs(np.log1p(float(row.amt))-median)/(mad+.1)
            elif op=='rise_x_plateau_stability':v=rise/(sd+.1)
            elif op=='rise_x_new_category_share':v=rise*float(np.mean([c not in set(o.category.astype(str)) for c in r.category.astype(str)]))
            elif op=='stable_shift_current_new_category':v=rise/(sd+.1)*float(str(row.category) in set(r.category.astype(str)) and str(row.category) not in set(o.category.astype(str)))
            else:v=rise*float(np.mean([m in set(o.merchant.astype(str)) for m in r.merchant.astype(str)]))
        out[spec['name']]=float(v) if np.isfinite(v) else np.nan
    return out
