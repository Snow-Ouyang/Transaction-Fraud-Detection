"""Personal familiar-area density: multiple historical locations, not one centroid."""
import numpy as np
import pandas as pd
FIELDS=['ID','unix_time','customer_key','category','merchant','hour','weekday','amt','merch_lat','merch_long']
SIGNALS=['amt']
GROUPS={
 'all20':(20,None,None),'all100':(100,None,None),'all100_7d':(100,7,None),'all100_30d':(100,30,None),
 'category100':(100,None,'category'),'category100_30d':(100,30,'category'),
 'merchant100':(100,None,'merchant'),'merchant100_30d':(100,30,'merchant')}
OPS=['log_nearest_km','kernel20','within50_fraction','recency_weighted_kernel50']

def catalog(batch):
    assert batch==1
    specs=[dict(name=f'sp_{g}_{op}',group=g,op=op) for g in GROUPS for op in OPS]
    specs += [dict(name='sp_'+op,group='contrast',op=op) for op in ['category_nearest_minus_all','merchant_nearest_minus_all','category_kernel_minus_all','nearest_to_mean_logratio']]
    return specs

def descriptions():
    return dict(log_nearest_km='log1p nearest distance to selected strictly prior locations;all groups require3 rows,category/merchant require1.',
      kernel20='Mean exp(-distance_km^2/(2*20^2)) to selected prior locations.',
      within50_fraction='Fraction of selected earlier locations within50km of current merchant location.',
      recency_weighted_kernel50='Mean exp(-distance_km/50) weighted by exp(-age/7days) over selected earlier locations.',
      category_nearest_minus_all='lognearest among current-category prior locations minus all100 lognearest.',
      merchant_nearest_minus_all='lognearest among current-merchant prior locations minus all100 lognearest.',
      category_kernel_minus_all='Current-category spatial kernel20 minus unconditional all100 kernel20.',
      nearest_to_mean_logratio='log((nearest all100 km+.1)/(mean all100 km+.1));captures multimodal familiarity.')

def km(a,b,c,d):
    a,b,c,d=[np.radians(np.asarray(v,dtype='float64')) for v in [a,b,c,d]]
    z=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    return 12742.0176*np.arcsin(np.sqrt(np.clip(z,0,1)))

def build(frame,batch):
    assert batch==1 and set(frame)==set(FIELDS),'Only label-free inputs accepted'
    d=frame.reset_index(drop=True);assert d.ID.is_unique and d.unix_time.is_monotonic_increasing
    d=d.sort_values(['unix_time','ID'],kind='stable');restore=d.index.to_numpy();d=d.reset_index(drop=True)
    out={x['name']:np.full(len(d),np.nan) for x in catalog(1)};ta=d.unix_time.to_numpy();la=d.merch_lat.to_numpy(dtype='float64');ln=d.merch_long.to_numpy(dtype='float64');cc=d.category.astype(str).to_numpy();mm=d.merchant.astype(str).to_numpy()
    for ix in d.groupby('customer_key',sort=False).indices.values():
        tt=ta[ix];lat=la[ix];lon=ln[ix];cat=cc[ix];merchant=mm[ix];hi=np.searchsorted(tt,tt,'left');lags=np.arange(1,101);ind=hi[:,None]-lags;valid=ind>=0;ind=np.maximum(ind,0)
        dist=km(lat[:,None],lon[:,None],lat[ind],lon[ind]);dist=np.where(valid,dist,np.nan);age=tt[:,None]-tt[ind];ker20=np.exp(-np.square(dist)/(2*20**2));ker50=np.exp(-dist/50);w=np.exp(-age/(7*86400));values={}
        for group,(cap,days,condition) in GROUPS.items():
            mask=valid&(lags<=cap)
            if days is not None:mask &= age<=days*86400
            if condition=='category':mask &= cat[ind]==cat[:,None]
            if condition=='merchant':mask &= merchant[ind]==merchant[:,None]
            n=mask.sum(axis=1);enough=n>=(1 if condition else 3);den=np.where(enough,n,np.nan);selected=np.where(mask,dist,np.nan)
            nearest=np.nanmin(selected,axis=1);lognear=np.where(enough,np.log1p(nearest),np.nan);kernel=np.nansum(np.where(mask,ker20,np.nan),axis=1)/den;fraction=np.sum(mask&(dist<=50),axis=1)/den
            ww=np.where(mask,w,0.);weight=ww.sum(axis=1);weighted=np.divide(np.nansum(ww*ker50,axis=1),weight,out=np.full(len(ix),np.nan),where=enough&(weight>0))
            for op,val in zip(OPS,[lognear,kernel,fraction,weighted]):out[f'sp_{group}_{op}'][ix]=val
            values[group]=dict(lognear=lognear,kernel=kernel,nearest=nearest,mean=np.nansum(selected,axis=1)/den)
        out['sp_category_nearest_minus_all'][ix]=values['category100']['lognear']-values['all100']['lognear'];out['sp_merchant_nearest_minus_all'][ix]=values['merchant100']['lognear']-values['all100']['lognear']
        out['sp_category_kernel_minus_all'][ix]=values['category100']['kernel']-values['all100']['kernel'];out['sp_nearest_to_mean_logratio'][ix]=np.log((values['all100']['nearest']+.1)/(values['all100']['mean']+.1))
    return pd.DataFrame(out,index=restore).sort_index().replace([np.inf,-np.inf],np.nan)

def literal(frame,i,batch):
    row=frame.iloc[i];past=frame.loc[frame.customer_key.eq(row.customer_key)&frame.unix_time.lt(row.unix_time)].sort_values(['unix_time','ID'],kind='stable');out={};values={}
    for group,(cap,days,condition) in GROUPS.items():
        h=past.iloc[-cap:]
        if days is not None:h=h.loc[h.unix_time.ge(row.unix_time-days*86400)]
        if condition:h=h.loc[h[condition].astype(str).eq(str(row[condition]))]
        n=len(h);valid=n>=(1 if condition else 3)
        if valid:
            dist=km(float(row.merch_lat),float(row.merch_long),h.merch_lat.to_numpy(dtype='float64'),h.merch_long.to_numpy(dtype='float64'));age=row.unix_time-h.unix_time.to_numpy();w=np.exp(-age/(7*86400));nearest=float(np.min(dist));lognear=np.log1p(nearest);kernel=float(np.mean(np.exp(-dist*dist/(2*20**2))));frac=float(np.mean(dist<=50));weighted=float(np.average(np.exp(-dist/50),weights=w));mean=float(np.mean(dist))
        else:nearest=lognear=kernel=frac=weighted=mean=np.nan
        for op,val in zip(OPS,[lognear,kernel,frac,weighted]):out[f'sp_{group}_{op}']=val
        values[group]=dict(nearest=nearest,lognear=lognear,kernel=kernel,mean=mean)
    out['sp_category_nearest_minus_all']=values['category100']['lognear']-values['all100']['lognear'];out['sp_merchant_nearest_minus_all']=values['merchant100']['lognear']-values['all100']['lognear'];out['sp_category_kernel_minus_all']=values['category100']['kernel']-values['all100']['kernel'];out['sp_nearest_to_mean_logratio']=np.log((values['all100']['nearest']+.1)/(values['all100']['mean']+.1))
    return out
