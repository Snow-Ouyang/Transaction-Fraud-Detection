"""Day/week circular timing distributions, strict past, label-free."""
import numpy as np
import pandas as pd
FIELDS=['ID','unix_time','customer_key','category','merchant','hour','weekday','amt']
SIGNALS=['amt']
CONTEXTS={'person':['customer_key'],'person_category':['customer_key','category'],'person_merchant':['customer_key','merchant']}
PERIODS={'day':86400,'week':604800}

def catalog(batch):
    assert batch==1
    specs=[]
    for context in CONTEXTS:
        for period in PERIODS:
            for days in [7,30]:
                for op in ['phase_mismatch','kernel_surprise','concentration']:
                    specs.append(dict(name=f'cy_{context}_{period}_{days}d_{op}',context=context,period=period,days=days,op=op))
            for op in ['center_shift','concentration_shift']:
                specs.append(dict(name=f'cy_{context}_{period}_{op}',context=context,period=period,op=op))
    return specs

def descriptions():
    return dict(phase_mismatch='R - current unit-phase dot past first circular moment;R is resultant concentration.',
      kernel_surprise='-log((1.5+2*dot(first moment)+.5*dot(second moment))/4+.001);nonnegative squared-cosine mixture kernel.',
      concentration='Norm of past first circular moment.',center_shift='1-cos(angle between7d and30d first circular moments),undefined if either concentration<=1e-8.',
      concentration_shift='7d first-moment concentration minus30d concentration.')

def moments(d,keys,period,days):
    ids=pd.factorize(pd.MultiIndex.from_frame(d[keys]),sort=False)[0].astype('int64');t=d.unix_time.to_numpy(dtype='int64');order=np.lexsort((t,ids));inv=np.argsort(order)
    tt=t[order];gg=ids[order];span=int(t.max()-t.min())+100*86400+1;codes=gg*span+(tt-int(t.min()))+40*86400
    starts=np.r_[0,np.flatnonzero(np.diff(gg)!=0)+1];start=np.repeat(starts,np.diff(np.r_[starts,len(d)]));hi=np.searchsorted(codes,codes,'left');lo=np.maximum(start,np.searchsorted(codes,codes-days*86400,'left'));count=hi-lo
    phase=(tt%period).astype('float64')*(2*np.pi/period);columns=[]
    for v in [np.cos(phase),np.sin(phase),np.cos(2*phase),np.sin(2*phase)]:
        total=pd.Series(v).groupby(gg,sort=False).cumsum().to_numpy();end=np.where(hi>start,total[np.maximum(hi-1,0)],0.);begin=np.where(lo>start,total[np.maximum(lo-1,0)],0.)
        columns.append(np.divide(end-begin,count,out=np.full(len(d),np.nan),where=count>0)[inv])
    return count[inv],np.column_stack(columns)

def build(frame,batch):
    assert batch==1 and set(frame)==set(FIELDS),'Only label-free whitelist accepted'
    d=frame.reset_index(drop=True);assert d.ID.is_unique and d.unix_time.is_monotonic_increasing
    out={};t=d.unix_time.to_numpy(dtype='int64')
    for period,seconds in PERIODS.items():
        theta=(t%seconds).astype('float64')*(2*np.pi/seconds);u=np.column_stack([np.cos(theta),np.sin(theta),np.cos(2*theta),np.sin(2*theta)])
        prior={days:moments(d,['customer_key'],seconds,days)[1] for days in [7,30]}
        for context,keys in CONTEXTS.items():
            mus={}
            for days in [7,30]:
                if context=='person':mu=prior[days]
                else:
                    count,raw=moments(d,keys,seconds,days);mu=(np.nan_to_num(raw)*count[:,None]+10*prior[days])/(count[:,None]+10)
                mus[days]=mu;r=np.sqrt(np.square(mu[:,:2]).sum(axis=1));dot=(mu[:,:2]*u[:,:2]).sum(axis=1);dot2=(mu[:,2:]*u[:,2:]).sum(axis=1)
                out[f'cy_{context}_{period}_{days}d_phase_mismatch']=np.maximum(0,r-dot)
                out[f'cy_{context}_{period}_{days}d_kernel_surprise']=-np.log(np.maximum(0,(1.5+2*dot+.5*dot2)/4)+.001)
                out[f'cy_{context}_{period}_{days}d_concentration']=r
            r7=np.linalg.norm(mus[7][:,:2],axis=1);r30=np.linalg.norm(mus[30][:,:2],axis=1);den=r7*r30;dot=(mus[7][:,:2]*mus[30][:,:2]).sum(axis=1)
            out[f'cy_{context}_{period}_center_shift']=1-np.clip(np.divide(dot,den,out=np.full(len(d),np.nan),where=den>1e-16),-1,1)
            out[f'cy_{context}_{period}_concentration_shift']=r7-r30
    return pd.DataFrame(out).replace([np.inf,-np.inf],np.nan)

def literal(frame,i,batch):
    row=frame.iloc[i];past=frame.loc[frame.customer_key.eq(row.customer_key)&frame.unix_time.lt(row.unix_time)];out={}
    for period,seconds in PERIODS.items():
        theta=(int(row.unix_time)%seconds)*2*np.pi/seconds;u=np.array([np.cos(theta),np.sin(theta),np.cos(2*theta),np.sin(2*theta)])
        for context,keys in CONTEXTS.items():
            mus={}
            for days in [7,30]:
                pp=past.loc[past.unix_time.ge(row.unix_time-days*86400)]
                tt=pp.unix_time.to_numpy(dtype='int64')%seconds;a=tt.astype('float64')*2*np.pi/seconds
                v=np.column_stack([np.cos(a),np.sin(a),np.cos(2*a),np.sin(2*a)])
                prior=v.mean(axis=0) if len(pp) else np.full(4,np.nan)
                mask=np.ones(len(pp),dtype=bool)
                for key in keys:mask &= pp[key].astype(str).eq(str(row[key])).to_numpy()
                vv=v[mask];mu=prior if context=='person' else (vv.sum(axis=0)+10*prior)/(len(vv)+10)
                mus[days]=mu;r=float(np.linalg.norm(mu[:2]));dot=float(np.dot(mu[:2],u[:2]));dot2=float(np.dot(mu[2:],u[2:]));prefix=f'cy_{context}_{period}_{days}d_'
                out[prefix+'phase_mismatch']=np.maximum(0,r-dot);out[prefix+'kernel_surprise']=-np.log(np.maximum(0,(1.5+2*dot+.5*dot2)/4)+.001);out[prefix+'concentration']=r
            r7=np.linalg.norm(mus[7][:2]);r30=np.linalg.norm(mus[30][:2]);den=r7*r30
            out[f'cy_{context}_{period}_center_shift']=1-float(np.clip(np.dot(mus[7][:2],mus[30][:2])/den,-1,1)) if den>1e-16 else np.nan
            out[f'cy_{context}_{period}_concentration_shift']=r7-r30
    return out
