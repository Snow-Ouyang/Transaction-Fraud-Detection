"""Cross-customer composition and bipartite neighborhoods;strict past seconds."""
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
FIELDS=['ID','unix_time','customer_key','merchant','category','hour','state']
SIGNALS=[]
CONTEXTS={'merchant':['merchant'],'category':['category'],'category_band':['category','band'],'category_state':['category','state']}
METRICS=['log_unique_customers','customer_hhi','first_visit_fraction','current_customer_share','transactions_per_customer']
GRAPH=['mean_jaccard','max_jaccard','mean_cosine','neighbor_coverage','log_common_customers','degree_ratio','supported_neighbor_fraction','weighted_affinity','edge_strength_x_coverage']

def catalog(batch):
    if batch==1:
        out=[dict(name=f'pn1_{g}_{days}d_{op}',context=g,days=days,op=op) for g in CONTEXTS for days in [1,7] for op in METRICS]
        out += [dict(name=f'pn1_{g}_{op}',context=g,op=op) for g in CONTEXTS for op in ['unique_rate_1h_vs1d','first_visit_shift_1h_vs1d']]
        return out
    assert batch==2
    return [dict(name=f'pn2_{days}d_{op}',days=days,op=op) for days in [7,30] for op in GRAPH]

def descriptions():
    return dict(log_unique_customers='log1p distinct customers in strict past window/context.',customer_hhi='Sum of squared transaction shares per customer.',first_visit_fraction='Fraction of past-window events occurring at that customer first-ever second in this context;ties all marked before any updates.',current_customer_share='Current customer prior-event count / all prior context events in window.',transactions_per_customer='Window transaction count / distinct customer count.',unique_rate_1h_vs1d='log((unique customers1h+.5)/(unique customers1d/24+.5)).',first_visit_shift_1h_vs1d='New-relationship-event fraction1h minus fraction1d.',
      mean_jaccard='Mean Jaccard overlap between current merchant other-customer set and customer last5 distinct other merchants customer sets.',max_jaccard='Maximum such Jaccard.',mean_cosine='Mean normalized intersection/sqrt(degree products).',neighbor_coverage='Fraction of current merchant other customers reached through union of customer last5 other merchants.',log_common_customers='log1p number of such reachable current-merchant customers.',degree_ratio='log((current merchant other-customer degree+.5)/(mean preferred merchant other-customer degree+.5)).',supported_neighbor_fraction='Fraction of preferred merchants having at least one other customer shared with current merchant.',weighted_affinity='Mean Jaccard weighted by current customer window transaction counts at preferred merchants.',edge_strength_x_coverage='Current customer transaction fraction at current merchant times neighbor coverage.')

def enrich(frame):
    assert set(frame)==set(FIELDS),'Whitelist label-free fields only'
    d=frame.reset_index(drop=True);assert d.ID.is_unique and d.unix_time.is_monotonic_increasing
    d=d.sort_values(['unix_time','ID'],kind='stable');restore=d.index.to_numpy();d=d.reset_index(drop=True).copy();d['band']=d.hour.astype(int)//6
    return d,restore

def composition(tt,cc,seconds):
    n=len(tt);out={k:np.full(n,np.nan) for k in METRICS+['unique']};counts={};left=right=0;square=0;freshn=0
    first=pd.Series(tt).groupby(cc,sort=False).transform('min').to_numpy();fresh=(tt==first)
    starts=np.r_[0,np.flatnonzero(np.diff(tt)!=0)+1];ends=np.r_[starts[1:],n]
    for start,end in zip(starts,ends):
        cutoff=tt[start]-seconds
        while left<right and tt[left]<cutoff:
            customer=cc[left];old=counts[customer];square+=-2*old+1
            if old==1:del counts[customer]
            else:counts[customer]=old-1
            freshn-=int(fresh[left]);left+=1
        total=right-left;unique=len(counts);out['unique'][start:end]=unique
        if total:
            out['log_unique_customers'][start:end]=np.log1p(unique);out['customer_hhi'][start:end]=square/(total*total);out['first_visit_fraction'][start:end]=freshn/total;out['transactions_per_customer'][start:end]=total/unique
            out['current_customer_share'][start:end]=[counts.get(c,0)/total for c in cc[start:end]]
        for j in range(start,end):
            customer=cc[j];old=counts.get(customer,0);counts[customer]=old+1;square+=2*old+1;freshn+=int(fresh[j])
        right=end
    return out

def graph_values(customer,merchant,customer_merchants,merchant_customers,last_pair):
    tc=customer_merchants.get(customer,{})
    preferred=sorted([m for m in tc if m!=merchant],key=lambda m:(-last_pair[(customer,m)],str(m)))[:5]
    sm=set(merchant_customers.get(merchant,{}))-{customer}
    if len(sm)<2 or not preferred:return {op:np.nan for op in GRAPH}
    sets=[set(merchant_customers.get(m,{}))-{customer} for m in preferred];inter=[len(sm&s) for s in sets];jac=[k/len(sm|s) for k,s in zip(inter,sets)];cos=[k/np.sqrt(len(sm)*len(s)) if len(s) else 0. for k,s in zip(inter,sets)]
    union=set().union(*sets);common=len(sm&union);coverage=common/len(sm);weights=[tc[m] for m in preferred]
    return dict(mean_jaccard=float(np.mean(jac)),max_jaccard=float(np.max(jac)),mean_cosine=float(np.mean(cos)),neighbor_coverage=coverage,log_common_customers=np.log1p(common),degree_ratio=np.log((len(sm)+.5)/(np.mean([len(s) for s in sets])+.5)),supported_neighbor_fraction=float(np.mean(np.array(inter)>0)),weighted_affinity=float(np.average(jac,weights=weights)),edge_strength_x_coverage=tc.get(merchant,0)/sum(tc.values())*coverage)

def build(frame,batch):
    d,restore=enrich(frame);out={s['name']:np.full(len(d),np.nan) for s in catalog(batch)};t=d.unix_time.to_numpy(dtype='int64');customer=d.customer_key.to_numpy()
    if batch==1:
        for name,keys in CONTEXTS.items():
            codes=pd.factorize(pd.MultiIndex.from_frame(d[keys]),sort=False)[0]
            for ix in pd.Series(np.arange(len(d))).groupby(codes,sort=False).indices.values():
                tt=t[ix];cc=customer[ix];stats={seconds:composition(tt,cc,seconds) for seconds in [3600,86400,7*86400]}
                for days in [1,7]:
                    for op in METRICS:out[f'pn1_{name}_{days}d_{op}'][ix]=stats[days*86400][op]
                out[f'pn1_{name}_unique_rate_1h_vs1d'][ix]=np.log((stats[3600]['unique']+.5)/(stats[86400]['unique']/24+.5))
                out[f'pn1_{name}_first_visit_shift_1h_vs1d'][ix]=stats[3600]['first_visit_fraction']-stats[86400]['first_visit_fraction']
    else:
        merchant=d.merchant.astype(str).to_numpy();starts=np.r_[0,np.flatnonzero(np.diff(t)!=0)+1];ends=np.r_[starts[1:],len(d)]
        for days in [7,30]:
            cm={};mc={};last_pair={};left=right=0;seconds=days*86400
            for start,end in zip(starts,ends):
                while left<right and t[left]<t[start]-seconds:
                    c=customer[left];m=merchant[left];cm[c][m]-=1;mc[m][c]-=1
                    if cm[c][m]==0:del cm[c][m]
                    if mc[m][c]==0:del mc[m][c]
                    left+=1
                for j in range(start,end):
                    values=graph_values(customer[j],merchant[j],cm,mc,last_pair)
                    for op,v in values.items():out[f'pn2_{days}d_{op}'][j]=v
                for j in range(start,end):
                    c=customer[j];m=merchant[j]
                    if c not in cm:cm[c]={}
                    if m not in mc:mc[m]={}
                    cm[c][m]=cm[c].get(m,0)+1;mc[m][c]=mc[m].get(c,0)+1;last_pair[(c,m)]=t[j]
                right=end
    return pd.DataFrame(out,index=restore).sort_index().replace([np.inf,-np.inf],np.nan)

def literal(frame,i,batch):
    row=frame.iloc[i];d=frame.reset_index(drop=True).copy();d['band']=d.hour.astype(int)//6;out={}
    if batch==1:
        for name,keys in CONTEXTS.items():
            mask=d.unix_time.lt(row.unix_time).to_numpy()
            for k in keys:mask &= d[k].astype(str).eq(str(int(row.hour)//6) if k=='band' else str(row[k])).to_numpy()
            history=d.loc[mask];first=history.groupby('customer_key',sort=False).unix_time.min();stats={}
            for seconds in [3600,86400,7*86400]:
                h=history.loc[history.unix_time.ge(row.unix_time-seconds)];counts=h.customer_key.value_counts();n=len(h);unique=len(counts)
                fresh=int(np.sum(h.unix_time.to_numpy()==h.customer_key.map(first).to_numpy())) if n else 0
                vals=dict(unique=unique,log_unique_customers=np.log1p(unique) if n else np.nan,customer_hhi=float(np.square(counts.to_numpy()/n).sum()) if n else np.nan,first_visit_fraction=fresh/n if n else np.nan,current_customer_share=int(counts.get(row.customer_key,0))/n if n else np.nan,transactions_per_customer=n/unique if n else np.nan);stats[seconds]=vals
            for days in [1,7]:
                for op in METRICS:out[f'pn1_{name}_{days}d_{op}']=stats[days*86400][op]
            out[f'pn1_{name}_unique_rate_1h_vs1d']=np.log((stats[3600]['unique']+.5)/(stats[86400]['unique']/24+.5));out[f'pn1_{name}_first_visit_shift_1h_vs1d']=stats[3600]['first_visit_fraction']-stats[86400]['first_visit_fraction']
    else:
        for days in [7,30]:
            h=d.loc[d.unix_time.lt(row.unix_time)&d.unix_time.ge(row.unix_time-days*86400)];personal=h.loc[h.customer_key.eq(row.customer_key)];counts=personal.merchant.astype(str).value_counts().to_dict();last=personal.assign(merchant=personal.merchant.astype(str)).groupby('merchant').unix_time.max().to_dict();c=row.customer_key;m=str(row.merchant)
            preferred=sorted([x for x in counts if x!=m],key=lambda x:(-last[x],str(x)))[:5];sm=set(h.loc[h.merchant.astype(str).eq(m),'customer_key'])-{c}
            if len(sm)<2 or not preferred:values={op:np.nan for op in GRAPH}
            else:
                sets=[set(h.loc[h.merchant.astype(str).eq(x),'customer_key'])-{c} for x in preferred];common=[len(sm&ss) for ss in sets];jac=np.array([n/len(sm|ss) for n,ss in zip(common,sets)]);cos=[n/np.sqrt(len(sm)*len(ss)) if len(ss) else 0. for n,ss in zip(common,sets)];shared=len(sm&set().union(*sets));coverage=shared/len(sm)
                values=dict(mean_jaccard=float(np.mean(jac)),max_jaccard=float(np.max(jac)),mean_cosine=float(np.mean(cos)),neighbor_coverage=coverage,log_common_customers=np.log1p(shared),degree_ratio=np.log((len(sm)+.5)/(np.mean([len(ss) for ss in sets])+.5)),supported_neighbor_fraction=float(np.mean(np.array(common)>0)),weighted_affinity=float(np.average(jac,weights=[counts[x] for x in preferred])),edge_strength_x_coverage=counts.get(m,0)/sum(counts.values())*coverage)
            for op,v in values.items():out[f'pn2_{days}d_{op}']=v
    return out
