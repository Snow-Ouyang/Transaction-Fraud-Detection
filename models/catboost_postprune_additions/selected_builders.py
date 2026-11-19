"""Selected outputs only,using frozen original primitives/formulas;strict earlier-second histories."""
from pathlib import Path
import importlib.util,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
nf=load('postprune_original_nf','models/xgb_overnight_features/features.py')
n2=load('postprune_original_n2','models/xgb_overnight_features/batch2/features.py')
pb=load('postprune_original_pb','models/xgb_peer_behavior/features.py')
sq=load('postprune_original_sq','models/xgb_sequence_screened/features.py')
bc=load('postprune_original_bc','models/xgb29_behavior_campaign/features.py')
NF_NAMES=['nf_global_merchant_band_rate7_vs23','nf_last20_max_ratio','nf_last20_mean_logratio','nf_person_cat_band_logcount7','nf_person_cell_shrunk_z','nf_person_merchant_logcount','nf_person_weekday_logcount7','nf_window_30d_sum_daily_relative','nf_window_3d_mean_logratio','nf_window_6h_mean_logratio']
def nf_selected(frame):
 d=nf.enrich(frame);amt=d.amt.to_numpy(dtype='float64');personal,gap,tenure=nf.grouped(d,['customer_key']);pn,ps,pm,pstd=personal();cn7,_,_,_=personal(7*86400);daily=np.maximum(tenure/86400,1.);out={}
 for label in ['person_cat_band','person_cell','person_merchant','person_weekday']:
  stats,recency,_=nf.grouped(d,nf.CONTEXTS[label]);count,total,mean,std=stats();count7,total7,mean7,std7=stats(7*86400);shrunk=(total+5*pm)/(count+5);second=count*(std*std+mean*mean);second=np.nan_to_num(second,nan=0.);shrunkstd=np.sqrt(np.maximum(0,(second+5*(pstd*pstd+pm*pm))/(count+5)-shrunk*shrunk));values=[np.log1p(count),np.log1p(amt)-np.log1p(shrunk),(amt-shrunk)/(shrunkstd+1),np.log1p(recency),np.log1p(count7),(count7+.5)/(cn7+1),np.log1p(amt)-np.log1p((total7+5*pm)/(count7+5))]
  for metric,v in zip(nf.CONTEXT_METRICS,values):
   key=f'nf_{label}_{metric}'
   if key in NF_NAMES:out[key]=v
 for label in ['30d','3d','6h']:
  count,total,mean,std=personal(nf.WINDOWS[label]);values=[np.log1p(count),np.log1p(amt)-np.log1p(mean),(amt-mean)/(std+1),std/(pstd+1),total/(ps/daily+1),(count+.5)/((pn/daily)*(nf.WINDOWS[label]/86400)+.5),np.log1p(mean)-np.log1p(pm)]
  for metric,v in zip(nf.WINDOW_METRICS,values):
   key=f'nf_window_{label}_{metric}'
   if key in NF_NAMES:out[key]=v
 stats,_,_=nf.grouped(d,nf.GLOBAL['merchant_band']);n7,_,_,_=stats(7*86400);n30,_,_,_=stats(30*86400);out['nf_global_merchant_band_rate7_vs23']=np.log((n7+.5)/((n30-n7)*7/23+.5))
 t=d.unix_time.to_numpy();out['nf_last20_max_ratio']=np.full(len(d),np.nan);out['nf_last20_mean_logratio']=np.full(len(d),np.nan)
 for ix in d.groupby('customer_key',sort=False,observed=True).indices.values():
  tt=t[ix];a=amt[ix];hi=np.searchsorted(tt,tt,'left');lo=np.maximum(0,hi-20);count=hi-lo;cs=np.r_[0.,np.cumsum(a)];mean=np.divide(cs[hi]-cs[lo],count,out=np.full(len(ix),np.nan),where=count>0);mx=pd.Series(a).rolling(20,min_periods=1).max().to_numpy()[np.maximum(hi-1,0)];mx=np.where(count>0,mx,np.nan);out['nf_last20_max_ratio'][ix]=a/(mx+1);out['nf_last20_mean_logratio'][ix]=np.log1p(a)-np.log1p(mean)
 assert set(out)==set(NF_NAMES);return pd.DataFrame(out)
def n2_selected(frame):
 d=n2.base.enrich(frame);a=d.amt.to_numpy(dtype='float64');personal,_,_=n2.base.grouped(d,['customer_key']);_,_,pm,ps=personal();stats,_,_=n2.base.grouped(d,n2.CONTEXTS['person_merchant_weekend']);count,total,mean,std=stats();sm=(total+5*pm)/(count+5);sec=np.nan_to_num(count*(std*std+mean*mean),nan=0.);sd=np.sqrt(np.maximum(0,(sec+5*(ps*ps+pm*pm))/(count+5)-sm*sm));out={'n2_person_merchant_weekend_shrunk_z':(a-sm)/(sd+1),'n2_sequence_merchant_repeat_run':np.full(len(d),np.nan)};times=d.unix_time.to_numpy();mer=d.merchant.to_numpy()
 for ix in d.groupby('customer_key',observed=True,sort=False).indices.values():
  tt=times[ix];mm=mer[ix];starts=np.r_[0,np.flatnonzero(tt[1:]!=tt[:-1])+1];ends=np.r_[starts[1:],len(ix)];last=None;run=0
  for j,(s,e) in enumerate(zip(starts,ends)):
   current=set(mm[s:e])
   if j:out['n2_sequence_merchant_repeat_run'][ix[s:e]]=[run if len(last)==1 and v in last else 0 for v in mm[s:e]]
   run=run+1 if last==current and len(current)==1 else 1;last=current
 return pd.DataFrame(out)
def sq_selected(frame):
 assert set(frame)==set(sq.FIELDS);d=frame.reset_index(drop=True);out=np.full(len(d),np.nan);t=d.unix_time.to_numpy();cats=d.category.to_numpy()
 for ix in d.groupby('customer_key',sort=False,observed=True).indices.values():
  tt=t[ix];cc=cats[ix];starts=np.r_[0,np.flatnonzero(tt[1:]!=tt[:-1])+1];ends=np.r_[starts[1:],len(ix)]
  for s,e in zip(starts,ends):
   if s:out[ix[s:e]]=sq.js(cc[max(0,s-5):s],cc[max(0,s-25):max(0,s-5)])
 return pd.DataFrame({'sq_category_js5_vs20':out})
def pb_selected(frame):
 assert set(frame)==set(pb.FIELDS);d=frame.reset_index(drop=True);out={}
 for peer,target,metric in [('demographic','category_diversity5','z'),('occupation','short_amount_regime','delta')]:
  value=d[target].to_numpy(dtype='float64');gn,gs,gq=pb.moments(d,['band'],value);gm=np.divide(gs,gn,out=np.full(len(d),np.nan),where=gn>0);gsecond=np.divide(gq,gn,out=np.full(len(d),np.nan),where=gn>0);n,s,q=pb.moments(d,[peer,'band'],value);mean=(s+pb.ALPHA*gm)/(n+pb.ALPHA);second=(q+pb.ALPHA*gsecond)/(n+pb.ALPHA);std=np.sqrt(np.maximum(0,second-mean*mean));delta=value-mean;out[f'pb_{peer}_{target}_{metric}']=delta/(std+.1) if metric=='z' else delta
 return pd.DataFrame(out)
def bc_selected(frame):
 assert set(frame)==set(bc.FIELDS);d=frame.reset_index(drop=True);assert d.unix_time.is_monotonic_increasing;out={c:np.full(len(d),np.nan) for c in ['bc1_peer__rel_category_1d_z10','bc2_personal_night_share_stress_current_x5']};t=d.unix_time.to_numpy();peer=d['peer__rel_category_1d'].to_numpy(dtype='float64');night=d['personal_night_share'].to_numpy(dtype='float64')
 for ix in d.groupby('customer_key',sort=False).indices.values():
  hi=np.searchsorted(t[ix],t[ix],'left');v=peer[ix];out['bc1_peer__rel_category_1d_z10'][ix]=bc._z(v,hi,10);v=night[ix];z=bc._z(v,hi);stress=np.where(np.isfinite(z),(z>1.5).astype(float),np.nan);out['bc2_personal_night_share_stress_current_x5'][ix]=np.tanh(z/3)*bc._hist(stress,hi,5,minimum=3)
 return pd.DataFrame(out).replace([np.inf,-np.inf],np.nan)


def canonical_order(fun):
 def ordered(frame):
  rows=frame.reset_index(drop=True);d=rows.sort_values(['unix_time','ID'],kind='stable').reset_index(drop=True);out=fun(d);out.index=d.ID.to_numpy();return out.loc[rows.ID.to_numpy()].reset_index(drop=True)
 return ordered
# Historical input contract is time/ID canonical ordering. Sorting only tie IDs
# keeps original full-training arrays unchanged and makes reorder QA deterministic.
nf_selected=canonical_order(nf_selected)
n2_selected=canonical_order(n2_selected)
sq_selected=canonical_order(sq_selected)
pb_selected=canonical_order(pb_selected)
bc_selected=canonical_order(bc_selected)
