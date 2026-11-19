"""Rebuild only absent CB40 columns in a new directory; match original NPY hashes."""
from pathlib import Path
import importlib.util,sys,json,hashlib,gc
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def main():
 for p in [HERE/'columns',HERE/'qa']:p.mkdir(exist_ok=True,parents=True)
 plan=read(HERE/'plan.json');orig=read(ROOT/'models/block_positive_iteration3/protocol.json');canonical=read(ROOT/'configs/current30_inputs.json');oldhash=read(ROOT/'models/block_feature_selection/manifest.json')['hashes'];needed=plan['missing_columns_to_rebuild']
 fields=['ID','unix_time','amt','category','merchant','first','last','street','zip','dob','state','job','lat','long','merch_lat','merch_long','is_fraud']
 raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=fields,dtype={'ID':'int32','is_fraud':'int8','zip':'string','dob':'string',**{k:'category' for k in ['first','last','street','category','merchant','state','job']}});raw=raw.sort_values(['unix_time','ID'],kind='stable').reset_index(drop=True);ids=np.load(ROOT/'models/block_feature_selection/columns/ID.npy');np.testing.assert_array_equal(raw.ID,ids);np.testing.assert_array_equal(raw.is_fraud,np.load(ROOT/'models/block_feature_selection/columns/y.npy'))
 birth=pd.to_datetime(raw.dob,format='%Y-%m-%d');raw['zip']=raw.zip.str.zfill(5);identity=raw[['first','last','street','zip']].astype('string');identity['dob_iso']=birth.dt.strftime('%Y-%m-%d');raw['customer_key']=pd.util.hash_pandas_object(identity,index=False).to_numpy(dtype='uint64');raw['hour']=pd.to_datetime(raw.unix_time,unit='s').dt.hour.astype(str);assert raw.customer_key.nunique()==1099
 h=module('cb40_rebuild_history',ROOT/'models/catboost_progression/features.py');b=module('cb40_rebuild_behavior',ROOT/'models/behavior_context/features.py');f=module('cb40_rebuild_row_features',ROOT/'models/selected_feature_engineering/feature_definitions.py');n=module('cb40_rebuild_new_context',ROOT/'models/new_context/features.py')
 hist=h.history_features(raw[['ID','unix_time','amt','merchant','customer_key']]);beh=b.behavior_features(raw[b.FIELDS]);print('HISTORY_AND_BEHAVIOR_BUILT',flush=True)
 vals={c:np.load(canonical['columns'][c]['path'],mmap_mode='r') for c in canonical['features']}
 for c in h.HISTORY_COLUMNS:vals[c]=hist[c].to_numpy()
 for c in b.NEW:vals[c]=beh[c].to_numpy()
 inputs=pd.DataFrame({c:vals[c] for c in f.INPUTS});eng=f.build(inputs)
 for c in f.NEW:vals[c]=eng[c].to_numpy()
 # Original context builder retained unchanged; keep only selected absent columns on disk.
 context=n.build(raw[n.INPUTS]);print('ORIGINAL_NEW_CONTEXT_BUILT',flush=True)
 for c in n.ALL:vals[c]=context[c].to_numpy(dtype='float32')
 t=raw.unix_time.to_numpy();start=np.searchsorted(t,t-86400,side='left');total=np.arange(len(t))-start;counts=np.zeros(len(t))
 for ix in raw.groupby('merchant',observed=True,sort=False).indices.values():
  ix=np.sort(ix);tt=t[ix];counts[ix]=np.arange(len(ix))-np.searchsorted(tt,tt-86400,side='left')
 vals['peer__rel_merchant_1d']=(counts+.5)/(total+1);vals['peer__lcnt_merchant_1d']=np.log1p(counts)
 # Recompute independent literal references for every rebuilt column at real/cold/same-second rows.
 ties=np.flatnonzero(raw.duplicated(['customer_key','unix_time'],keep=False));spots=np.unique(np.r_[0,1,np.random.default_rng(7406).choice(len(raw),10,replace=False),ties[:4],len(raw)-1]);checks=[]
 for i in spots:
  r=raw.iloc[i];past=raw.loc[raw.customer_key.eq(r.customer_key)&raw.unix_time.lt(r.unix_time)];same=past.loc[past.category.eq(r.category)];w=past.loc[past.unix_time.ge(r.unix_time-86400)];w1=past.loc[past.unix_time.ge(r.unix_time-3600)];mu=past.amt.mean();muc=(same.amt.sum()+5*mu)/(len(same)+5) if len(past) else np.nan;mu7=past.loc[past.unix_time.ge(r.unix_time-604800),'amt'].mean();mean7=np.log1p(raw.loc[raw.category.eq(r.category)&raw.unix_time.lt(r.unix_time)&raw.unix_time.ge(r.unix_time-604800),'amt']).mean();q=np.log1p(past.amt).to_numpy()
  before=raw.iloc[:i];peer=before.loc[before.unix_time.ge(r.unix_time-86400)];cnt=int(peer.merchant.eq(r.merchant).sum());ref=dict(has_customer_history=int(len(past)>0),new_merchant=int(not past.merchant.eq(r.merchant).any()),distinct_merchants_1h=w1.merchant.nunique(),hour_unusualness=-np.log((int(past.hour.eq(r.hour).sum())+1)/(len(past)+24)),amount_to_shrunk_category_mean=r.amt/muc,amount_excess_category=r.amt-muc,category_mean_to_personal_mean=muc/mu,supported_category_amount_deviation=(r.amt/muc-1)*len(same)/(len(same)+5),global_category_logmean_7d=mean7,personal_max_prior=past.amt.max(),personal_nmerch_24h=w.merchant.nunique(),seconds_same_category=r.unix_time-same.unix_time.max() if len(same) else np.nan,peer__rel_merchant_1d=(cnt+.5)/(len(peer)+1),peer__lcnt_merchant_1d=np.log1p(cnt))
  for c in needed:assert np.isclose(vals[c][i],ref[c],rtol=2e-6,atol=1e-6,equal_nan=True),(i,c,vals[c][i],ref[c])
  checks.append(int(r.ID))
 for fn,data in [(h.history_features,raw[['ID','unix_time','amt','merchant','customer_key']].iloc[:2]),(b.behavior_features,raw[b.FIELDS].iloc[:2]),(f.build,inputs.iloc[:2]),(n.build,raw[n.INPUTS].iloc[:2])]:
  try:fn(data.assign(is_fraud=0))
  except (ValueError,AssertionError):pass
  else:raise AssertionError('label accepted')
 # Build short prefix using exact same frozen functions; full byte hashes below are stronger provenance check.
 prefix=raw.iloc[:5000];ph=h.history_features(prefix[['ID','unix_time','amt','merchant','customer_key']]);pb=b.behavior_features(prefix[b.FIELDS]);pn=n.build(prefix[n.INPUTS]);pv={c:vals[c][:5000] for c in vals}
 for c in h.HISTORY_COLUMNS:pv[c]=ph[c].to_numpy()
 for c in b.NEW:pv[c]=pb[c].to_numpy()
 pe=f.build(pd.DataFrame({c:pv[c] for c in f.INPUTS}))
 for c in f.NEW:pv[c]=pe[c].to_numpy()
 for c in n.ALL:pv[c]=pn[c].to_numpy(dtype='float32')
 for c in needed:
  if not c.startswith('peer__'):np.testing.assert_array_equal(pv[c],np.asarray(vals[c])[:5000])
 columns={};records=[]
 for c in plan['initial_features']+plan['initial_missing_additions']:
  if c in canonical['columns']:rec=canonical['columns'][c];assert sha(Path(rec['path']))==rec['sha256'];columns[c]=dict(orig['columns'].get(c,rec['source']),path=rec['path']);continue
  meta=orig['columns'][c];target=HERE/'columns'/f'{c}.npy';np.save(target,np.asarray(vals[c],dtype=meta['dtype']),allow_pickle=False);actual=sha(target);expected=oldhash[Path(meta['path']).relative_to(ROOT).as_posix()];assert actual==expected,(c,actual,expected);columns[c]=dict(meta,path=str(target));records.append(dict(feature=c,path=str(target.relative_to(ROOT)),sha256=actual,original_deleted_path=meta['path'],exact_historical_NPY_hash=True))
 manifest=dict(columns=columns,records=records,hashes={str(Path(v['path']).relative_to(ROOT)):sha(Path(v['path'])) for v in columns.values()},source_hashes={str(q.relative_to(ROOT)):sha(q) for q in [Path(__file__),ROOT/'fraudTrain.csv',ROOT/'models/catboost_progression/features.py',ROOT/'models/behavior_context/features.py',ROOT/'models/selected_feature_engineering/feature_definitions.py',ROOT/'models/new_context/features.py']})
 (HERE/'feature_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');(HERE/'qa/reconstructed_features.json').write_text(json.dumps(dict(all_passed=True,rows=len(raw),rebuilt_columns=len(records),historical_byte_hashes_exact=True,independent_real_points=checks,same_second_points=int(sum(raw.duplicated(['customer_key','unix_time'],False).iloc[spots])),prefix_rows=5000,label_rejection=True,own_strict_second=True,peer_original_row_order=True,no_test=True),indent=2)+'\n',encoding='utf-8');print('ALL14_RESTORED_COLUMNS_EXACT_OLD_HASH_AND_QA_PASSED',flush=True)
if __name__=='__main__':main()
