from pathlib import Path
import json,hashlib,gc
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')
def main():
 for q in [HERE/'columns',HERE/'qa']:q.mkdir(exist_ok=True,parents=True)
 plan=read(HERE/'plan.json');lock={'new_teammate_candidates':[dict(feature=r['peer_name'],spec=dict(original_feature=r['feature']),column=r['meta']) for r in plan['records']]};source=ROOT/'models/teammate_comparison/source/fraud_detection_final.ipynb';nb=read(source);code=''.join(nb['cells'][7]['source']);ns={'np':np,'pd':pd};exec(compile(code,str(source)+':cell7','exec'),ns)
 fields=['ID','unix_time','amt','category','merchant','first','last','dob','street','state','job','lat','long','merch_lat','merch_long']
 raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=fields);raw['dob']=pd.to_datetime(raw.dob,format='%Y-%m-%d');raw['card']=raw['first']+'|'+raw['last']+'|'+raw.dob.dt.strftime('%Y%m%d')+'|'+raw.street;raw['ts']=pd.to_datetime(raw.unix_time,unit='s');raw['row_order']=np.arange(len(raw));raw=raw.sort_values(['unix_time','row_order'],kind='stable').reset_index(drop=True)
 np.testing.assert_array_equal(raw.ID,np.load(ROOT/'models/block_feature_selection/columns/ID.npy'))
 def build(x):
  assert set(x)==set(fields+['card','ts','row_order'])
  return ns['extra_features'](ns['build_features'](x))
 try:build(raw.iloc[:3].assign(is_fraud=0))
 except AssertionError:pass
 else:raise AssertionError('label accepted')
 full=build(raw);print('ORIGINAL_PEER_TRAIN_ONLY_BUILD_COMPLETE',flush=True)
 # Canonical row-order prefix causality; same-second rows keep original row semantics.
 for cutoff in [5000,int(np.searchsorted(raw.unix_time,pd.Timestamp('2025-03-01').timestamp()))]:
  small=build(raw.iloc[:cutoff].copy())
  for c in lock['new_teammate_candidates']:
   name=c['spec']['original_feature']
   if c['column']['categorical']:
    np.testing.assert_array_equal(small[name].to_numpy(),full[name].to_numpy()[:cutoff]);continue
   np.testing.assert_allclose(small[name].to_numpy(),full[name].to_numpy()[:cutoff],rtol=0,atol=1e-12,equal_nan=True)
  print('PREFIX_EXACT',cutoff,flush=True)
 # Independent row-history and population-count references on real rows including ties.
 ties=np.flatnonzero(raw.unix_time.duplicated(False));spots=np.unique(np.r_[0,1,5000,len(raw)-1,ties[:4],np.random.default_rng(7406).choice(len(raw),6,replace=False)])
 for i in spots:
  row=full.iloc[i];past=full.iloc[:i];own=past.loc[past.card.eq(row.card)];assert np.isclose(row.log_amt,np.log1p(row.amt))
  for dim in ns['REL_DIMS']:
   for days,tag in [(1,'1d'),(7,'7d')]:
    w=past.loc[past.unix_time.ge(row.unix_time-days*86400)];cnt=w[dim].eq(row[dim]).sum();assert np.isclose(row[f'rel_{dim}_{tag}'],(cnt+.5)/(len(w)+1));assert np.isclose(row[f'lcnt_{dim}_{tag}'],np.log1p(cnt))
  if len(own):assert np.isclose(row.mean_amt_prior,own.amt.mean(),rtol=1e-10);assert np.isclose(row.card_max_prior,own.amt.max())
 columns={};existing={r['peer_name']:r['existing_path'] for r in plan['records']};historical=read(ROOT/'models/block_feature_selection/manifest.json')['hashes'];records=[]
 for c in lock['new_teammate_candidates']:
  name=c['feature'];meta=c['column'];original=c['spec']['original_feature'];values=full[original].to_numpy()
  if meta['categorical']:values=pd.Series(values).astype(str).to_numpy(dtype=str)
  path=Path(existing[name]) if existing[name] else HERE/'columns'/f'{name}.npy';
  if not existing[name]:np.save(path,values,allow_pickle=False)
  else:np.testing.assert_array_equal(values,np.load(path,mmap_mode='r'))
  expected=historical['models/block_feature_selection/columns/'+Path(meta['path']).name];assert sha(path)==expected,(name,sha(path),expected);columns[original]=dict(meta,path=str(path));records.append(dict(feature=original,sha256=sha(path),original_hash_exact=True,reused=bool(existing[name])))
 write(HERE/'feature_manifest.json',dict(columns=columns,records=records,source_notebook_sha256=sha(source),builder_sha256=sha(Path(__file__)),raw_sha256=sha(ROOT/'fraudTrain.csv')));write(HERE/'qa/features.json',dict(all_passed=True,restored=len(records),historical_NPY_exact=True,independent_points=spots.tolist(),prefix_exact=True,label_rejected=True,original_same_second_row_semantics=True,no_test=True));print('ALL50_ORIGINAL_HASH_AND_CAUSAL_QA_PASSED',flush=True)
if __name__=='__main__':main()
