from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
read=lambda p:json.loads(p.read_text(encoding='utf-8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def peer_state(d):
 assert set(d.columns)=={'ID','unix_time','state'},'Label-free fields only';t=d.unix_time.to_numpy();assert np.all(np.diff(t)>=0);total=np.arange(len(t))-np.searchsorted(t,t-86400,'left');counts=np.zeros(len(t))
 for ix in d.groupby('state',sort=False).indices.values():
  tt=t[ix];counts[ix]=np.arange(len(ix))-np.searchsorted(tt,tt-86400,'left')
 return (counts+.5)/(total+1)
def main():
 for q in [HERE/'qa',HERE/'columns']:q.mkdir(parents=True,exist_ok=True)
 old=read(ROOT/'models/correlation_joint_prune/protocol.json');current=read(ROOT/'configs/current30_inputs.json');cb=read(ROOT/'models/catboost40_revisit/feature_manifest.json');hashes=read(ROOT/'models/block_feature_selection/manifest.json')['hashes'];candidates=old['removed']['xgboost'];assert len(candidates)==7 and not set(candidates)&set(current['features'])
 raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','unix_time','state']);raw=raw.sort_values(['unix_time','ID'],kind='stable').reset_index(drop=True);np.testing.assert_array_equal(raw.ID,np.load(ROOT/'models/block_feature_selection/columns/ID.npy'));peer=peer_state(raw)
 ties=np.flatnonzero(raw.unix_time.duplicated(False));spots=np.unique(np.r_[0,1,np.random.default_rng(7406).choice(len(raw),10,False),ties[:4],len(raw)-1])
 for i in spots:
  h=raw.iloc[:i];h=h.loc[h.unix_time.ge(raw.unix_time.iloc[i]-86400)];expected=(int(h.state.eq(raw.state.iloc[i]).sum())+.5)/(len(h)+1);assert peer[i]==expected
 np.testing.assert_array_equal(peer_state(raw.iloc[:5000]),peer[:5000])
 try:peer_state(raw.iloc[:2].assign(is_fraud=0))
 except AssertionError:pass
 else:raise AssertionError('label accepted')
 amt=np.load(current['columns']['amt']['path'],mmap_mode='r');mu=np.load(cb['columns']['past_mean_amt']['path'],mmap_mode='r');values={'peer__rel_state_1d':peer,'amount_excess_personal':amt-mu};columns={};audit=[]
 for c in candidates:
  meta=old['columns'][c]
  if c in values:q=HERE/'columns'/f'{c}.npy';np.save(q,np.asarray(values[c],dtype=meta['dtype']),allow_pickle=False);rec=dict(meta,path=str(q))
  else:rec=cb['columns'][c];q=Path(rec['path'])
  expected=hashes[Path(meta['path']).relative_to(ROOT).as_posix()];assert sha(q)==expected,c;columns[c]=rec;audit.append(dict(feature=c,sha256=expected,rebuilt=c in values,path=str(q.relative_to(ROOT)),reason=old['removal_rationale'][c]))
 out=dict(candidates=candidates,columns=columns,records=audit,hashes={str(Path(v['path']).relative_to(ROOT)):sha(Path(v['path'])) for v in columns.values()},no_test=True)
 (HERE/'candidate_sources.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');(HERE/'qa/feature_preflight.json').write_text(json.dumps(dict(all_passed=True,candidates=7,reconstructed=2,shared_existing=5,original_NPY_hash_exact=True,peer_real_reference_points=len(spots),peer_prefix_rows=5000,label_rejected=True,peer_preserves_original_rowwise_same_second_semantics=True,no_test=True),indent=2)+'\n',encoding='utf-8');print('SEVEN_HISTORICAL_ADD_BACK_COLUMNS_EXACT_AND_QA_PASSED')
if __name__=='__main__':main()
