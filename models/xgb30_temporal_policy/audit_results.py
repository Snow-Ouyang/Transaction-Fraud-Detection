"""Independent acceptance: direct masks, sample weights, decision costs, curve replay. No fitting."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=read(HERE/'protocol.json');r=read(HERE/'results.json');base=p['baseline'];assert len(r)==8 and read(HERE/'qa/completion.json')['all_passed']
 meta=ROOT/'models/block_feature_selection/columns';ids=np.load(meta/'ID.npy');y=np.load(meta/'y.npy');fold=np.load(meta/'fold.npy');t=np.load(HERE/'unix_time.npy');dt=pd.to_datetime(t,unit='s');month=(dt.year-2024)*12+dt.month-1;assert np.array_equal(month//3,fold)
 for path,h in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==h,path
 assert len(p['jobs'])==9
 for j in p['jobs']:
  k=j['k'];fit=fold<k;score=fold==k
  if j['policy']=='recent6':fit=fit&(month>=max(0,3*k-6))
  if j['policy']=='recent12':fit=fit&(month>=max(0,3*k-12))
  rec=read(HERE/'runs'/j['run_id']/'result.json');assert fit.sum()==rec['fit_n'];assert sha_bytes(ids[fit])==rec['fit_ID_sha256'];assert t[fit].max()<t[score].min()
  if j['policy']=='decay6':
   cutoff=(pd.Timestamp('2024-01-01')+pd.DateOffset(months=3*k)).timestamp();raw=2.**(-((cutoff-t[fit])/86400.)/182.625);w=raw/raw.mean();assert np.isclose(w.mean(),1);assert np.allclose(w,np.exp2(-((cutoff-t[fit])/86400.)/182.625)/raw.mean(),rtol=1e-14);replayed=np.exp2(-((cutoff-t[fit])/86400.)/182.625);replayed=replayed/replayed.mean();assert np.allclose(w,replayed,rtol=1e-14);assert sha_bytes(replayed)==rec['weight_sha256']
  folder=HERE/'runs'/j['run_id']
  for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json','native_sha256')]:assert sha(folder/name)==rec[key]
 def load(policy,k):
  folder=Path(p['aliases'][f'{policy}_{k}']);a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],ids[fold==k]);return a['score']
 def cost(yy,dec):
  tp=int(np.sum((yy==1)&dec));fn=int(np.sum((yy==1)&~dec));fp=int(np.sum((yy==0)&dec));return 50*tp-100*fn-5*fp,tp,fp,fn
 for policy in p['policies']:
  for k in [3,4,5]:
   cal=np.concatenate([load(policy,j) for j in range(1,k)]);cy=y[(fold>=1)&(fold<k)];curve=np.load(HERE/'curves'/f'{policy}_outer{k}.npz');order=np.argsort(-cal,kind='stable');sy=cy[order];cum=np.r_[0,np.cumsum(np.where(sy==1,150,-5))];np.testing.assert_array_equal(curve['utility'],-100*int(cy.sum())+cum[curve['counts']]);assert np.all(np.diff(curve['threshold'])<0)
   for rule in p['threshold_rules']:
    row=next(x for x in r if x['training']==policy and x['threshold_rule']==rule);f=next(x for x in row['folds'] if x['outer_block']==k);choice=f['threshold_choice'];u=cost(cy,cal>=choice['threshold'])[0];assert u==choice['threshold_window_utility'];assert u>=int(curve['utility'].max())-(150 if rule=='plateau150' else 0)
    val=cost(y[fold==k],load(policy,k)>=choice['threshold']);assert val==(f['metrics']['utility'],f['metrics']['TP'],f['metrics']['FP'],f['metrics']['FN'])
 for row in r:
  assert row['pooled']['utility']==sum(x['metrics']['utility'] for x in row['folds']);assert row['gain']==row['pooled']['utility']-260755
 assert next(x for x in r if x['training']=='all' and x['threshold_rule']=='exact')['pooled']==base['pooled']
 out=dict(all_passed=True,unique_new_fits=9,comparisons_recomputed=8,calibration_curves_all_group_costs_verified=12,independent_calendar_masks_and_decay_weights=True,probability_ID_source_hashes=True,no_training=True,no_official_test=True,audit_source_sha256=sha(Path(__file__)))
 (HERE/'qa/post_run_audit.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print('INDEPENDENT_TEMPORAL_POLICY_AUDIT_PASSED')
def sha_bytes(a):return hashlib.sha256(a.tobytes()).hexdigest()
if __name__=='__main__':main()
