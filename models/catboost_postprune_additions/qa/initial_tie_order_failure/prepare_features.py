"""Restore only31 eligible inputs;strict original formulas and exact old NPY hashes."""
from pathlib import Path
import json,hashlib,gc,warnings,os
import numpy as np
import pandas as pd
import selected_builders as b
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for q in iter(lambda:f.read(1024*1024),b''):h.update(q)
 return h.hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def toy_qa():
 rng=np.random.default_rng(7406);n=48;toy=pd.DataFrame(dict(ID=np.arange(n),unix_time=np.resize([0,0,1,1800,3600,86400,86400,604800,604801,2592000,2592001,3000000],n),customer_key=np.repeat(np.arange(4),12),amt=rng.uniform(1,300,n),merchant=np.resize(['a','b','a','c'],n),category=np.resize(['x','y','z'],n),hour=np.arange(n)%24,weekday=np.arange(n)%7,lat=35.,long=-85.,merch_lat=rng.normal(35,.2,n),merch_long=rng.normal(-85,.2,n)));toy=toy.sort_values(['unix_time','ID'],kind='stable').reset_index(drop=True)
 checks=[]
 for family,fun,original,frame in [('nf',b.nf_selected,b.nf.build,toy[b.nf.FIELDS]),('n2',b.n2_selected,b.n2.build,toy[b.n2.FIELDS]),('sq',b.sq_selected,b.sq.build,toy[b.sq.FIELDS])]:
  z=fun(frame);ref=original(frame);np.testing.assert_allclose(z,ref[z.columns],rtol=0,atol=0,equal_nan=True)
  shuffled=frame.sort_values(['unix_time','ID'],ascending=[True,False],kind='stable').reset_index(drop=True);a=fun(shuffled).assign(ID=shuffled.ID).set_index('ID').sort_index();np.testing.assert_allclose(a,z.assign(ID=frame.ID).set_index('ID').sort_index(),rtol=0,atol=0,equal_nan=True)
  try:fun(frame.assign(is_fraud=0))
  except (AssertionError,ValueError):pass
  else:raise AssertionError('label accepted')
  checks.append(family)
 pbtoy=pd.DataFrame(dict(ID=np.arange(n),unix_time=toy.unix_time,band=np.arange(n)%4))
 for peer in b.pb.PEERS:pbtoy[peer]=np.resize(['a','b','a','c'],n)
 for target in b.pb.TARGETS:pbtoy[target]=rng.normal(size=n)
 pbtoy.loc[::7,b.pb.TARGETS]=np.nan;z=b.pb_selected(pbtoy[b.pb.FIELDS]);np.testing.assert_allclose(z,b.pb.build(pbtoy[b.pb.FIELDS])[z.columns],rtol=0,atol=0,equal_nan=True)
 bctoy=toy[['ID','unix_time','customer_key','category','merchant','hour']].copy();bctoy['gap_seconds']=np.arange(n)+1;bctoy['count_24h']=np.arange(n)
 for signal in b.bc.SIGNALS:bctoy[signal]=rng.normal(size=n)
 bctoy.loc[::13,b.bc.SIGNALS]=np.nan;bctoy=bctoy[b.bc.FIELDS];z=b.bc_selected(bctoy);ref=pd.concat([b.bc.build(bctoy,1),b.bc.build(bctoy,2)],axis=1);np.testing.assert_allclose(z,ref[z.columns],rtol=0,atol=0,equal_nan=True)
 for fun,frame in [(b.pb_selected,pbtoy[b.pb.FIELDS]),(b.bc_selected,bctoy)]:
  a=fun(frame.sort_values(['unix_time','ID'],ascending=[True,False],kind='stable').reset_index(drop=True)).assign(ID=frame.sort_values(['unix_time','ID'],ascending=[True,False],kind='stable').ID.to_numpy()).set_index('ID').sort_index();z=fun(frame).assign(ID=frame.ID).set_index('ID').sort_index();np.testing.assert_allclose(a,z,rtol=0,atol=0,equal_nan=True)
  try:fun(frame.assign(is_fraud=0))
  except (ValueError,AssertionError):pass
  else:raise AssertionError('label accepted')
 write(HERE/'qa/toy.json',dict(all_passed=True,selected_vs_original_exact=True,rows=n,same_second_reordering=True,label_rejection=True,families=['nf','n2','sq','pb','bc']))

def frames(raw,columns):
 nf=raw[b.nf.FIELDS].copy();pb=raw[['ID','unix_time']].copy();pb['band']=(raw.hour.astype(int)//6).astype('int8');birth=pd.to_datetime(raw.dob,format='%Y-%m-%d');age=(pd.to_datetime(raw.unix_time,unit='s')-birth).dt.total_seconds().to_numpy()/(365.2425*86400);age=np.where((age>=0)&(age<=120),age,np.nan);ageband=pd.Series(pd.cut(age,[-1,25,40,55,70,np.inf],right=False)).astype('string').fillna('__MISSING__');pb['demographic']=(ageband+'|'+raw.gender.astype('string').fillna('__MISSING__').reset_index(drop=True)).to_numpy();pb['occupation']=raw.job.astype('string').fillna('__MISSING__').to_numpy();pb['region']=raw.state.astype('string').fillna('__MISSING__').to_numpy();pb['population']=pd.Series(pd.cut(raw.city_pop.to_numpy(dtype='float64'),[-1,2500,50000,250000,np.inf],right=False)).astype('string').fillna('__MISSING__').to_numpy()
 def col(name):return np.load(columns[name]['path'],mmap_mode='r')[:len(raw)]
 pb['personal_amount_logratio']=np.log1p(raw.amt.to_numpy(dtype='float64'))-np.log1p(col('past_mean_amt').astype('float64'));pb['short_amount_regime']=col('nf_last5_mean_regime').astype('float64');pb['category_diversity5']=col('nf_seq_last5_category_diversity').astype('float64');pb['recent_cadence_scale']=col('gap_recent_activity_scale').astype('float64');pb['home_logdistance']=np.log1p(col('home_merchant_km').astype('float64'))
 bc=raw[['ID','unix_time','customer_key','category','merchant','hour']].copy()
 for name in b.bc.SIGNALS+['gap_seconds','count_24h']:bc[name]=col(name)
 return {'nf':nf,'n2':nf,'sq':raw[b.sq.FIELDS].copy(),'pb':pb[b.pb.FIELDS],'bc':bc[b.bc.FIELDS]}

def main():
 for q in [HERE/'qa',HERE/'columns']:q.mkdir(exist_ok=True,parents=True)
 if (HERE/'feature_manifest.json').exists():
  fm=read(HERE/'feature_manifest.json')
  for name,h in fm['hashes'].items():assert sha(ROOT/name)==h,name
  assert read(HERE/'qa/features.json')['all_passed'];return
 with warnings.catch_warnings():warnings.simplefilter('ignore');toy_qa()
 print('SELECTED17_TOY_EXACT_CAUSAL_QA_PASSED',flush=True)
 lock=read(HERE/'candidate_lock.json');pool=read(HERE/'candidate_pool.json')
 for path,h in pool['source_hashes'].items():assert sha(ROOT/path)==h,path
 can=read(ROOT/'configs/current30_inputs.json');old=read(ROOT/'models/catboost40_backward/protocol.json');columns=dict(old['columns']);columns.update({c:v['source'] for c,v in can['columns'].items()});columns={c:dict(v) for c,v in columns.items()}
 fields=['ID','unix_time','amt','category','merchant','first','last','street','zip','dob','lat','long','merch_lat','merch_long','gender','job','state','city_pop','is_fraud'];raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=fields,dtype={'ID':'int32','is_fraud':'int8','zip':'string','dob':'string',**{c:'category' for c in ['category','merchant','first','last','street','gender','job','state']}});raw=raw.sort_values(['unix_time','ID'],kind='stable').reset_index(drop=True);np.testing.assert_array_equal(raw.ID,np.load(ROOT/'models/block_feature_selection/columns/ID.npy'));np.testing.assert_array_equal(raw.is_fraud,np.load(ROOT/'models/block_feature_selection/columns/y.npy'));birth=pd.to_datetime(raw.dob,format='%Y-%m-%d');raw['zip']=raw.zip.str.zfill(5);identity=raw[['first','last','street','zip']].astype('string');identity['dob_iso']=birth.dt.strftime('%Y-%m-%d');raw['customer_key']=pd.util.hash_pandas_object(identity,index=False).to_numpy(dtype='uint64');ts=pd.to_datetime(raw.unix_time,unit='s');raw['hour']=ts.dt.hour.astype(str);raw['weekday']=ts.dt.dayofweek.astype(str);assert raw.customer_key.nunique()==1099;ff=frames(raw,columns)
 funcs={'nf':b.nf_selected,'n2':b.n2_selected,'sq':b.sq_selected,'pb':b.pb_selected,'bc':b.bc_selected};expected={};original_fms=[ROOT/'models/xgb_overnight_features/feature_manifest.json',ROOT/'models/xgb_overnight_features/batch2/feature_manifest.json',ROOT/'models/xgb_peer_behavior/feature_manifest.json',ROOT/'models/xgb_sequence_screened/feature_manifest.json',ROOT/'models/xgb29_behavior_campaign/batch1/feature_manifest.json',ROOT/'models/xgb29_behavior_campaign/batch2/feature_manifest.json']
 for source in original_fms:
  for key,h in read(source)['hashes'].items():
   if key.endswith('.npy'):expected[key.replace('\\','/').split('/')[-1].removesuffix('.npy')]=h
 weak={x['feature'] for x in pool['historical_low_gain_features']};ties=np.flatnonzero(raw.duplicated(['customer_key','unix_time'],False));points=np.unique(np.r_[0,1,np.random.default_rng(7406).choice(len(raw),5,False),ties[:4],len(raw)-1]);cuts=[int(np.searchsorted(raw.unix_time.to_numpy(),int(np.datetime64(date,'s').astype('int64')),'left')) for date in ['2025-03-01','2025-06-01']];records=[]
 for family,fun in funcs.items():
  done=HERE/'qa'/f'family_{family}.json'
  if done.exists():
   record=read(done);assert record['all_passed']
   for c,h in record['hashes'].items():assert sha(HERE/'columns'/f'{c}.npy')==h
   records.append(record);continue
  data=ff[family];out=fun(data);assert set(out)<=weak and not np.isinf(out.to_numpy()).any();print('FAMILY_BUILD_DONE',family,len(out.columns),flush=True)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   for i in points:
    if family=='nf':ref=b.nf.literal(data,int(i))
    elif family=='n2':ref=b.n2.literal(data,int(i))
    elif family=='sq':ref=b.sq.literal(data,int(i))
    elif family=='pb':ref=b.pb.literal(data,int(i))
    else:ref={**b.bc.literal(data,int(i),1),**b.bc.literal(data,int(i),2)}
    for c in out:np.testing.assert_allclose(out.loc[i,c],ref[c],rtol=3e-5 if family=='bc' else 1e-7,atol=3e-5 if family=='bc' else 1e-6,equal_nan=True,err_msg=f'{family} {i} {c}')
  for cut in cuts:
   prefix=fun(data.iloc[:cut]);np.testing.assert_allclose(prefix.to_numpy(),out.iloc[:cut].to_numpy(),rtol=0,atol=0,equal_nan=True);del prefix;gc.collect()
  hashes={}
  for c in out:
   target=HERE/'columns'/f'{c}.npy';np.save(target,out[c].to_numpy(dtype='float32'),allow_pickle=False);actual=sha(target);assert actual==expected[c],(c,actual,expected[c]);hashes[c]=actual
  record=dict(all_passed=True,family=family,hashes=hashes,historical_NPY_exact=True,real_reference_IDs=raw.ID.iloc[points].astype(int).tolist(),mature_prefix_rows=cuts);write(done,record);records.append(record);del out;gc.collect();print('FAMILY_INDEPENDENT_HASH_QA_PASSED',family,flush=True)
 allrestored={c:h for r in records for c,h in r['hashes'].items()};assert set(allrestored)==weak and len(weak)==17
 for c in weak:columns[c]=dict(path=str(HERE/'columns'/f'{c}.npy'),dtype='float32',categorical=False)
 needed=list(dict.fromkeys(lock['baseline']['features']+lock['candidates']));columns={c:columns[c] for c in needed};hashes={str(Path(v['path']).relative_to(ROOT)):sha(Path(v['path'])) for v in columns.values()};sources=[Path(__file__),HERE/'selected_builders.py',HERE/'candidate_pool.json',HERE/'candidate_lock.json',ROOT/'fraudTrain.csv',*original_fms,*[ROOT/p for p in pool['source_hashes']]]
 write(HERE/'feature_manifest.json',dict(columns=columns,hashes=hashes,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}));write(HERE/'qa/features.json',dict(all_passed=True,candidates=len(lock['candidates']),restored_weak_features=17,all_historical_NPY_exact=True,selected_only_outputs_stored=True,real_points=len(points),mature_prefix_rows=cuts,toy_same_second_label_qa=True,no_test=True));print('ALL31_INPUTS_READY;17RESTORED_ORIGINAL_HASH_QA_PASSED',flush=True)
if __name__=='__main__':main()
