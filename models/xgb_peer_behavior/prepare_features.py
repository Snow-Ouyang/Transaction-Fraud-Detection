"""Audit peer-behavior candidates and freeze per-column caches."""
from pathlib import Path
import hashlib,json,warnings,gc
import numpy as np
import pandas as pd
from features import FIELDS,PEERS,TARGETS,catalog,build,literal

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def fingerprint(values):
    a=np.asarray(values,dtype='float32').copy();a[np.isnan(a)]=np.nan;a[a==0]=0
    return hashlib.sha256(a.tobytes()).hexdigest()

def main():
    (HERE/'qa').mkdir(exist_ok=True);(HERE/'columns').mkdir(exist_ok=True)
    if (HERE/'feature_manifest.json').exists():
        for p,h in read(HERE/'feature_manifest.json')['hashes'].items():assert sha(ROOT/p)==h,p
        assert read(HERE/'qa/features.json')['all_passed'];return
    origin=read(ROOT/'models/xgb_overnight_features/protocol.json');columns=origin['columns']
    base=pd.read_pickle(ROOT/'models/selected_feature_engineering/feature_cache.pkl')
    ids=np.load(ROOT/'models/block_feature_selection/columns/ID.npy');np.testing.assert_array_equal(base.ID,ids)
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','gender','job','state','city_pop']).set_index('ID').loc[ids]
    d=base[['ID','unix_time']].copy();d['band']=(base.hour.astype(int)//6).astype('int8')
    age=base.age.to_numpy(dtype='float64');age=np.where((age>=0)&(age<=120),age,np.nan)
    ageband=pd.Series(pd.cut(age,[-1,25,40,55,70,np.inf],right=False)).astype('string').fillna('__MISSING__')
    d['demographic']=(ageband+'|'+raw.gender.astype('string').fillna('__MISSING__').reset_index(drop=True)).to_numpy()
    d['occupation']=raw.job.astype('string').fillna('__MISSING__').to_numpy();d['region']=raw.state.astype('string').fillna('__MISSING__').to_numpy()
    d['population']=pd.Series(pd.cut(raw.city_pop.to_numpy(dtype='float64'),[-1,2500,50000,250000,np.inf],right=False)).astype('string').fillna('__MISSING__').to_numpy()
    d['personal_amount_logratio']=np.log1p(base.amt.to_numpy(dtype='float64'))-np.log1p(base.past_mean_amt.to_numpy(dtype='float64'))
    d['short_amount_regime']=np.load(columns['nf_last5_mean_regime']['path']).astype('float64')
    d['category_diversity5']=np.load(columns['nf_seq_last5_category_diversity']['path']).astype('float64')
    d['recent_cadence_scale']=base.gap_recent_activity_scale.to_numpy(dtype='float64')
    d['home_logdistance']=np.log1p(np.load(columns['home_merchant_km']['path']).astype('float64'))
    d=d[FIELDS];del base,raw;gc.collect()
    n=20;rng=np.random.default_rng(7406)
    toy=pd.DataFrame(dict(ID=np.arange(n),unix_time=[0,0,1,2,100,3600,86400,86400,604800,604801]*2,band=np.arange(n)%3))
    for p in PEERS:toy[p]=np.array(['a','b','a','a']*5)
    for j,t in enumerate(TARGETS):toy[t]=rng.normal(size=n);toy.loc[[0,1,3],t]=np.nan
    toy=toy.sort_values(['unix_time','ID'],kind='stable').reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');z=build(toy)
        for i in range(n):
            for c,v in literal(toy,i).items():np.testing.assert_allclose(z.loc[i,c],v,rtol=1e-8,atol=1e-7,equal_nan=True,err_msg=f'{i} {c}')
    # Different order inside the current second must not alter any row's values.
    shuffled=toy.sort_values(['unix_time','ID'],ascending=[True,False],kind='stable').reset_index(drop=True)
    a=build(shuffled).assign(ID=shuffled.ID).set_index('ID').sort_index();b=z.assign(ID=toy.ID).set_index('ID').sort_index()
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-7,equal_nan=True)
    rejected=False
    try:build(toy.assign(is_fraud=0))
    except AssertionError:rejected=True
    assert rejected
    print('SYNTHETIC_QA_PASSED; BUILD40',flush=True);out=build(d)
    same=d.unix_time.duplicated(False).to_numpy();spots=np.unique(np.r_[0,len(d)-1,rng.choice(len(d),24,replace=False),np.flatnonzero(same)[:6]])
    errors={c:0. for c in out}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i in spots:
            for c,v in literal(d,int(i)).items():
                np.testing.assert_allclose(out.loc[i,c],v,rtol=1e-7,atol=1e-6,equal_nan=True,err_msg=f'{i} {c}')
                if np.isfinite(v):errors[c]=max(errors[c],float(abs(out.loc[i,c]-v)))
    cuts=[]
    for date in ['2024-10-01','2025-04-01','2025-06-01']:
        cutoff=int(np.datetime64(date,'s').astype('int64'));stop=int(np.searchsorted(d.unix_time.to_numpy(),cutoff,side='left'))
        np.testing.assert_allclose(build(d.iloc[:stop]).to_numpy(),out.iloc[:stop].to_numpy(),rtol=0,atol=0,equal_nan=True);cuts.append(stop)
    known={}
    for c,spec in columns.items():
        if not spec.get('categorical',False) and Path(spec['path']).exists():known.setdefault(fingerprint(np.load(spec['path'],mmap_mode='r')),c)
    kept=[];excluded=[];hashes={};defs={s['name']:s for s in catalog()}
    for c in out:
        values=out[c].to_numpy(dtype='float32');key=fingerprint(values)
        if len(np.unique(values[np.isfinite(values)]))<=1:excluded.append(dict(feature=c,reason='constant'));continue
        if key in known:excluded.append(dict(feature=c,reason='exact float32 alias',alias=known[key]));continue
        path=HERE/'columns'/f'{c}.npy';np.save(path,values,allow_pickle=False);known[key]=c
        kept.append(dict(**defs[c],path=str(path),categorical=False,dtype='float32',missing_fraction=float(np.isnan(values).mean())))
        hashes[path.relative_to(ROOT).as_posix()]=sha(path)
    write(HERE/'feature_catalog.json',dict(declared=catalog(),retained=kept,excluded=excluded))
    sourcecols=['nf_last5_mean_regime','nf_seq_last5_category_diversity','home_merchant_km']
    paths=[Path(__file__),HERE/'features.py',ROOT/'fraudTrain.csv',ROOT/'models/selected_feature_engineering/feature_cache.pkl',
           ROOT/'models/xgb_overnight_features/protocol.json',HERE/'feature_catalog.json']+[Path(columns[c]['path']) for c in sourcecols]
    for path in paths:hashes[path.relative_to(ROOT).as_posix()]=sha(path)
    write(HERE/'feature_manifest.json',dict(hashes=hashes))
    write(HERE/'qa/features.json',dict(all_passed=True,rows=len(d),declared=40,retained=len(kept),excluded=excluded,synthetic_rows=20,
        independent_points=len(spots),same_second_points=int(same[spots].sum()),mature_prefix_rows=cuts,same_second_order_invariant=True,
        label_input_rejected=True,float64_reference=True,max_abs_errors=errors,no_official_test=True))
    print('FEATURE_QA_COMPLETE',len(kept),flush=True)

if __name__=='__main__':main()
