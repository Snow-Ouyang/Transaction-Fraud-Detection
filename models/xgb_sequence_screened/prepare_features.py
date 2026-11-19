"""Construct16 hypotheses; exclude correlation>=.95 to current35 before fitting."""
from pathlib import Path
import hashlib,json,gc,warnings
import numpy as np
import pandas as pd
from features import FIELDS,catalog,build,literal

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];THRESHOLD=.95
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def main():
    (HERE/'qa').mkdir(exist_ok=True);(HERE/'columns').mkdir(exist_ok=True)
    if (HERE/'feature_manifest.json').exists():
        for p,h in read(HERE/'feature_manifest.json')['hashes'].items():assert sha(ROOT/p)==h,p
        assert read(HERE/'qa/features.json')['all_passed'];return
    base=pd.read_pickle(ROOT/'models/selected_feature_engineering/feature_cache.pkl');source=read(ROOT/'models/xgb_overnight_features/protocol.json')
    chosen=read(ROOT/'models/xgb_overnight_features/rounds/round003.json')['baseline'];assert len(chosen['features'])==35
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','merch_lat','merch_long']).set_index('ID').loc[base.ID]
    d=base[[c for c in FIELDS if c in base]].copy()
    for c in ['merch_lat','merch_long']:d[c]=raw[c].to_numpy()
    d=d[FIELDS];del base,raw;gc.collect()
    np.testing.assert_array_equal(d.ID,np.load(ROOT/'models/block_feature_selection/columns/ID.npy'))
    n=70;rng=np.random.default_rng(7406);times=np.r_[0,0,np.arange(1,34)*1800,0,0,np.arange(1,34)*1800]
    toy=pd.DataFrame(dict(ID=np.arange(n),unix_time=times,customer_key=np.repeat([1,2],35),amt=np.r_[np.tile([10.,20.,10.,40.,30.],7),rng.uniform(1,100,35)],
        category=np.tile(['a','b','a','c','d'],14),merchant=np.tile(['m1','m2','m1','m3','m4','m5','m6'],10),merch_lat=35+rng.normal(0,.1,n),merch_long=-85+rng.normal(0,.1,n)))
    toy=toy.sort_values(['unix_time','ID'],kind='stable').reset_index(drop=True);z=build(toy)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i in range(n):
            for c,v in literal(toy,i).items():np.testing.assert_allclose(z.loc[i,c],v,rtol=1e-6,atol=1e-7,equal_nan=True,err_msg=f'toy {i} {c}')
    rejected=False
    try:build(toy.assign(is_fraud=0))
    except AssertionError:rejected=True
    assert rejected
    print('SYNTHETIC_QA_PASSED; BUILD16',flush=True);out=build(d)
    same=d.duplicated(['customer_key','unix_time'],keep=False).to_numpy()
    points=np.unique(np.r_[0,len(d)-1,rng.choice(len(d),24,replace=False),np.flatnonzero(same)[:6]])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i in points:
            for c,v in literal(d,int(i)).items():np.testing.assert_allclose(out.loc[i,c],v,rtol=1e-5,atol=1e-6,equal_nan=True,err_msg=f'real {i} {c}')
    cuts=[]
    for date in ['2025-04-01','2025-06-01']:
        stop=int(np.searchsorted(d.unix_time.to_numpy(),int(np.datetime64(date,'s').astype('int64')),side='left'))
        prefix=build(d.iloc[:stop]);np.testing.assert_allclose(prefix.to_numpy(),out.iloc[:stop].to_numpy(),rtol=0,atol=0,equal_nan=True);cuts.append(stop)
    assert not np.isinf(out.to_numpy()).any();print('FEATURE_QA_PASSED; FULL_TRAIN_CORRELATION_SCREEN',flush=True)
    screen(d,out,source,chosen,n,points,same,cuts)

def screen(d,out,source,chosen,n,points,same,cuts):
    categorical=set(source['categorical_features']);numeric=[f for f in chosen['features'] if f not in categorical];cats=[f for f in chosen['features'] if f in categorical]
    current=pd.DataFrame({f:np.load(source['columns'][f]['path'],mmap_mode='r') for f in numeric});matrix=pd.concat([current,out],axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');pearson=matrix.corr(method='pearson',min_periods=10000);spearman=matrix.corr(method='spearman',min_periods=10000)
    del matrix,current;gc.collect();catvalues={f:np.load(source['columns'][f]['path'],mmap_mode='r') for f in cats}
    kept=[];excluded=[];records=[];hashes={};defs={s['name']:s for s in catalog()}
    for col in out:
        x=out[col].to_numpy();valid=np.isfinite(x);reasons=[]
        if valid.sum()<10000 or np.unique(x[valid]).size<=1:reasons.append(dict(reason='insufficient valid variation'))
        for f in numeric:
            for kind,mat in [('Pearson',pearson),('Spearman',spearman)]:
                value=float(mat.loc[col,f]);records.append(dict(candidate=col,existing=f,method=kind,association=value if np.isfinite(value) else None))
                if np.isfinite(value) and abs(value)>=THRESHOLD:reasons.append(dict(reason='high correlation',existing=f,method=kind,value=value))
        for f,values in catvalues.items():
            q=pd.DataFrame(dict(value=x[valid],group=values[valid].astype(str)));mu=q.value.mean();den=float(np.square(q.value-mu).sum());stats=q.groupby('group',observed=True).value.agg(['mean','size'])
            eta=float(np.sqrt(np.clip((np.square(stats['mean']-mu)*stats['size']).sum()/den,0,1))) if den>0 else np.nan
            records.append(dict(candidate=col,existing=f,method='categorical_eta',association=eta if np.isfinite(eta) else None))
            if np.isfinite(eta) and eta>=THRESHOLD:reasons.append(dict(reason='high categorical association',existing=f,method='eta',value=eta))
        if reasons:excluded.append(dict(feature=col,reasons=reasons));continue
        path=HERE/'columns'/f'{col}.npy';np.save(path,x.astype('float32'),allow_pickle=False)
        kept.append(dict(**defs[col],path=str(path),categorical=False,dtype='float32',missing_fraction=float((~valid).mean())));hashes[path.relative_to(ROOT).as_posix()]=sha(path)
    write(HERE/'correlation_screen.json',dict(threshold=THRESHOLD,rows=len(d),baseline_features=chosen['features'],numeric_methods=['absolute Pearson','absolute Spearman'],categorical_method='eta by categorical groups; no integer coding',scope='Full training, pairwise-complete/minimum10000; no labels/test',records=records,excluded=excluded,passed=[s['name'] for s in kept]))
    write(HERE/'feature_catalog.json',dict(declared=catalog(),retained=kept,excluded=excluded))
    paths=[Path(__file__),HERE/'features.py',HERE/'correlation_screen.json',HERE/'feature_catalog.json',ROOT/'fraudTrain.csv',ROOT/'models/selected_feature_engineering/feature_cache.pkl',ROOT/'models/xgb_overnight_features/protocol.json',ROOT/'models/xgb_overnight_features/rounds/round003.json']+[Path(source['columns'][f]['path']) for f in chosen['features']]
    for path in paths:hashes[path.relative_to(ROOT).as_posix()]=sha(path)
    write(HERE/'qa/features.json',dict(all_passed=True,rows=len(d),declared=16,retained=len(kept),excluded=excluded,synthetic_rows=n,independent_points=len(points),real_same_second_points=int(same[points].sum()),mature_prefix_rows=cuts,label_input_rejected=True,no_infinity=True,full_training_correlation_gate=True,threshold=THRESHOLD,no_official_test=True))
    write(HERE/'feature_manifest.json',dict(hashes=hashes));print('CORRELATION_SCREEN_READY',len(kept),'passed',len(excluded),'excluded',flush=True)

if __name__=='__main__':main()
