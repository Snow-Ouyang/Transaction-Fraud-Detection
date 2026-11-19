"""Build one frozen batch, independently check causality, and screen correlations."""
from pathlib import Path
import argparse,gc,hashlib,json,warnings
import numpy as np
import pandas as pd
from features import FIELDS,SIGNALS,catalog,descriptions,build,literal

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def associations(out,chosen,columns,categorical):
    numeric=[f for f in chosen if f not in categorical];cats=[f for f in chosen if f in categorical]
    current=pd.DataFrame({f:np.load(columns[f]['path'],mmap_mode='r') for f in numeric})
    mat=pd.concat([current,out],axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');pearson=mat.corr(method='pearson',min_periods=10000);spearman=mat.corr(method='spearman',min_periods=10000)
    del mat,current;gc.collect();records=[];passed=[];excluded=[]
    for name in out:
        x=out[name].to_numpy(dtype='float64');valid=np.isfinite(x);reasons=[]
        if valid.sum()<10000 or np.unique(x[valid]).size<2:reasons.append(dict(reason='insufficient finite variation'))
        for f in numeric:
            for method,matrix in [('Pearson',pearson),('Spearman',spearman)]:
                value=float(matrix.loc[name,f]);records.append(dict(candidate=name,existing=f,method=method,value=value if np.isfinite(value) else None))
                if np.isfinite(value) and abs(value)>=.95:reasons.append(dict(existing=f,method=method,value=value))
        for f in cats:
            group=np.load(columns[f]['path'],mmap_mode='r')[valid].astype(str);q=pd.DataFrame(dict(x=x[valid],g=group));mu=q.x.mean();den=float(np.square(q.x-mu).sum());stats=q.groupby('g',observed=True).x.agg(['mean','size'])
            eta=float(np.sqrt(np.clip((np.square(stats['mean']-mu)*stats['size']).sum()/den,0,1))) if den>0 else np.nan
            records.append(dict(candidate=name,existing=f,method='categorical_eta',value=eta if np.isfinite(eta) else None))
            if np.isfinite(eta) and eta>=.95:reasons.append(dict(existing=f,method='categorical_eta',value=eta))
        if reasons:excluded.append(dict(name=name,reasons=reasons))
        else:passed.append(name)
    return dict(threshold=.95,rows=len(out),baseline_features=chosen,methods=['absPearson','absSpearman','categorical_eta'],records=records,passed=passed,excluded=excluded,no_labels_or_test=True)

def toy_frame():
    rng=np.random.default_rng(7406);n=160
    d=pd.DataFrame(dict(ID=np.arange(n),unix_time=np.repeat(np.arange(n//2)*1800,2),customer_key=np.resize([1,1,2,2],n),category=np.resize(['a','b','a','b','c'],n),merchant=np.resize(['m1','m2','m3'],n),hour=np.arange(n)//4%24,weekday=np.arange(n)//24%7,amt=rng.uniform(1,500,n)))
    d['merch_lat']=35+rng.normal(0,.4,n);d['merch_long']=-85+rng.normal(0,.4,n)
    return d[FIELDS]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--batch',type=int,required=True);args=parser.parse_args();batch=args.batch
    target=HERE/f'batch{batch}';target.mkdir(exist_ok=True);(target/'qa').mkdir(exist_ok=True);(target/'columns').mkdir(exist_ok=True)
    if (target/'feature_manifest.json').exists():
        for p,h in read(target/'feature_manifest.json')['hashes'].items():assert sha(ROOT/p)==h,p
        return
    snapshot=read(target/'baseline_snapshot.json');chosen=snapshot['features'];p=read(HERE/'protocol.json');rng=np.random.default_rng(7406+batch)
    toy=toy_frame()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');z=build(toy,batch)
        for i in [0,1,24,75,121,159]:
            for f,v in literal(toy,i,batch).items():np.testing.assert_allclose(z.loc[i,f],v,rtol=2e-5,atol=2e-5,equal_nan=True,err_msg=f'toy {i} {f}')
        shuffled=toy.groupby('unix_time',sort=False,group_keys=False).sample(frac=1,random_state=1).reset_index(drop=True)
        shuffled=shuffled.sort_values('unix_time',kind='stable').reset_index(drop=True)
        zz=build(shuffled,batch);zz.index=shuffled.ID;z.index=toy.ID
        np.testing.assert_allclose(z.sort_index().to_numpy(),zz.sort_index().to_numpy(),rtol=2e-5,atol=2e-5,equal_nan=True)
    rejected=False
    try:build(toy.assign(is_fraud=0),batch)
    except AssertionError:rejected=True
    assert rejected
    print('SYNTHETIC_QA_PASSED',batch,flush=True)
    base=pd.read_pickle(ROOT/'models/selected_feature_engineering/feature_cache.pkl')
    d=base[[f for f in FIELDS if f in base]].copy();del base;gc.collect()
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','merch_lat','merch_long']).set_index('ID').loc[d.ID]
    for col in ['merch_lat','merch_long']:d[col]=raw[col].to_numpy()
    del raw;gc.collect()
    d=d[FIELDS];np.testing.assert_array_equal(d.ID,np.load(ROOT/'models/block_feature_selection/columns/ID.npy'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');out=build(d,batch)
        same=d.duplicated(['customer_key','unix_time'],keep=False).to_numpy();points=np.unique(np.r_[0,len(d)-1,rng.choice(len(d),12,replace=False),np.flatnonzero(same)[:6]])
        for i in points:
            for f,v in literal(d,int(i),batch).items():np.testing.assert_allclose(out.loc[i,f],v,rtol=3e-5,atol=3e-5,equal_nan=True,err_msg=f'real {i} {f}')
        cuts=[]
        for date in ['2025-03-01','2025-06-01']:
            stop=int(np.searchsorted(d.unix_time.to_numpy(),int(np.datetime64(date,'s').astype('int64')),'left'));prefix=build(d.iloc[:stop],batch)
            np.testing.assert_allclose(prefix.to_numpy(),out.iloc[:stop].to_numpy(),rtol=0,atol=0,equal_nan=True);cuts.append(stop);del prefix
    assert not np.isinf(out.to_numpy()).any()
    print('REAL_AND_MATURE_PREFIX_QA_PASSED; CORRELATION_SCREEN',batch,flush=True)
    screen=associations(out,chosen,p['columns'],p['categorical_features']);write(target/'correlation_screen.json',screen)
    retained=[];hashes={};definitions={s['name']:s for s in catalog(batch)}
    for f in screen['passed']:
        path=target/'columns'/f'{f}.npy';x=out[f].to_numpy(dtype='float32');np.save(path,x,allow_pickle=False)
        retained.append(dict(**definitions[f],definition=descriptions()[definitions[f]['op']],path=str(path),categorical=False,dtype='float32',missing_fraction=float(np.isnan(x).mean())))
        hashes[path.relative_to(ROOT).as_posix()]=sha(path)
    write(target/'feature_catalog.json',dict(declared=catalog(batch),retained=retained,excluded=screen['excluded']))
    write(target/'qa/features.json',dict(all_passed=True,batch=batch,rows=len(d),declared=len(catalog(batch)),retained=len(retained),excluded=len(screen['excluded']),synthetic_reference_points=6,real_reference_points=len(points),real_same_second_points=int(same[points].sum()),mature_prefix_rows=cuts,label_rejected=True,same_second_reordering=True,full_training_correlations=True,no_official_test=True))
    paths=[ROOT/'fraudTrain.csv',HERE/'features.py',Path(__file__),target/'baseline_snapshot.json',target/'correlation_screen.json',target/'feature_catalog.json',ROOT/'models/selected_feature_engineering/feature_cache.pkl']+[Path(p['columns'][f]['path']) for f in chosen+SIGNALS]
    for path in paths:hashes[path.relative_to(ROOT).as_posix()]=sha(path)
    write(target/'feature_manifest.json',dict(hashes=hashes));print('BATCH_FEATURE_QA_COMPLETE',batch,len(retained),flush=True)

if __name__=='__main__':main()
