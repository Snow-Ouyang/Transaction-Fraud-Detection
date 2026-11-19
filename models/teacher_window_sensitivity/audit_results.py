"""Independent final cost, split, vocabulary and checkpoint audit."""
from pathlib import Path
import json, hashlib
import numpy as np

H=Path(__file__).resolve().parent
R=H.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=read(H/'protocol.json');rows=read(H/'results.json')
    meta={n:np.load(R/'models/block_feature_selection/columns'/f'{n}.npy',mmap_mode='r') for n in ['ID','y','fold']}
    month=np.load(R/'models/xgb34_training_search/month.npy',mmap_mode='r')
    folds=meta['fold'];y=meta['y'];count=0;vocab_checks=0;threshold_checks=0
    for source,d in read(H/'manifest.json')['hashes'].items():assert digest(R/source)==d
    for n,d in read(H/'qa/features.json')['hashes'].items():assert digest(H/'features'/f'{n}.npy')==d
    for name in p['teachers']:
        for stage in ['teacher','stage2']:
            for k in range(1,6):
                cached=3*k<=int(name[6:]);reused=cached and stage=='teacher'
                folder=(R/'models/xgb29_behavior_campaign/runs'/f'r002_c025__prefix{k}' if stage=='teacher' else R/'models/sequence32_parameters/runs'/f'lambda5_{k}') if cached else H/'runs'/f'{stage}_{name}_{k}'
                result=read(folder/'result.json');schema=read(folder/'schema.json');z=np.load(folder/'scores.npz')
                fit=folds<k
                if stage=='teacher' and name.startswith('recent'):fit=fit&(month>=max(0,3*k-int(name[6:])))
                assert fit.sum()==result['fit_n'];assert (month[fit]<3*k).all()
                np.testing.assert_array_equal(z['ID'],meta['ID'][folds==k])
                for col,levels in schema['categorical'].items():
                    vals=np.load(p['columns'][col]['path'],mmap_mode='r')
                    assert sorted(set(vals[fit].astype(str)))==levels;vocab_checks+=1
                assert schema['features']==p['features']+([] if stage=='teacher' else p['sequence_names'])
                assert result['parameters']['reg_lambda']==(p['teachers'][name]['reg_lambda'] if stage=='teacher' else 5)
                for f,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json' if reused else 'native.json','native_sha256')]:assert digest(folder/f)==result[key]
                count+=not cached
    for row in rows:
        name=row['name'];pr={}
        for k in range(1,6):
            folder=R/'models/sequence32_parameters/runs'/f'lambda5_{k}' if name=='baseline' else (R/'models/sequence32_parameters/runs'/f'lambda5_{k}' if 3*k<=int(name[6:]) else H/'runs'/f'stage2_{name}_{k}')
            if name=='recent6':folder=R/'models/own_teacher_risk/runs'/f'stage2_recent6_{k}'
            assert digest(folder/'scores.npz')==read(folder/'result.json')['score_sha256']
            z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][folds==k]);pr[k]=z['score']
        total=0
        for record in row['folds']:
            k=record['k'];cal=np.concatenate([pr[j] for j in range(1,k)]);cy=y[(folds>=1)&(folds<k)];t=record['choice']['threshold']
            unique,ix=np.unique(cal,return_inverse=True);g=np.bincount(ix,weights=np.where(cy==1,150,-5),minlength=len(unique))
            optimum=-100*int(cy.sum())+max(0,int(np.cumsum(g[::-1]).max()))
            actual=int(np.where(cy==1,np.where(cal>=t,50,-100),np.where(cal>=t,-5,0)).sum());assert actual==optimum;threshold_checks+=1
            flag=pr[k]>=t;truth=y[folds==k];tp=int(((truth==1)&flag).sum());fp=int(((truth==0)&flag).sum());fn=int(((truth==1)&~flag).sum());score=50*tp-100*fn-5*fp
            m=record['metrics'];assert (tp,fp,fn,score)==(m['TP'],m['FP'],m['FN'],m['utility'])
            if k>=3:total+=score
        assert total==row['primary']['utility']
    assert count==14
    # Entire equal-second group and last-ten boundary checked without model helper.
    import importlib.util
    spec=importlib.util.spec_from_file_location('risk_audit_engine',H/'run_experiment.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    ts=np.array([0,0,*range(1,21),86420,86421],dtype='int64');pr=np.linspace(.01,.99,len(ts));th=np.full(len(ts),.5)
    v=mod.aggregate(ts,pr,th)
    for i,t in enumerate(ts):
        prior=np.flatnonzero((ts<t))[-10:];prior=prior[ts[prior]>=t-86400]
        a=max([np.log1p(pr[j]/th[j]) for j in prior],default=np.nan)
        b=min([np.log1p(t-ts[j]) for j in prior if pr[j]>=th[j]],default=np.nan)
        np.testing.assert_allclose(v[i],[a,b],rtol=1e-6,atol=1e-6,equal_nan=True)
    out=dict(all_passed=True,new_fits=count,fit_only_vocabulary_checks=vocab_checks,independent_threshold_checks=threshold_checks,strict_earlier_splits=True,source_and_probability_hashes=True,same_second_and_last10_24h=True)
    (H/'qa/independent_final_audit.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))

if __name__=='__main__':main()
