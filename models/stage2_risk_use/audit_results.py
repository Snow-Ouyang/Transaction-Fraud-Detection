"""Independent costs, source chronology, vocabulary and config checks."""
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
    y=meta['y'];fold=meta['fold'];month=np.load(R/'models/xgb34_training_search/month.npy',mmap_mode='r');vocab=0
    for path,d in read(H/'manifest.json')['hashes'].items():assert digest(R/path)==d,path
    current=np.load(H/'current_teacher_logit.npy');assert np.isnan(current[fold==0]).all()
    for k in range(1,6):
        source=R/'models/xgb29_behavior_campaign/runs'/f'r002_c025__prefix{k}';r=read(source/'result.json');z=np.load(source/'scores.npz')
        assert r['fit_n']==int((fold<k).sum()) and r['parameters']['reg_lambda']==10
        np.testing.assert_array_equal(z['ID'],meta['ID'][fold==k]);pr=np.clip(z['score'],1e-6,1-1e-6)
        np.testing.assert_array_equal(current[fold==k],(np.log(pr)-np.log1p(-pr)).astype('float32'))
        assert (month[fold<k]<3*k).all()
    for name in [*p['configs'],'diagnostic']:
        for k in ([3,4,5] if name=='diagnostic' else range(1,6)):
            folder=H/'runs'/f'{name}_{k}';r=read(folder/'result.json');schema=read(folder/'schema.json');z=np.load(folder/'scores.npz')
            assert r['fit_n']==int((fold<k).sum());np.testing.assert_array_equal(z['ID'],meta['ID'][fold==k])
            config=p['config'] if name=='diagnostic' else p['configs'][name]
            expected={**p['xgboost_fixed'],**{n:v for n,v in config.items() if n!='id'},'random_state':p['seed']}
            assert r['parameters']==expected
            features=p['features']+p['sequence_names']+(['current_teacher_logit'] if name=='current_score' else [])
            assert schema['features']==features
            for n,levels in schema['categorical'].items():
                arr=np.load(p['columns'][n]['path'],mmap_mode='r');assert sorted(set(arr[fold<k].astype(str)))==levels;vocab+=1
            for fn,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert digest(folder/fn)==r[key]
            native=read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
            for n in ['max_depth','reg_lambda','min_child_weight','learning_rate','subsample','colsample_bytree']:assert np.isclose(float(tree[n]),expected[n],rtol=1e-6)
            assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800
            assert int(native['generic_param']['seed'])==7406 and float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
            mc=[int(v) for v in tree['monotone_constraints'].strip('()').split(',') if v.strip()]
            expectedmc=[config.get('monotone_constraints',{}).get(n,0) for n in features]
            assert mc==expectedmc if config.get('monotone_constraints') else not any(mc)
            if name=='diagnostic':
                original=np.load(R/'models/sequence32_parameters/runs'/f'lambda5_{k}'/'scores.npz');np.testing.assert_array_equal(z['score'],original['score'])
                d=read(folder/'diagnostic.json');assert d['baseline_probability_exact'] and d['shap_sum_passed']
                for record in d['records']:
                    assert np.isclose(record['risk_margin_contribution'],sum(record['risk_contributions'].values()))
            else:
                assert set(read(folder/'behavior_checks.json'))==set(config.get('monotone_constraints',{}))
    curves=0
    for row in rows:
        name=row['name'];pr={}
        for k in range(1,6):
            folder=R/'models/sequence32_parameters/runs'/f'lambda5_{k}' if name=='baseline' else H/'runs'/f'{name}_{k}'
            assert digest(folder/'scores.npz')==read(folder/'result.json')['score_sha256'];pr[k]=np.load(folder/'scores.npz')['score']
        for f in row['folds']:
            k=f['k'];t=f['choice']['threshold'];cal=np.concatenate([pr[j] for j in range(1,k)]);cy=y[(fold>=1)&(fold<k)]
            u,ix=np.unique(cal,return_inverse=True);g=np.bincount(ix,weights=np.where(cy==1,150,-5),minlength=len(u));best=-100*int(cy.sum())+max(0,int(np.cumsum(g[::-1]).max()))
            actual=int(np.where(cy==1,np.where(cal>=t,50,-100),np.where(cal>=t,-5,0)).sum());assert actual==best;curves+=1
            truth=y[fold==k];flag=pr[k]>=t;tp=int(((truth==1)&flag).sum());fp=int(((truth==0)&flag).sum());fn=int(((truth==1)&~flag).sum());score=50*tp-100*fn-5*fp
            assert (tp,fp,fn,score)==tuple(f['metrics'][n] for n in ['TP','FP','FN','utility'])
        for n in ['TP','FP','FN','utility']:assert row['primary'][n]==sum(f['metrics'][n] for f in row['folds'][1:])
        assert sum(row['months'].values())==row['primary']['utility']
    assert vocab==36 and curves==16
    winner=max(rows,key=lambda r:r['primary']['utility']);assert read(H/'selected_model.json')['research_winner']==winner['name']
    out=dict(all_passed=True,new_fits=18,fit_only_vocabularies=vocab,independent_threshold_curves=curves,source_chronology=True,current_score_exact=True,diagnostic_replays_exact=3,native_monotone_and_behavior_checks=True,diagnostic_hashes={str(x.relative_to(H)):digest(x) for x in (H/'runs').glob('diagnostic_*/diagnostic.json')},lock_released=not (H/'pipeline.lock').exists())
    (H/'qa/independent_final_audit.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))

if __name__=='__main__':main()
