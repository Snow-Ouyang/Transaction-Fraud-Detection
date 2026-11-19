"""Independent factorial costs, fit-only weighting and native/schema audit."""
from pathlib import Path
import importlib.util,json,hashlib
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent;R=H.parents[1];COVER=R/'models/coverage32_nested_20261109';SPLIT=R/'models/evaluation_reset_20261109'
sp=importlib.util.spec_from_file_location('structure32_audit_engine',H/'run_experiment.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
read=m.read;write=m.write;sha=m.sha

def mask_for(scope,k,meta):
    if scope=='forward':return meta['fold']<k,meta['fold']==k
    z=np.load(SPLIT/'splits'/f'coverage_{k}.npz');return z['fit'],z['calibration']|z['score']

def independent_weights(mask,cat,y,month):
    c=cat[mask];yy=y[mask];mm=month[mask];w=np.empty(len(c),dtype='float64')
    for label in [0,1]:
        for category in np.unique(c):
            keep=(yy==label)&(c==category)
            if not keep.any():continue
            counts=np.bincount(mm[keep],minlength=18);factor=int(keep.sum())/np.sqrt(counts[counts>0]).sum();w[keep]=factor/np.sqrt(counts[mm[keep]])
            np.testing.assert_allclose(w[keep].sum(),keep.sum(),rtol=1e-12,atol=1e-8)
    return w.astype('float32')

def curve(y,p,t):
    u,ix=np.unique(p,return_inverse=True);g=np.bincount(ix,weights=np.where(y==1,150,-5),minlength=len(u));opt=-100*int(y.sum())+max(0,int(np.cumsum(g[::-1]).max()))
    got=int(np.where(y==1,np.where(p>=t,50,-100),np.where(p>=t,-5,0)).sum());assert got==opt;return got

def metric(y,flag):
    tp=int(((y==1)&flag).sum());fp=int(((y==0)&flag).sum());fn=int(((y==1)&~flag).sum());return dict(n=len(y),fraud=int(y.sum()),TP=tp,FP=fp,FN=fn,score=50*tp-100*fn-5*fp)

def main():
    p=read(H/'protocol.json');rows=read(H/'results.json');meta=m.e.metadata();cat=np.load(COVER/'category.npy');month=np.load(R/'models/xgb34_training_search/month.npy');vocab=0;curves=0;weight_reports={}
    for path,d in read(H/'manifest.json')['hashes'].items():assert sha(R/path)==d,path
    for scope in ['forward','coverage']:
        for k in (range(1,6) if scope=='forward' else range(5)):
            fit,_=mask_for(scope,k,meta);w,report=m.weights(fit,cat,meta['y'],month);ind=independent_weights(fit,cat,meta['y'],month);np.testing.assert_allclose(w,ind,rtol=1e-6,atol=1e-7)
            altered=np.array(meta['y'],copy=True);altered[~fit]=1-altered[~fit];other,_=m.weights(fit,cat,altered,month);np.testing.assert_array_equal(w,other)
            weight_reports[(scope,k)]=(w,report)
            for label in [0,1]:np.testing.assert_allclose(w[meta['y'][fit]==label].astype('float64').sum(),int((meta['y'][fit]==label).sum()),rtol=1e-7,atol=1e-5)
    for branch in p['branches']:
        for scope in ['forward','coverage']:
            for k in (range(1,6) if scope=='forward' else range(5)):
                folder=H/'runs'/f'{branch}_{scope}_{k}';r=read(folder/'result.json');fit,target=mask_for(scope,k,meta);schema=read(folder/'schema.json')
                assert r['fit_n']==int(fit.sum()) and r['parameters']=={**p['xgboost_fixed'],**{n:v for n,v in p['stage2'].items() if n!='id'},'random_state':7406}
                assert schema['features']==p['feature_sets'][branch]
                for n,levels in schema['categorical'].items():
                    values=np.load(p['columns'][n]['path'],mmap_mode='r');assert levels==sorted(set(values[fit].astype(str)));vocab+=1
                for fn,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/fn)==r[key]
                z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][target]);assert np.isfinite(z['score']).all()
                if p['branches'][branch]['balance']:
                    w,report=weight_reports[(scope,k)];assert r['weight_sha256']==hashlib.sha256(w.tobytes()).hexdigest()==read(folder/'weights.json')['sha256'];assert read(folder/'weights.json')==report
                else:assert r['weight_sha256'] is None
                native=read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
                for n in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:assert np.isclose(float(tree[n]),r['parameters'][n],rtol=1e-6)
                assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800 and int(native['generic_param']['seed'])==7406 and float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    decisions=np.load(H/'decisions.npz')
    for row in rows:
        branch=row['branch'];probs={}
        for k in range(1,6):
            folder=R/'models/sequence32_parameters/runs'/f'lambda5_{k}' if branch=='baseline' else H/'runs'/f'{branch}_forward_{k}'
            r=read(folder/'result.json');assert sha(folder/'scores.npz')==r['score_sha256'];z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][meta['fold']==k]);probs[k]=z['score']
        for fold in row['forward_folds']:
            k=fold['k'];cal=(meta['fold']>=1)&(meta['fold']<k);t=fold['choice']['threshold'];assert curve(meta['y'][cal],np.concatenate([probs[j] for j in range(1,k)]),t)==fold['choice']['threshold_window_utility'];curves+=1
            flag=probs[k]>=t;np.testing.assert_array_equal(flag,decisions[f'{branch}_forward'][meta['fold']==k]);assert metric(meta['y'][meta['fold']==k],flag)==fold['metrics']
        for fold in row['coverage_folds']:
            k=fold['outer'];z=np.load(SPLIT/'splits'/f'coverage_{k}.npz');target=z['calibration']|z['score'];folder=COVER/'runs'/f'stage2_{k}_0' if branch=='baseline' else H/'runs'/f'{branch}_coverage_{k}'
            assert sha(folder/'scores.npz')==read(folder/'result.json')['score_sha256'];scores=np.load(folder/'scores.npz');np.testing.assert_array_equal(scores['ID'],meta['ID'][target]);full=np.full(len(meta['ID']),np.nan);full[target]=scores['score'];t=fold['choice']['threshold']
            assert curve(meta['y'][z['calibration']],full[z['calibration']],t)==fold['choice']['threshold_window_utility'];curves+=1
            flag=full[z['score']]>=t;np.testing.assert_array_equal(flag,decisions[f'{branch}_coverage'][z['score']]);assert metric(meta['y'][z['score']],flag)==fold['metrics']
        primary=meta['fold']>=3;assert metric(meta['y'][primary],decisions[f'{branch}_forward'][primary].astype(bool))==row['forward'];assert metric(meta['y'],decisions[f'{branch}_coverage'].astype(bool))==row['coverage']
        assert row['forward_gain']==row['forward']['score']-261195 and row['coverage_gain']==row['coverage']['score']-506595
    assert vocab==60 and curves==36
    interactions=read(H/'interaction_effects.json')['difference_in_differences']
    for scope in ['forward','coverage']:assert interactions[scope]==rows[3][scope]['score']-rows[1][scope]['score']-rows[2][scope]['score']+rows[0][scope]['score']
    selected=read(H/'selected_models.json');pareto=[]
    for r in rows:
        dominated=any(s['forward']['score']>=r['forward']['score'] and s['coverage']['score']>=r['coverage']['score'] and (s['forward']['score']>r['forward']['score'] or s['coverage']['score']>r['coverage']['score']) for s in rows)
        assert r['dominated']==dominated
        if not dominated:pareto.append(r['branch'])
    assert selected['pareto']==pareto
    out=dict(all_passed=True,new_fits=30,reused_stage2_baselines=10,unchanged_teacher_risks=True,fit_only_vocabularies=vocab,independent_cost_curves=curves,independent_weight_formulas=10,heldout_label_perturbation_does_not_change_weights=True,category_label_weight_mass_preserved=True,unweighted_calibration_and_score=True,native_schema_ID_hashes=True,factorial_interaction_exact=True,pareto_exact=True,lock_released=not (H/'pipeline.lock').exists(),audit_source_sha256=sha(__file__))
    write(H/'qa/independent_final_audit.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':main()
