"""Independent expert support, role isolation, routing and utility audit."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent;R=H.parents[1];C=R/'models/coverage32_nested_20261109';S=R/'models/evaluation_reset_20261109'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def masks(scope,k,meta):
    if scope=='forward':return meta['fold']<k,meta['fold']==k
    z=np.load(S/'splits'/f'coverage_{k}.npz');return z['fit'],z['calibration']|z['score']
def metric(y,f):
    tp=int(((y==1)&f).sum());fp=int(((y==0)&f).sum());fn=int(((y==1)&~f).sum());return dict(n=len(y),fraud=int(y.sum()),TP=tp,FP=fp,FN=fn,score=50*tp-100*fn-5*fp)
def curve(y,p,t):
    u,ix=np.unique(p,return_inverse=True);g=np.bincount(ix,weights=np.where(y==1,150,-5),minlength=len(u));best=-100*int(y.sum())+max(0,int(np.cumsum(g[::-1]).max()));got=int(np.where(y==1,np.where(p>=t,50,-100),np.where(p>=t,-5,0)).sum());assert got==best;return got

def main():
    p=read(H/'protocol.json');rows=read(H/'results.json');meta={n:np.load(R/'models/block_feature_selection/columns'/f'{n}.npy',mmap_mode='r') for n in ['ID','y','fold']};cat=np.load(C/'category.npy');vocab=0
    for path,d in read(H/'manifest.json')['hashes'].items():assert sha(R/path)==d,path
    expectedjobs=[]
    for route in p['routing']:
        F,T=masks(route['scope'],route['k'],meta);group=cat==route['category'];n0=int((F&group&(meta['y']==0)).sum());n1=int((F&group&(meta['y']==1)).sum());supported=n0>0 and n1>0
        assert (route['n0'],route['n1'],route['expert'],route['target_n'])==(n0,n1,supported,int((T&group).sum()))
        assert route['alpha']==(min(n0,n1)/(min(n0,n1)+100.) if supported else 0.)
        if supported:expectedjobs.append((route['scope'],route['k'],route['category']))
    assert expectedjobs==[(j['scope'],j['k'],j['category']) for j in p['jobs']] and len(expectedjobs)==109
    for job in p['jobs']:
        F,T=masks(job['scope'],job['k'],meta);fit=F&(cat==job['category']);target=T&(cat==job['category']);folder=H/'runs'/job['run_id'];r=read(folder/'result.json');schema=read(folder/'schema.json')
        assert r['fit_n']==int(fit.sum()) and r['fit_ID_sha256']==hashlib.sha256(np.asarray(meta['ID'][fit],dtype='int64').tobytes()).hexdigest();assert schema['features']==p['features']+p['sequence_names']
        if job['scope']=='coverage':
            z=np.load(S/'splits'/f"coverage_{job['k']}.npz");assert not (fit&(z['calibration']|z['score'])).any()
        else:assert (meta['fold'][fit]<job['k']).all()
        for n,levels in schema['categorical'].items():
            values=np.load(p['columns'][n]['path'],mmap_mode='r');assert levels==sorted(set(values[fit].astype(str)));vocab+=1
        expected={**p['xgboost_fixed'],**{n:v for n,v in p['stage2'].items() if n!='id'},'random_state':7406};assert r['parameters']==expected
        for fn,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/fn)==r[key]
        z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][target]);assert np.isfinite(z['score']).all() and ((z['score']>=0)&(z['score']<=1)).all()
        n=read(folder/'native.json')['learner'];tree=n['gradient_booster']['tree_train_param']
        for key in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:assert np.isclose(float(tree[key]),expected[key],rtol=1e-6)
        assert int(n['gradient_booster']['gbtree_model_param']['num_trees'])==800 and int(n['generic_param']['seed'])==7406 and float(n['objective']['reg_loss_param']['scale_pos_weight'])==1
    routed={};fallback=[]
    for scope in ['forward','coverage']:
        for k in (range(1,6) if scope=='forward' else range(5)):
            _,T=masks(scope,k,meta);data=np.load(H/f'routed_{scope}_{k}.npz');np.testing.assert_array_equal(data['ID'],meta['ID'][T]);basefolder=R/'models/sequence32_parameters/runs'/f'lambda5_{k}' if scope=='forward' else C/'runs'/f'stage2_{k}_0'
            assert sha(basefolder/'scores.npz')==read(basefolder/'result.json')['score_sha256'];base=np.load(basefolder/'scores.npz');np.testing.assert_array_equal(data['baseline'],base['score'])
            hard=base['score'].copy();shrunk=hard.copy();supported=np.zeros(len(hard),bool);targetcat=cat[T]
            for job in p['jobs']:
                if job['scope']!=scope or job['k']!=k:continue
                keep=targetcat==job['category'];expert=np.load(H/'runs'/job['run_id']/'scores.npz')['score'];hard[keep]=expert;supported[keep]=True
                b=np.clip(base['score'][keep],1e-6,1-1e-6);v=np.clip(expert,1e-6,1-1e-6);margin=(1-job['alpha'])*(np.log(b)-np.log1p(-b))+job['alpha']*(np.log(v)-np.log1p(-v));odds=np.exp(margin);shrunk[keep]=odds/(1+odds)
            np.testing.assert_array_equal(data['hard_expert'],hard);np.testing.assert_allclose(data['support_shrink'],shrunk,rtol=1e-12,atol=1e-12)
            np.testing.assert_array_equal(data['hard_expert'][~supported],data['baseline'][~supported]);np.testing.assert_array_equal(data['support_shrink'][~supported],data['baseline'][~supported]);routed[(scope,k)]=data
            fallback.append(dict(scope=scope,k=k,expert_rows=int(supported.sum()),fallback_rows=int((~supported).sum())))
    decisions=np.load(H/'decisions.npz');curves=0
    for row in rows:
        name=row['branch']
        for q in row['forward_folds']:
            k=q['k'];cal=(meta['fold']>=1)&(meta['fold']<k);probs=np.concatenate([routed[('forward',j)][name] for j in range(1,k)]);t=q['choice']['threshold'];assert curve(meta['y'][cal],probs,t)==q['choice']['threshold_window_utility'];curves+=1
            keep=meta['fold']==k;flag=routed[('forward',k)][name]>=t;np.testing.assert_array_equal(flag,decisions[f'{name}_forward'][keep]);assert metric(meta['y'][keep],flag)==q['metrics']
        for q in row['coverage_folds']:
            k=q['outer'];z=np.load(S/'splits'/f'coverage_{k}.npz');full=np.full(len(meta['ID']),np.nan);full[z['calibration']|z['score']]=routed[('coverage',k)][name];t=q['choice']['threshold'];assert curve(meta['y'][z['calibration']],full[z['calibration']],t)==q['choice']['threshold_window_utility'];curves+=1
            flag=full[z['score']]>=t;np.testing.assert_array_equal(flag,decisions[f'{name}_coverage'][z['score']]);assert metric(meta['y'][z['score']],flag)==q['metrics']
        primary=meta['fold']>=3;assert metric(meta['y'][primary],decisions[f'{name}_forward'][primary].astype(bool))==row['forward'];assert metric(meta['y'],decisions[f'{name}_coverage'].astype(bool))==row['coverage']
    assert vocab==218 and curves==27
    write(H/'routing_coverage.json',fallback)
    out=dict(all_passed=True,new_fits=109,fit_only_vocabularies=vocab,independent_cost_curves=curves,fit_only_expert_support_and_alpha=True,role_and_time_exclusions=True,all32_inputs_kept=True,teacher_risks_unchanged=True,hard_route_exact=True,independent_logit_shrink_formula=True,unsupported_fallback_exact=True,native_schema_ID_source_hashes=True,lock_released=not (H/'pipeline.lock').exists(),audit_source_sha256=sha(__file__))
    write(H/'qa/independent_final_audit.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':main()
