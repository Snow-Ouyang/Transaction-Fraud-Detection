"""Own32 category-conditional stage2 experts, hard routing and fixed shrinkage."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import importlib.util,json,os,time,hashlib
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent;R=H.parents[1];C=R/'models/coverage32_nested_20261109';S=R/'models/evaluation_reset_20261109'
sp=importlib.util.spec_from_file_location('category_expert_core',R/'models/category_normal_context/run_experiment.py');e=importlib.util.module_from_spec(sp);sp.loader.exec_module(e)
read=e.read;write=e.write;sha=e.sha

def masks(scope,k,meta):
    if scope=='forward':return meta['fold']<k,meta['fold']==k
    z=np.load(S/'splits'/f'coverage_{k}.npz');return z['fit'],z['calibration']|z['score']

def baseline_folder(scope,k):return R/'models/sequence32_parameters/runs'/f'lambda5_{k}' if scope=='forward' else C/'runs'/f'stage2_{k}_0'

def prepare():
    if (H/'manifest.json').exists():check();return
    for n in ['runs','qa']:(H/n).mkdir(exist_ok=True)
    assert read(C/'qa/independent_final_audit.json')['all_passed']
    old=read(C/'protocol.json');p={n:old[n] for n in ['seed','categorical_features','xgboost_fixed','catboost_fixed','columns','features','sequence_names','stage2']};meta=e.metadata();cat=np.load(C/'category.npy');categories=np.unique(cat).tolist();jobs=[];routing=[]
    for scope in ['forward','coverage']:
        for k in (range(1,6) if scope=='forward' else range(5)):
            fit,target=masks(scope,k,meta)
            for i,name in enumerate(categories):
                mask=fit&(cat==name);n0=int((mask&(meta['y']==0)).sum());n1=int((mask&(meta['y']==1)).sum());supported=n0>0 and n1>0
                row=dict(scope=scope,k=k,category=name,category_index=i,n0=n0,n1=n1,target_n=int((target&(cat==name)).sum()),expert=supported,alpha=min(n0,n1)/(min(n0,n1)+100.) if supported else 0.)
                routing.append(row)
                if supported:
                    job={**row,'run_id':f'{scope}_{k}_cat{i:02d}'};jobs.append(job);(H/'runs'/job['run_id']).mkdir(exist_ok=True)
    assert len(jobs)==109
    p.update(categories=categories,jobs=jobs,routing=routing,new_fits=len(jobs),workers=5,threads=4,
        design='Keep all32 stage2 inputs and fixed original lambda5 params. One expert per observed category when FIT has both labels; otherwise original global32 fallback. Teachers/risks fixed.',
        branches=['hard_expert','support_shrink'],shrink_rule='m=min(FIT normal_count,FIT fraud_count); alpha=m/(m+100). On supported categories, logit mixture alpha*expert+(1-alpha)*global. Clip input probabilities to[1e-6,1-1e-6] for logit only. Unsupported categories EXACT global fallback; no extra model fit for shrinkage.',
        calibration='One shared original-cost threshold across routed categories per evaluation split, from own prior forward prefixes or own independent outer calibration only. No per-category threshold grid.',
        prior_audit='Raw category addition already negative at own30; category-normal-CDF/target-risk additions negative previously. Neither is rerun. This changes stage2 training architecture, not new target encoding or feature cleanup.',
        teacher='Unchanged original own30 forward risk or independently audited outer-specific nested risk. No score/cal labels in coverage teachers.',
        objectives='Original forward and coverage remain separate Pareto axes; show signed quarter/month/mature/warmup. No public-rank fitting or automatic deployment.',
        stop='Finite109expertfits,2deterministic routing branches. No HPO/shrink-strength grid, new teacher fit, officialtest/prediction/Kaggle/push/nativeweight saving.',
        limitations='Retrospective coverage, not independent future validation. Labels/periods inspected repeatedly. Support shrinkage is a fixed regularization heuristic, not calibrated Bayesian inference. Category input is routing metadata; no raw identity predictor.')
    write(H/'protocol.json',p);paths=[Path(__file__),H/'protocol.json',C/'protocol.json',C/'qa/independent_final_audit.json',C/'results.json',C/'category.npy',R/'models/sequence_strength_recency/features.npy',R/'models/sequence32_parameters/results.json',R/'models/category_normal_context/run_experiment.py',R/'models/capacity_comparison/model_io.py',R/'models/core_baseline/run_core.py']
    paths += [Path(p['columns'][n]['path']) for n in p['features']];paths += [R/'models/block_feature_selection/columns'/f'{n}.npy' for n in ['ID','y','fold']]
    for scope in ['forward','coverage']:
        for k in (range(1,6) if scope=='forward' else range(5)):
            folder=baseline_folder(scope,k);paths += [folder/n for n in ['result.json','scores.npz','schema.json','native.json']]
            if scope=='coverage':paths += [C/'risks'/f'outer{k}.npy',S/'splits'/f'coverage_{k}.npz']
    write(H/'manifest.json',dict(hashes={str(path.relative_to(R)):sha(path) for path in paths}))
    write(H/'qa/preflight.json',dict(all_passed=True,new_fits=109,unchanged32=True,no_new_features=True,fit_only_routing_support=True,previous_negative_raw_category_not_repeated=True,total_expert_fit_rows=sum(j['n0']+j['n1'] for j in jobs)))

def check():
    for path,d in read(H/'manifest.json')['hashes'].items():assert sha(R/path)==d,path

def validate(job):
    p=read(H/'protocol.json');meta=e.metadata();cat=np.load(C/'category.npy');fit,target=masks(job['scope'],job['k'],meta);fit=fit&(cat==job['category']);target=target&(cat==job['category']);folder=H/'runs'/job['run_id'];r=read(folder/'result.json')
    assert int(fit.sum())==job['n0']+job['n1']==r['fit_n'] and int(target.sum())==job['target_n'];assert r['parameters']==e.parameters(p,'xgboost',p['stage2'])
    assert r['fit_ID_sha256']==hashlib.sha256(np.asarray(meta['ID'][fit],dtype='int64').tobytes()).hexdigest()
    for fn,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/fn)==r[key]
    assert read(folder/'schema.json')['features']==p['features']+p['sequence_names']
    native=read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
    for n in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:assert np.isclose(float(tree[n]),r['parameters'][n],rtol=1e-6)
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800 and int(native['generic_param']['seed'])==7406 and float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][target]);assert np.isfinite(z['score']).all() and ((z['score']>=0)&(z['score']<=1)).all();return z['score']

def fit(job):
    folder=H/'runs'/job['run_id']
    if (folder/'result.json').exists():validate(job);return job['run_id'],'reused'
    p=read(H/'protocol.json');meta=e.metadata();cat=np.load(C/'category.npy');fitmask,target=masks(job['scope'],job['k'],meta);same=cat==job['category'];fitmask&=same;target&=same;ix=np.flatnonzero(fitmask|target);localfit=fitmask[ix];localtarget=target[ix]
    d=pd.DataFrame({n:np.load(p['columns'][n]['path'],mmap_mode='r')[ix] for n in p['features']},copy=False)
    risk=np.load(R/'models/sequence_strength_recency/features.npy' if job['scope']=='forward' else C/'risks'/f"outer{job['k']}.npy",mmap_mode='r')
    for i,n in enumerate(p['sequence_names']):d[n]=risk[ix,i]
    names=list(d.columns);schema=e.schema_for(d.loc[localfit],names,p['categorical_features']);model=e.make_model(p,'xgboost',p['stage2'],names);start=time.perf_counter()
    model.fit(e.transform(d.loc[localfit],schema,'xgboost'),meta['y'][fitmask]);seconds=time.perf_counter()-start
    score=model.predict_proba(e.transform(d.loc[localtarget],schema,'xgboost'))[:,1].astype('float64');np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target],score=score);write(folder/'schema.json',schema);write(folder/'native.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(job=job,fit_n=int(fitmask.sum()),parameters=e.parameters(p,'xgboost',p['stage2']),fit_seconds=seconds,fit_ID_sha256=hashlib.sha256(np.asarray(meta['ID'][fitmask],dtype='int64').tobytes()).hexdigest(),score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native.json')))
    validate(job);return job['run_id'],'trained'

def predictions(scope,k,p,meta):
    _,target=masks(scope,k,meta);folder=baseline_folder(scope,k);r=read(folder/'result.json');assert sha(folder/'scores.npz')==r['score_sha256'];z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][target]);base=z['score'];hard=base.copy();shrunk=base.copy();cats=np.load(C/'category.npy')[target]
    for job in p['jobs']:
        if job['scope']!=scope or job['k']!=k:continue
        expert=validate(job);mask=cats==job['category'];assert mask.sum()==len(expert);hard[mask]=expert
        b=np.clip(base[mask],1e-6,1-1e-6);v=np.clip(expert,1e-6,1-1e-6);margin=(1-job['alpha'])*np.log(b/(1-b))+job['alpha']*np.log(v/(1-v));shrunk[mask]=1/(1+np.exp(-margin))
    return dict(baseline=base,hard_expert=hard,support_shrink=shrunk)

def metric(y,flag):
    tp=int(((y==1)&flag).sum());fp=int(((y==0)&flag).sum());fn=int(((y==1)&~flag).sum());return dict(n=len(y),fraud=int(y.sum()),TP=tp,FP=fp,FN=fn,score=50*tp-100*fn-5*fp)

def threshold(y,probs):
    c=e.select_threshold(y,probs);u,ix=np.unique(probs,return_inverse=True);g=np.bincount(ix,weights=np.where(y==1,150,-5),minlength=len(u));assert c['threshold_window_utility']==-100*int(y.sum())+max(0,int(np.cumsum(g[::-1]).max()));return c

def summarize():
    check();p=read(H/'protocol.json');meta=e.metadata();months=np.load(R/'models/xgb34_training_search/month.npy');fwd={k:predictions('forward',k,p,meta) for k in range(1,6)};cov={k:predictions('coverage',k,p,meta) for k in range(5)};rows=[];decisions={};monthly=[]
    for branch in ['baseline',*p['branches']]:
        ff=np.zeros(len(meta['ID']),bool);cf=ff.copy();folds=[];outer=[]
        for k in range(2,6):
            cal=(meta['fold']>=1)&(meta['fold']<k);ch=threshold(meta['y'][cal],np.concatenate([fwd[j][branch] for j in range(1,k)]));mask=meta['fold']==k;ff[mask]=fwd[k][branch]>=ch['threshold'];folds.append(dict(k=k,choice=ch,metrics=metric(meta['y'][mask],ff[mask])))
        for k in range(5):
            z=np.load(S/'splits'/f'coverage_{k}.npz');full=np.full(len(meta['ID']),np.nan);full[z['calibration']|z['score']]=cov[k][branch];ch=threshold(meta['y'][z['calibration']],full[z['calibration']]);cf[z['score']]=full[z['score']]>=ch['threshold'];outer.append(dict(outer=k,choice=ch,metrics=metric(meta['y'][z['score']],cf[z['score']])))
        primary=meta['fold']>=3;fm=metric(meta['y'][primary],ff[primary]);cm=metric(meta['y'],cf);slices={label:metric(meta['y'][mask],cf[mask]) for label,mask in [('warmup',meta['fold']<2),('mature',meta['fold']>=2)]}
        rows.append(dict(branch=branch,forward=fm,coverage=cm,forward_folds=folds,coverage_folds=outer,coverage_slices=slices,forward_gain=fm['score']-261195,coverage_gain=cm['score']-506595));decisions[branch]=(ff,cf)
        for m in range(18):
            mask=months==m;monthly.append(dict(branch=branch,scope='coverage',month=m,**metric(meta['y'][mask],cf[mask])))
            if m>=6:monthly.append(dict(branch=branch,scope='forward',month=m,**metric(meta['y'][mask],ff[mask])))
    assert rows[0]['forward']['score']==261195 and rows[0]['coverage']['score']==506595
    for r in rows:
        r['forward_period_gains']=[q['metrics']['score']-b['metrics']['score'] for q,b in zip(r['forward_folds'][1:],rows[0]['forward_folds'][1:])];r['early_Q3_gain']=r['forward_folds'][0]['metrics']['score']-rows[0]['forward_folds'][0]['metrics']['score'];r['mature_gain']=r['coverage_slices']['mature']['score']-rows[0]['coverage_slices']['mature']['score'];r['warmup_gain']=r['coverage_slices']['warmup']['score']-rows[0]['coverage_slices']['warmup']['score']
        r['dominated']=any(s['forward']['score']>=r['forward']['score'] and s['coverage']['score']>=r['coverage']['score'] and (s['forward']['score']>r['forward']['score'] or s['coverage']['score']>r['coverage']['score']) for s in rows)
    write(H/'results.json',rows);pd.DataFrame(monthly).to_csv(H/'monthly.csv',index=False);np.savez_compressed(H/'decisions.npz',**{f'{n}_{scope}':a.astype('int8') for n,pair in decisions.items() for scope,a in zip(['forward','coverage'],pair)})
    # Keep routed compact scores as evaluation artifacts; they are NOT official-test outputs.
    for scope,values in [('forward',fwd),('coverage',cov)]:
        for k,branches in values.items():np.savez_compressed(H/f'routed_{scope}_{k}.npz',ID=meta['ID'][masks(scope,k,meta)[1]],**branches)
    write(H/'selected_models.json',dict(pareto=[r['branch'] for r in rows if not r['dominated']],concordant=[r['branch'] for r in rows if r['forward_gain']>=0 and r['coverage_gain']>=0 and (r['forward_gain']>0 or r['coverage_gain']>0)],production_adoption=False,public_champion=151190))
    write(H/'qa/completion.json',dict(all_passed=True,new_fits=109,baseline_exact=True,source_hashes=True,independent_cost_curves=27));write(H/'progress.json',dict(status='complete',completed=109,total=109))
    print('COMPLETE',json.dumps([{n:r[n] for n in ['branch','forward','coverage','forward_gain','coverage_gain','forward_period_gains','mature_gain','warmup_gain','dominated']} for r in rows]),flush=True)

def main():
    prepare();check();lock=H/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        done=0
        with ProcessPoolExecutor(max_workers=5) as pool:
            fs=[pool.submit(fit,j) for j in read(H/'protocol.json')['jobs']]
            for f in as_completed(fs):
                res=f.result();done+=1;write(H/'progress.json',dict(status='fitting',completed=done,total=109));print('FIT_COMPLETE',*res,flush=True)
        summarize()
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
