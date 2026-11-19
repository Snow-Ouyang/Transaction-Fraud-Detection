"""Fixed own32 stage-two2x2: month coverage weighting x direct context group."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import importlib.util,os,json,time,hashlib
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent;R=H.parents[1];COVER=R/'models/coverage32_nested_20261109';SPLIT=R/'models/evaluation_reset_20261109'
sp=importlib.util.spec_from_file_location('structure32_core',R/'models/category_normal_context/run_experiment.py');e=importlib.util.module_from_spec(sp);sp.loader.exec_module(e)
read=e.read;write=e.write;sha=e.sha
DROP=['category_past_share','category_history_count','logamt_vs_global_category_7d','peer__rel_category_1d','bc3_category_past_share_transition_context_z']

def split(scope,k,meta):
    if scope=='forward':return meta['fold']<k,meta['fold']==k
    z=np.load(SPLIT/'splits'/f'coverage_{k}.npz');return z['fit'],z['calibration']|z['score']

def weights(mask,category,y,month):
    d=pd.DataFrame(dict(category=category[mask],label=y[mask],month=month[mask]))
    size=d.groupby(['category','label','month'],sort=False).label.transform('size').to_numpy();d['base']=1/np.sqrt(size)
    g=d.groupby(['category','label'],sort=False);normalizer=g.base.transform('sum').to_numpy();ncy=g.label.transform('size').to_numpy()
    w=(d.base.to_numpy()*ncy/normalizer).astype('float32');d['weight']=w
    cells=d.groupby(['category','label','month'],sort=False).agg(n=('weight','size'),weight_sum=('weight','sum')).reset_index()
    groups=d.groupby(['category','label'],sort=False).agg(n=('weight','size'),weight_sum=('weight',lambda v:float(v.to_numpy(dtype='float64').sum()))).reset_index()
    np.testing.assert_allclose(groups.weight_sum,groups.n,rtol=1e-7,atol=1e-5)
    return w,dict(formula='w(row)=N(category,label)/(sum_observed_months sqrt(n_cell))*1/sqrt(n_cell); final float32 input.',n=len(w),minimum=float(w.min()),maximum=float(w.max()),effective_n=float(w.astype('float64').sum()**2/np.square(w.astype('float64')).sum()),sha256=hashlib.sha256(w.tobytes()).hexdigest(),class_mass={str(label):dict(n=int((d.label==label).sum()),weight_sum=float(w[d.label.to_numpy()==label].astype('float64').sum())) for label in [0,1]},category_label_mass=groups.to_dict('records'),cells=cells.to_dict('records'))

def prepare():
    if (H/'manifest.json').exists():check();return
    for name in ['runs','qa']:(H/name).mkdir(exist_ok=True)
    assert read(COVER/'qa/independent_final_audit.json')['all_passed']
    old=read(COVER/'protocol.json');p={n:old[n] for n in ['seed','categorical_features','xgboost_fixed','catboost_fixed','columns','features','sequence_names','stage2']}
    allfeatures=p['features']+p['sequence_names'];assert set(DROP)<=set(allfeatures)
    p['drop_group']=DROP;p['branches']={'balance':dict(balance=True,drop=False),'context_drop':dict(balance=False,drop=True),'joint':dict(balance=True,drop=True)}
    p['feature_sets']={name:[f for f in allfeatures if not (spec['drop'] and f in DROP)] for name,spec in p['branches'].items()}
    p.update(workers=5,threads=4,new_fits=30,reused_stage2_baselines=10,reused_teacher_fits=30,
        design='Original32 is2x2cell(0,0). Three stage2-only cells on forward5prefix and frozen coverage5outer. First-stage model/inputs/probabilities/thresholds/risks unchanged.',
        balance='Within each FIT category x label group, temper month mass from n_cell to sqrt(n_cell); preserve each category-label total in float arithmetic. No inverse-prevalence multiplication, no resampling, scale_pos_weight1.',
        calibration='Unweighted official utility. Forward threshold uses own earlier prefix probabilities only; coverage threshold uses own separate calibration role only. No test rates or target-quarter tuning.',
        group_scope='Drop only five direct second-stage category frequency/amount/transition context columns; original teacher still uses all original30, merchant and other behavioral category summaries remain. This is not whole-pipeline deletion of category information.',
        objectives='Keep old forward primary and coverage scores separate; no weighted scalar, no public-rank fitting. Report signed periods/mature/warmup and Pareto. Conflict does not auto-promote or veto.',
        stop='Finite3branches30fits. No HPO, new teacher training, other feature groups, test/prediction/Kaggle/push or native weights. Summarize only after all complete.',
        limitations='Adaptive historical development. Coverage is retrospective, not future holdout; label-support strata only descriptive. Weighting cannot invent missing normal support.')
    write(H/'protocol.json',p);paths=[Path(__file__),H/'protocol.json',COVER/'protocol.json',COVER/'manifest.json',COVER/'qa/independent_final_audit.json',COVER/'results.json',R/'models/sequence32_parameters/results.json',R/'models/sequence_strength_recency/features.npy',COVER/'category.npy',R/'models/xgb34_training_search/month.npy',R/'models/category_normal_context/run_experiment.py',R/'models/capacity_comparison/model_io.py',R/'models/core_baseline/run_core.py']
    paths += [Path(p['columns'][name]['path']) for name in p['features']]
    paths += [R/'models/block_feature_selection/columns'/f'{n}.npy' for n in ['ID','y','fold']]
    for k in range(5):
        paths += [COVER/'risks'/f'outer{k}.npy',SPLIT/'splits'/f'coverage_{k}.npz']
        for name in ['result.json','scores.npz','schema.json','native.json']:
            paths += [COVER/'runs'/f'stage2_{k}_0'/name,R/'models/sequence32_parameters/runs'/f'lambda5_{k+1}'/name]
    for branch in p['branches']:
        for scope in ['forward','coverage']:
            for k in (range(1,6) if scope=='forward' else range(5)):(H/'runs'/f'{branch}_{scope}_{k}').mkdir(exist_ok=True)
    meta=e.metadata();cat=np.load(COVER/'category.npy');months=np.load(R/'models/xgb34_training_search/month.npy');stats=[]
    for scope in ['forward','coverage']:
        for k in (range(1,6) if scope=='forward' else range(5)):
            mask,_=split(scope,k,meta);w,report=weights(mask,cat,meta['y'],months);stats.append(dict(scope=scope,k=k,**report))
    write(H/'qa/weight_preflight.json',dict(all_passed=True,fit_only=True,preserves_category_label_mass=True,uses_target_or_calibration_labels=False,scopes=stats))
    write(H/'manifest.json',dict(hashes={str(path.relative_to(R)):sha(path) for path in paths}))
    write(H/'qa/preflight.json',dict(all_passed=True,new_fits=30,drop_features=5,baseline32=True,teacher_fixed=True,feature_sizes={n:len(v) for n,v in p['feature_sets'].items()}))

def check():
    for path,d in read(H/'manifest.json')['hashes'].items():assert sha(R/path)==d,path

def frame(p,scope,k,branch):
    d=pd.DataFrame({n:np.load(p['columns'][n]['path'],mmap_mode='r') for n in p['features']},copy=False)
    seq=np.load(R/'models/sequence_strength_recency/features.npy' if scope=='forward' else COVER/'risks'/f'outer{k}.npy',mmap_mode='r')
    for i,n in enumerate(p['sequence_names']):d[n]=seq[:,i]
    return d[p['feature_sets'][branch]]

def validate(branch,scope,k):
    p=read(H/'protocol.json');meta=e.metadata();folder=H/'runs'/f'{branch}_{scope}_{k}';r=read(folder/'result.json');fit,target=split(scope,k,meta)
    for fn,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/fn)==r[key]
    assert r['parameters']==e.parameters(p,'xgboost',p['stage2']) and r['fit_n']==int(fit.sum());assert read(folder/'schema.json')['features']==p['feature_sets'][branch]
    native=read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
    for name in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:assert np.isclose(float(tree[name]),r['parameters'][name],rtol=1e-6)
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800 and int(native['generic_param']['seed'])==7406 and float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][target]);assert np.isfinite(z['score']).all() and ((z['score']>=0)&(z['score']<=1)).all()
    if p['branches'][branch]['balance']:
        w,_=weights(fit,np.load(COVER/'category.npy'),meta['y'],np.load(R/'models/xgb34_training_search/month.npy'));assert r['weight_sha256']==hashlib.sha256(w.tobytes()).hexdigest()
    else:assert r['weight_sha256'] is None
    return z['score']

def fit(branch,scope,k):
    folder=H/'runs'/f'{branch}_{scope}_{k}'
    if (folder/'result.json').exists():validate(branch,scope,k);return branch,scope,k,'reused'
    p=read(H/'protocol.json');meta=e.metadata();d=frame(p,scope,k,branch);mask,target=split(scope,k,meta);features=list(d.columns);schema=e.schema_for(d.loc[mask],features,p['categorical_features']);w=None
    if p['branches'][branch]['balance']:
        w,report=weights(mask,np.load(COVER/'category.npy'),meta['y'],np.load(R/'models/xgb34_training_search/month.npy'));write(folder/'weights.json',report)
    model=e.make_model(p,'xgboost',p['stage2'],features);start=time.perf_counter();model.fit(e.transform(d.loc[mask],schema,'xgboost'),meta['y'][mask],**({'sample_weight':w} if w is not None else {}));seconds=time.perf_counter()-start
    score=model.predict_proba(e.transform(d.loc[target],schema,'xgboost'))[:,1].astype('float64');np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target],score=score);write(folder/'schema.json',schema);write(folder/'native.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(branch=branch,scope=scope,k=k,fit_n=int(mask.sum()),parameters=e.parameters(p,'xgboost',p['stage2']),fit_seconds=seconds,weight_sha256=None if w is None else hashlib.sha256(w.tobytes()).hexdigest(),score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native.json')))
    validate(branch,scope,k);return branch,scope,k,'trained'

def metrics(y,flag):
    tp=int(((y==1)&flag).sum());fp=int(((y==0)&flag).sum());fn=int(((y==1)&~flag).sum());return dict(n=len(y),fraud=int(y.sum()),TP=tp,FP=fp,FN=fn,score=50*tp-100*fn-5*fp)

def choice(y,probs):
    c=e.select_threshold(y,probs);u,ix=np.unique(probs,return_inverse=True);g=np.bincount(ix,weights=np.where(y==1,150,-5),minlength=len(u));assert c['threshold_window_utility']==-100*int(y.sum())+max(0,int(np.cumsum(g[::-1]).max()));return c

def get(branch,scope,k,meta):
    if branch!='baseline':return validate(branch,scope,k)
    folder=R/'models/sequence32_parameters/runs'/f'lambda5_{k}' if scope=='forward' else COVER/'runs'/f'stage2_{k}_0'
    z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][split(scope,k,meta)[1]]);return z['score']

def summarize():
    check();p=read(H/'protocol.json');meta=e.metadata();months=np.load(R/'models/xgb34_training_search/month.npy');rows=[];monthly=[];saved={}
    for branch in ['baseline',*p['branches']]:
        forward={k:get(branch,'forward',k,meta) for k in range(1,6)};fflag=np.zeros(len(meta['ID']),bool);folds=[]
        for k in range(2,6):
            cal=(meta['fold']>=1)&(meta['fold']<k);c=choice(meta['y'][cal],np.concatenate([forward[j] for j in range(1,k)]));target=meta['fold']==k;fflag[target]=forward[k]>=c['threshold'];folds.append(dict(k=k,choice=c,metrics=metrics(meta['y'][target],fflag[target])))
        primary=metrics(meta['y'][meta['fold']>=3],fflag[meta['fold']>=3]);coverage=[];cflag=np.zeros(len(meta['ID']),bool)
        for k in range(5):
            z=np.load(SPLIT/'splits'/f'coverage_{k}.npz');_,target=split('coverage',k,meta);full=np.full(len(meta['ID']),np.nan);full[target]=get(branch,'coverage',k,meta);c=choice(meta['y'][z['calibration']],full[z['calibration']]);cflag[z['score']]=full[z['score']]>=c['threshold'];coverage.append(dict(outer=k,choice=c,metrics=metrics(meta['y'][z['score']],cflag[z['score']])))
        total=metrics(meta['y'],cflag);slices={}
        for label,mask in [('warmup',meta['fold']<2),('mature',meta['fold']>=2),('original_primary_months',meta['fold']>=3)]:slices[label]=metrics(meta['y'][mask],cflag[mask])
        for m in range(18):
            mask=months==m;monthly.append(dict(branch=branch,scope='coverage',month=m,**metrics(meta['y'][mask],cflag[mask])))
            if m>=6:monthly.append(dict(branch=branch,scope='forward',month=m,**metrics(meta['y'][mask],fflag[mask])))
        rows.append(dict(branch=branch,feature_n=32 if branch=='baseline' else len(p['feature_sets'][branch]),forward=primary,forward_folds=folds,coverage=total,coverage_folds=coverage,coverage_slices=slices));saved[branch]=(fflag,cflag)
    assert rows[0]['forward']['score']==261195 and rows[0]['coverage']['score']==506595
    for r in rows:
        r['forward_gain']=r['forward']['score']-261195;r['coverage_gain']=r['coverage']['score']-506595;r['forward_period_gains']=[f['metrics']['score']-b['metrics']['score'] for f,b in zip(r['forward_folds'][1:],rows[0]['forward_folds'][1:])];r['early_Q3_gain']=r['forward_folds'][0]['metrics']['score']-rows[0]['forward_folds'][0]['metrics']['score']
        r['coverage_mature_gain']=r['coverage_slices']['mature']['score']-rows[0]['coverage_slices']['mature']['score'];r['coverage_warmup_gain']=r['coverage_slices']['warmup']['score']-rows[0]['coverage_slices']['warmup']['score']
        r['dominated']=any(s['forward']['score']>=r['forward']['score'] and s['coverage']['score']>=r['coverage']['score'] and (s['forward']['score']>r['forward']['score'] or s['coverage']['score']>r['coverage']['score']) for s in rows)
    interactions={scope:rows[3][scope]['score']-rows[1][scope]['score']-rows[2][scope]['score']+rows[0][scope]['score'] for scope in ['forward','coverage']}
    write(H/'results.json',rows);write(H/'interaction_effects.json',dict(difference_in_differences=interactions,interpretation='Conditional interaction within this finite design, not independent statistical significance.'))
    pd.DataFrame(monthly).to_csv(H/'monthly.csv',index=False)
    write(H/'selected_models.json',dict(pareto=[r['branch'] for r in rows if not r['dominated']],concordant_improvements=[r['branch'] for r in rows if r['forward_gain']>=0 and r['coverage_gain']>=0 and (r['forward_gain']>0 or r['coverage_gain']>0)],production_adoption=False,public_champion=151190))
    np.savez_compressed(H/'decisions.npz',**{f'{name}_{scope}':arr.astype('int8') for name,pair in saved.items() for scope,arr in zip(['forward','coverage'],pair)})
    write(H/'qa/completion.json',dict(all_passed=True,new_fits=30,reused_baseline_fits=10,teacher_fixed=True,source_hashes=True,baseline_exact=True,independent_cost_curves=36))
    write(H/'progress.json',dict(status='complete',completed=30,total=30));print('COMPLETE',json.dumps([{k:r[k] for k in ['branch','forward','coverage','forward_gain','coverage_gain','forward_period_gains','coverage_mature_gain','coverage_warmup_gain','dominated']} for r in rows]),flush=True)

def main():
    prepare();check();lock=H/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        p=read(H/'protocol.json');jobs=[(n,scope,k) for n in p['branches'] for scope in ['forward','coverage'] for k in (range(1,6) if scope=='forward' else range(5))];done=0
        with ProcessPoolExecutor(max_workers=5) as pool:
            fs=[pool.submit(fit,*job) for job in jobs]
            for f in as_completed(fs):
                result=f.result();done+=1;write(H/'progress.json',dict(status='fitting',completed=done,total=30));print('FIT_COMPLETE',*result,flush=True)
        summarize()
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
