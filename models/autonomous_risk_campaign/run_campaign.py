"""Time-bounded local research: risk sources, families, conditional pruning/HPO."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import importlib.util, json, hashlib, os, time, traceback
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('campaign_core',ROOT/'models/category_normal_context/run_experiment.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
read=e.read;write=e.write;sha=e.sha
P=None

def now(): return pd.Timestamp.now(tz='UTC')
def initialize():
    global P
    P=read(HERE/'protocol.json')

def identifier(candidate):
    return hashlib.sha256(json.dumps(candidate,sort_keys=True).encode()).hexdigest()[:20]

def prepare():
    HERE.mkdir(exist_ok=True)
    for name in ['runs','qa','rounds']:(HERE/name).mkdir(exist_ok=True)
    if (HERE/'protocol.json').exists(): initialize();return
    old=read(ROOT/'models/sequence32_parameters/protocol.json')
    p={key:old[key] for key in ['features','columns','categorical_features','config','xgboost_fixed','seed']}
    p.update(start_utc='2026-11-07T17:00:32Z',dispatch_deadline='2026-11-07T18:30:32Z',hard_deadline='2026-11-07T18:50:32Z',workers=5,
        design='First-stage peer risk alternatives and LightGBM; up to5 strict-positive full single-drop rounds; fixed20config second-stage screen; conditional further drops until time deadline. No incomplete branch scoring.',
        limits='First-stage historical inputs frozen, whole same-second excluded for new risk histories; no official test, submission, public lookup, push or model-weight archive. Repeated local development. Time cutoff overrides queued jobs.',
        official_score='50TP-100FN-5FP; main pooled2024Q4/2025Q1/2025Q2; thresholds use earlier prefixes only')
    meta=e.metadata();ownp=np.full(len(meta['ID']),np.nan);ownt=ownp.copy();peerp=ownp.copy();peert=ownp.copy()
    base=read(ROOT/'models/category_normal_context/protocol.json')['baseline']
    paths=[Path(__file__),ROOT/'models/category_normal_context/run_experiment.py',ROOT/'models/sequence_strength_recency/features.npy']
    for job in base['jobs']:
        k=job['spec']['k'];folder=ROOT/'models/xgb29_behavior_campaign/runs'/job['run_id'];r=read(folder/'result.json');assert sha(folder/'scores.npz')==r['score_sha256']
        a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],meta['ID'][meta['fold']==k]);ownp[meta['fold']==k]=a['score'];paths+=[folder/'scores.npz',folder/'result.json']
        folder=ROOT/'models/model_complementarity/runs'/f'prefix{k}';r=read(folder/'result.json');assert sha(folder/'scores.npz')==r['score_sha256']
        a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],meta['ID'][meta['fold']==k]);peerp[meta['fold']==k]=a['score'];paths+=[folder/'scores.npz',folder/'result.json']
    for k in range(2,6):
        mask=(meta['fold']>=1)&(meta['fold']<k)
        ownt[meta['fold']==k]=e.select_threshold(meta['y'][mask],ownp[mask])['threshold']
        peert[meta['fold']==k]=e.select_threshold(meta['y'][mask],peerp[mask])['threshold']
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','cc_num','unix_time'],dtype={'cc_num':'string'}).set_index('ID').loc[meta['ID']].reset_index()
    times=raw.unix_time.to_numpy();out=np.full((len(raw),4),np.nan,dtype='float32')
    def aggregate(indices,probability,threshold):
        tt=times[indices];end=np.searchsorted(tt,tt,side='left');start=np.maximum(np.searchsorted(tt,tt-86400,side='left'),end-10)
        maximum=np.full(len(indices),np.nan);age=maximum.copy()
        for offset in range(1,11):
            prior=end-offset;current=np.flatnonzero(prior>=start);prior=prior[current];known=np.isfinite(probability[indices[prior]])&np.isfinite(threshold[indices[prior]])
            current=current[known];prior=prior[known];ratio=probability[indices[prior]]/threshold[indices[prior]]
            maximum[current]=np.fmax(maximum[current],np.log1p(ratio));flag=ratio>=1
            age[current[flag]]=np.fmin(age[current[flag]],np.log1p(tt[current[flag]]-tt[prior[flag]]))
        return np.column_stack([maximum,age]).astype('float32')
    mixed=np.fmax(ownp/ownt,peerp/peert);ones=np.ones(len(raw));baseline=np.load(ROOT/'models/sequence_strength_recency/features.npy')
    for ix in raw.groupby('cc_num',sort=False).indices.values():
        ix=np.asarray(ix)[np.argsort(times[ix],kind='stable')]
        np.testing.assert_array_equal(aggregate(ix,ownp,ownt),baseline[ix])
        out[ix,:2]=aggregate(ix,peerp,peert);out[ix,2:]=aggregate(ix,mixed,ones)
    np.save(HERE/'risk_sources.npy',out)
    # Literal sampled independent history checks.
    for i in np.random.default_rng(7406).choice(np.flatnonzero(meta['fold']>=3),40,replace=False):
        prior=np.flatnonzero(raw.cc_num.eq(raw.cc_num.iloc[i]).to_numpy()&(times<times[i]))[-10:];prior=prior[times[prior]>=times[i]-86400]
        for offset,pr,th in [(0,peerp,peert),(2,mixed,ones)]:
            known=[j for j in prior if np.isfinite(pr[j]) and np.isfinite(th[j])]
            expected=[max([np.log1p(pr[j]/th[j]) for j in known],default=np.nan),min([np.log1p(times[i]-times[j]) for j in known if pr[j]>=th[j]],default=np.nan)]
            np.testing.assert_allclose(out[i,offset:offset+2],expected,rtol=1e-6,atol=1e-6,equal_nan=True)
    p['extra']={name:dict(path=str(ROOT/'models/sequence_strength_recency/features.npy'),index=i) for i,name in enumerate(['own_risk','own_age'])}
    p['extra'].update({name:dict(path=str(HERE/'risk_sources.npy'),index=i) for i,name in enumerate(['peer_risk','peer_age','either_risk','either_age'])})
    write(HERE/'protocol.json',p);initialize()
    paths += [HERE/'protocol.json',HERE/'risk_sources.npy',ROOT/'fraudTrain.csv']+[Path(p['columns'][name]['path']) for name in p['features']]
    paths += [ROOT/'models/block_feature_selection/columns'/f'{name}.npy' for name in ['ID','y','fold']]
    write(HERE/'manifest.json',dict(hashes={str(path.relative_to(ROOT)):sha(path) for path in paths}))
    config=dict(p['config']);config.pop('id',None);config['reg_lambda']=5
    baseline=dict(family='xgb',features=p['features']+['own_risk','own_age'],config=config)
    baseline_result=read(ROOT/'models/sequence32_parameters/results.json')
    baseline_result=next(row for row in baseline_result if row['name']=='lambda5')
    folders={str(k):str(ROOT/'models/sequence32_parameters/runs'/f'lambda5_{k}') for k in range(1,6)}
    write(HERE/'baseline.json',dict(candidate=baseline,score=261195,folders=folders,source_metrics=baseline_result))
    write(HERE/'state.json',dict(status='running',phase='risk_sources',best=read(HERE/'baseline.json'),round=0,completed=[]))
    write(HERE/'qa/preflight.json',dict(all_passed=True,own_risk_bitwise=True,independent_history_points=80,no_official_test=True))

def frame(candidate):
    data={}
    for name in candidate['features']:
        if name in P['extra']:
            descriptor=P['extra'][name];data[name]=np.load(descriptor['path'],mmap_mode='r')[:,descriptor['index']]
        else:data[name]=np.load(P['columns'][name]['path'],mmap_mode='r')
    return pd.DataFrame(data,copy=False)

def validate(candidate,k,folder):
    meta=e.metadata();r=read(folder/'result.json');a=np.load(folder/'scores.npz')
    assert r['candidate']==candidate and r['k']==k and r['fit_n']==int((meta['fold']<k).sum())
    for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/name)==r[key]
    assert read(folder/'schema.json')['features']==candidate['features']
    np.testing.assert_array_equal(a['ID'],meta['ID'][meta['fold']==k]);assert np.isfinite(a['score']).all() and np.all((a['score']>=0)&(a['score']<=1))
    native=read(folder/'native.json')
    if candidate['family']=='xgb':
        tree=native['learner']['gradient_booster']['tree_train_param']
        for key in ['max_depth','reg_lambda','learning_rate','min_child_weight','subsample','colsample_bytree']:
            expected=candidate['config'].get(key,P['xgboost_fixed'].get(key));assert np.isclose(float(tree[key]),float(expected),rtol=1e-6)
        assert int(native['learner']['gradient_booster']['gbtree_model_param']['num_trees'])==candidate['config']['n_estimators']
        assert float(native['learner']['objective']['reg_loss_param']['scale_pos_weight'])==candidate['config'].get('scale_pos_weight',1)
    else:
        assert native['current_iteration']==candidate['config']['n_estimators'] and native['num_features']==len(candidate['features'])
        for key,value in candidate['config'].items():assert native['params'][key]==value
    return a['score']

def fit(candidate,k):
    folder=HERE/'runs'/identifier(candidate)/str(k);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():validate(candidate,k,folder);return str(folder)
    meta=e.metadata();mask=meta['fold']<k;target=meta['fold']==k;data=frame(candidate)
    schema=e.schema_for(data.loc[mask],candidate['features'],P['categorical_features'])
    x=e.transform(data.loc[mask],schema,'xgboost');xt=e.transform(data.loc[target],schema,'xgboost')
    if candidate['family']=='xgb':model=e.make_model(P,'xgboost',candidate['config'],candidate['features'])
    else:model=LGBMClassifier(**candidate['config'],objective='binary',random_state=7406,n_jobs=4,verbosity=-1,deterministic=True,force_col_wise=True)
    start=time.perf_counter();model.fit(x,meta['y'][mask]);seconds=time.perf_counter()-start
    score=model.predict_proba(xt)[:,1].astype('float64')
    if candidate['family']=='xgb':native=json.loads(model.get_booster().save_config())
    else:native=dict(params=model.get_params(),current_iteration=model.booster_.current_iteration(),num_features=model.booster_.num_feature())
    np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target],score=score);write(folder/'schema.json',schema);write(folder/'native.json',native)
    write(folder/'result.json',dict(candidate=candidate,k=k,fit_n=int(mask.sum()),seconds=seconds,score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native.json')))
    validate(candidate,k,folder);return str(folder)

def score(candidate,folders):
    meta=e.metadata();prob={k:validate(candidate,k,Path(folders[str(k)])) for k in range(1,6)};folds=[]
    for k in [2,3,4,5]:
        mask=(meta['fold']>=1)&(meta['fold']<k);cal=np.concatenate([prob[j] for j in range(1,k)]);cy=meta['y'][mask]
        choice=e.select_threshold(cy,cal);unique,inverse=np.unique(cal,return_inverse=True);gains=np.bincount(inverse,weights=np.where(cy==1,150,-5),minlength=len(unique))
        assert choice['threshold_window_utility']==-100*int(cy.sum())+max(0,int(np.cumsum(gains[::-1]).max()))
        metric=e.evaluate(meta['y'][meta['fold']==k],prob[k],choice['threshold']);folds.append(dict(k=k,choice=choice,metrics=metric))
    return dict(candidate=candidate,score=sum(f['metrics']['utility'] for f in folds[1:]),TP=sum(f['metrics']['TP'] for f in folds[1:]),FP=sum(f['metrics']['FP'] for f in folds[1:]),FN=sum(f['metrics']['FN'] for f in folds[1:]),folds=folds,folders=folders)

def batch(candidates,label):
    unique={identifier(c):c for c in candidates};jobs=[]
    for key,candidate in unique.items():
        for k in range(1,6):
            folder=HERE/'runs'/key/str(k)
            if (folder/'result.json').exists():validate(candidate,k,folder)
            else:folder.mkdir(parents=True,exist_ok=True);jobs.append((candidate,k))
    iterator=iter(jobs);running={};exhausted=False
    with ProcessPoolExecutor(max_workers=5,initializer=initialize) as pool:
        while True:
            while len(running)<5 and not exhausted and now()<pd.Timestamp(P['dispatch_deadline']):
                item=next(iterator,None)
                if item is None:exhausted=True;break
                running[pool.submit(fit,*item)]=item
            if not running:break
            done,_=wait(running,timeout=20,return_when=FIRST_COMPLETED)
            for future in done:
                folder=future.result();running.pop(future);print('FIT_COMPLETE',label,folder,flush=True)
                write(HERE/'progress.json',dict(phase=label,fit_records=len(list((HERE/'runs').glob('*/*/result.json'))),utc=now().isoformat()))
    rows=[]
    for key,candidate in unique.items():
        folders={str(k):str(HERE/'runs'/key/str(k)) for k in range(1,6)}
        if all((Path(folder)/'result.json').exists() for folder in folders.values()):rows.append(score(candidate,folders))
    write(HERE/'rounds'/f'{label}.json',rows)
    return rows

def promote(rows,state,label):
    old=state['best']['score'];winner=max([state['best'],*rows],key=lambda r:r['score']);state['best']=winner
    state['completed'].append(dict(label=label,candidates=len(rows),old_score=old,best_score=winner['score']))
    write(HERE/'state.json',state);print('BATCH_QA_COMPLETE',label,old,winner['score'],flush=True)

def pruning(state,prefix,rounds):
    for iteration in range(rounds):
        if now()>=pd.Timestamp(P['dispatch_deadline']):return
        base=state['best']['candidate'];features=base['features']
        candidates=[dict(base,features=[name for name in features if name!=removed]) for removed in features]
        rows=batch(candidates,f'{prefix}{iteration}');before=state['best']['score'];promote(rows,state,f'{prefix}{iteration}')
        if len(rows)<len(candidates) or state['best']['score']<=before:return

def finish(state):
    initialize()
    for path,digest in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==digest,path
    audited=0
    for path in (HERE/'rounds').glob('*.json'):
        for result in read(path):
            actual=score(result['candidate'],result['folders']);assert actual==result;audited+=1
    best=state['best']
    if best['score']>261195:assert score(best['candidate'],best['folders'])==best
    state.update(status='complete',ended_utc=now().isoformat());write(HERE/'state.json',state);write(HERE/'selected_model.json',best)
    elapsed=(now()-pd.Timestamp(P['start_utc'])).total_seconds()/60
    fits=len(list((HERE/'runs').glob('*/*/result.json')))
    write(HERE/'qa/completion.json',dict(all_passed=True,completed_candidate_audits=audited,new_fits=fits,elapsed_minutes=elapsed,source_hashes=True,best_score=best['score'],gain=best['score']-261195,no_official_test=True))
    lines=['# 自主风险模型研究最终结果','',f'本地基线261195，当前研究最高{best["score"]}，增量{best["score"]-261195:+d}。完成{fits}次新拟合，{audited}个完整候选复核，耗时{elapsed:.1f}分钟。','', '## 阶段结果','', '|阶段|完整候选数|阶段前最高|阶段后最高|','|---|---:|---:|---:|']
    for row in state['completed']:lines.append(f"|{row['label']}|{row['candidates']}|{row['old_score']}|{row['best_score']}|")
    lines+=['','最高候选参数和有序输入见selected_model.json。阈值、逐期TP/FP/FN和概率来源也保存在该文件；全部候选见rounds。','', '原公开151190方案保留。当前结果来自反复使用的本地开发时期，公开和隐藏榜结果未知。没有读取官方test、生成提交、上传查分、push或保存原生模型权重。']
    (HERE/'FINAL.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('CAMPAIGN_COMPLETE',best['score'],fits,elapsed,flush=True)

def main():
    prepare();initialize();lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        state=read(HERE/'state.json')
        if state['status']=='complete':return
        base=state['best']['candidate'];own=P['features']+['own_risk','own_age'];peer=P['features']+['peer_risk','peer_age'];either=P['features']+['either_risk','either_age'];both=own+['peer_risk','peer_age']
        if not state['completed']:
            candidates=[]
            for features in [P['features'],own,peer,either,both]:
                for leaves in [31,63]:candidates.append(dict(family='lgb',features=features,config=dict(num_leaves=leaves,n_estimators=800,learning_rate=.05,reg_lambda=5.,min_child_samples=20,max_bin=255)))
            for features in [peer,either,both]:candidates.append(dict(base,features=features))
            promote(batch(candidates,'sources_families'),state,'sources_families')
        pruning(state,'drop_a_',5)
        if now()<pd.Timestamp(P['dispatch_deadline']):
            base=state['best']['candidate'];candidates=[]
            if base['family']=='xgb':patches=[dict(max_depth=d,reg_lambda=l,min_child_weight=c) for d in [4,5,6] for l in [3,5,10] for c in [1,3]]
            else:patches=[dict(num_leaves=l,reg_lambda=r,min_child_samples=c) for l in [15,31,63] for r in [3.,10.,30.] for c in [20,60]]
            patches += [dict(n_estimators=1200,learning_rate=.03333333333333333),dict(n_estimators=600,learning_rate=.06)]
            for patch in patches:candidates.append(dict(base,config={**base['config'],**patch}))
            promote(batch(candidates,'capacity'),state,'capacity')
        pruning(state,'drop_b_',5)
        # If time remains, add/drop source channels conditionally on the actually measured winner.
        for iteration in range(8):
            if now()>=pd.Timestamp(P['dispatch_deadline']):break
            base=state['best']['candidate'];candidates=[]
            for group in [['own_risk','own_age'],['peer_risk','peer_age'],['either_risk','either_age']]:
                features=list(dict.fromkeys(base['features']+group))
                if features!=base['features']:candidates.append(dict(base,features=features))
            before=state['best']['score'];promote(batch(candidates,f'channels{iteration}'),state,f'channels{iteration}')
            pruning(state,f'drop_c{iteration}_',3)
            if state['best']['score']<=before:break
        finish(state)
    except Exception:
        write(HERE/'failure.json',dict(traceback=traceback.format_exc(),utc=now().isoformat(),successful_checkpoints_preserved=True));raise
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
