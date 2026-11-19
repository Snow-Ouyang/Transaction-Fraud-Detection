"""Fixed XGB30 + peer46, matched expanding-prefix complementarity experiment."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, hashlib, sys, time, os
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'models/core_baseline/.deps'))
from catboost import CatBoostClassifier, Pool

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def meta():
    p=ROOT/'models/block_feature_selection/columns'
    return tuple(np.load(p/f'{x}.npy') for x in ['ID','y','fold'])
def metrics(y,d):
    tp=int(np.sum((y==1)&d));fp=int(np.sum((y==0)&d));fn=int(np.sum((y==1)&~d));tn=int(np.sum((y==0)&~d))
    return dict(n=len(y),TP=tp,FP=fp,FN=fn,TN=tn,score=50*tp-100*fn-5*fp)
def threshold(y,p):
    order=np.argsort(-p,kind='stable');q=p[order];z=y[order]
    ends=np.r_[np.flatnonzero(q[:-1]!=q[1:]),len(q)-1]
    scores=np.r_[0,np.cumsum(np.where(z==1,150,-5),dtype='int64')[ends]]-100*int(y.sum())
    best=int(np.argmax(scores));n=0 if best==0 else int(ends[best-1]+1)
    if n==0:t=float(np.nextafter(1.,np.inf))
    elif n==len(q):t=0.
    else:
        t=float((q[n-1]+q[n])/2)
        if t<=q[n]:t=float(q[n-1])
    assert metrics(y,p>=t)['score']==int(scores[best])
    return dict(threshold=t,calibration_score=int(scores[best]),flags=n)
def prepare():
    for d in ['runs','qa']:(HERE/d).mkdir(parents=True,exist_ok=True)
    if (HERE/'manifest.json').exists():check();return
    protocol=read(ROOT/'outputs/submission_teammate46_20261029/protocol.json')
    fm=read(ROOT/'models/teammate_exact_lofo/feature_manifest.json')
    own=read(ROOT/'models/xgb30_small_retune/selected_model.json')['model']
    ids,y,fold=meta();assert len(ids)==1402996 and len(np.unique(ids))==len(ids)
    assert len(protocol['features'])==46 and len(own['features'])==30
    p=dict(peer_features=protocol['features'],peer_params={**protocol['model'],'thread_count':4},
           columns={f:fm['columns'][f] for f in protocol['features']},own=own,
           weights=[0.,.1,.25,.5,.75,.9,1.],weight_meaning='XGB fraction of arithmetic probability blend',
           primary_weight=.5,outer_blocks=[3,4,5],prefixes=[1,2,3,4,5],workers=5,threads=4,
           calibration='Each outer k uses prefix1..k-1 only; no outer labels for thresholds or adaptive weights',
           adaptive='choose highest earlier calibration score; ties prefer higher XGB weight',
           scope='5 peer46 fits, reuse 5 XGB30 probabilities; no features/HPO/test/submission/weights',
           limitations='Historical repeatedly selected development; peer same-second earlier-row histories preserved; not independent holdout. Fixed-weight outer winner descriptive only.')
    paths=[Path(__file__),ROOT/'outputs/submission_teammate46_20261029/protocol.json',ROOT/'models/teammate_exact_lofo/feature_manifest.json',ROOT/'models/xgb30_small_retune/selected_model.json']
    paths += [ROOT/'models/block_feature_selection/columns'/f'{x}.npy' for x in ['ID','y','fold']]
    for f,c in p['columns'].items():
        path=Path(c['path']);a=np.load(path,mmap_mode='r');assert len(a)==len(ids);paths.append(path)
    for j in own['jobs']:
        folder=ROOT/'models/xgb29_behavior_campaign/runs'/j['run_id'];r=read(folder/'result.json');a=np.load(folder/'scores.npz')
        assert sha(folder/'scores.npz')==r['score_sha256'];np.testing.assert_array_equal(a['ID'],ids[fold==j['spec']['k']])
        assert j['features']==own['features'] and r['fit_n']==int((fold<j['spec']['k']).sum())
        paths += [folder/f for f in ['result.json','scores.npz','schema.json','native_parameters.json']]
    for k in p['prefixes']:(HERE/'runs'/f'prefix{k}').mkdir(exist_ok=True)
    write(HERE/'protocol.json',p);paths.append(HERE/'protocol.json')
    write(HERE/'manifest.json',dict(hashes={str(x.relative_to(ROOT)):sha(x) for x in paths}))
    write(HERE/'qa/preflight.json',dict(all_passed=True,new_fits=5,reused_fits=5,rows=len(ids),peer_inputs=46,xgb_inputs=30,no_official_test=True))
def check():
    for f,h in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/f)==h,f
def validate(k):
    p=read(HERE/'protocol.json');ids,y,fold=meta();f=HERE/'runs'/f'prefix{k}';r=read(f/'result.json');a=np.load(f/'scores.npz')
    assert r['k']==k and r['features']==p['peer_features'] and r['parameters']==p['peer_params']
    assert r['fit_n']==int((fold<k).sum()) and r['score_n']==int((fold==k).sum())
    assert r['fit_ID_sha256']==hashlib.sha256(ids[fold<k].tobytes()).hexdigest()
    assert sha(f/'scores.npz')==r['score_sha256'] and sha(f/'native_parameters.json')==r['native_sha256']
    n=read(f/'native_parameters.json');assert n['depth']==8 and n['iterations']==800 and n['random_seed']==42 and n['l2_leaf_reg']==3 and not n['has_time']
    assert n.get('class_weights',[])==[] and r['tree_count']==800
    np.testing.assert_array_equal(a['ID'],ids[fold==k]);assert np.isfinite(a['score']).all() and np.all((a['score']>=0)&(a['score']<=1))
    return a['score']
def fit(k):
    f=HERE/'runs'/f'prefix{k}'
    if (f/'result.json').exists():validate(k);return k,'reused'
    p=read(HERE/'protocol.json');ids,y,fold=meta();features=p['peer_features'];cats=[x for x in features if p['columns'][x]['categorical']]
    frame=pd.DataFrame({c:np.load(p['columns'][c]['path'],mmap_mode='r') for c in features},copy=False)
    model=CatBoostClassifier(**p['peer_params']);start=time.perf_counter()
    model.fit(Pool(frame.loc[fold<k,features],y[fold<k],cat_features=cats));seconds=time.perf_counter()-start
    prob=model.predict_proba(Pool(frame.loc[fold==k,features],cat_features=cats))[:,1]
    np.savez_compressed(f/'scores.npz',ID=ids[fold==k],score=prob);write(f/'native_parameters.json',model.get_all_params())
    write(f/'result.json',dict(k=k,features=features,parameters=p['peer_params'],constructor=model.get_params(),tree_count=model.tree_count_,fit_n=int((fold<k).sum()),score_n=int((fold==k).sum()),fit_ID_sha256=hashlib.sha256(ids[fold<k].tobytes()).hexdigest(),score_sha256=sha(f/'scores.npz'),native_sha256=sha(f/'native_parameters.json'),fit_seconds=seconds))
    validate(k);return k,'trained'
def load():
    p=read(HERE/'protocol.json');ids,y,fold=meta();xp={};cp={}
    for j in p['own']['jobs']:
        k=j['spec']['k'];a=np.load(ROOT/'models/xgb29_behavior_campaign/runs'/j['run_id']/'scores.npz');np.testing.assert_array_equal(a['ID'],ids[fold==k]);xp[k]=a['score']
    for k in range(1,6):cp[k]=validate(k)
    return p,ids,y,fold,xp,cp
def summarize():
    check();p,ids,y,fold,xp,cp=load();rows=[];decisions={};adaptive=[]
    for w in p['weights']:
        fs=[];ds=[]
        for k in p['outer_blocks']:
            cal=np.concatenate([w*xp[j]+(1-w)*cp[j] for j in range(1,k)])
            cy=y[(fold>=1)&(fold<k)];t=threshold(cy,cal);prob=w*xp[k]+(1-w)*cp[k];d=prob>=t['threshold']
            fs.append(dict(k=k,**t,**metrics(y[fold==k],d)));ds.append(d)
        d=np.concatenate(ds);decisions[w]=d;rows.append(dict(xgb_weight=w,folds=fs,pooled=metrics(y[fold>=3],d)))
    byweight={r['xgb_weight']:r for r in rows}
    for k in p['outer_blocks']:
        best=max(rows,key=lambda r:(next(f['calibration_score'] for f in r['folds'] if f['k']==k),r['xgb_weight']))
        w=best['xgb_weight'];t=next(f for f in best['folds'] if f['k']==k)['threshold'];d=w*xp[k]+(1-w)*cp[k]>=t
        adaptive.append(dict(k=k,xgb_weight=w,threshold=t,**metrics(y[fold==k],d)))
    yy=y[fold>=3];xd=decisions[1.];cd=decisions[0.];xpall=np.concatenate([xp[k] for k in p['outer_blocks']]);cpall=np.concatenate([cp[k] for k in p['outer_blocks']])
    cells=[]
    for a in [False,True]:
        for b in [False,True]:
            m=(xd==a)&(cd==b);cells.append(dict(xgb_flag=a,peer_flag=b,n=int(m.sum()),fraud=int(yy[m].sum()),normal=int((yy[m]==0).sum())))
    overlaps=dict(both_FN=int(((yy==1)&~xd&~cd).sum()),xgb_FN_fixed_by_peer=int(((yy==1)&~xd&cd).sum()),peer_FN_fixed_by_xgb=int(((yy==1)&xd&~cd).sum()),both_FP=int(((yy==0)&xd&cd).sum()),xgb_FP_rejected_by_peer=int(((yy==0)&xd&~cd).sum()),peer_FP_rejected_by_xgb=int(((yy==0)&~xd&cd).sum()),decision_disagreements=int((xd!=cd).sum()))
    correlations={str(label):float(np.corrcoef(xpall[yy==label],cpall[yy==label])[0,1]) for label in [0,1]}
    diagnostic=dict(AND=metrics(yy,xd&cd),OR=metrics(yy,xd|cd),unattainable_oracle=metrics(yy,np.where(xd==cd,xd,yy.astype(bool))))
    for r in rows:r['gain_vs_xgb']=r['pooled']['score']-byweight[1.]['pooled']['score'];r['period_gains_vs_xgb']=[f['score']-b['score'] for f,b in zip(r['folds'],byweight[1.]['folds'])]
    assert byweight[1.]['pooled']['score']==260755
    for actual,old in zip(byweight[1.]['folds'],p['own']['folds']):assert actual['score']==old['metrics']['utility'] and actual['threshold']==old['threshold_choice']['threshold']
    ad=dict(score=sum(f['score'] for f in adaptive),TP=sum(f['TP'] for f in adaptive),FP=sum(f['FP'] for f in adaptive),FN=sum(f['FN'] for f in adaptive),folds=adaptive)
    result=dict(status='complete',fixed_weight_results=rows,adaptive_prior_only=ad,cells=cells,overlap=overlaps,class_conditional_probability_pearson=correlations,decision_rules_diagnostic=diagnostic,primary='equal probability average fixed before fitting',limitations=p['limitations'],new_public_score=None)
    write(HERE/'results.json',result)
    write(HERE/'qa/verification.json',dict(all_passed=True,peer_fits=5,own_reused=5,own_baseline_exact=True,source_hashes=True,IDs_exact=True,prior_only_calibration=True,all_tie_groups=True,parameters_verified=True))
    lines=['# XGB30与队友46项模型互补分析','', '同五个严格前推节点；共同2024Q4/2025Q1/2025Q2，阈值只用更早预测。新增队友5拟合，XGB5拟合复用。','', '|XGB权重|score|相对XGB|逐期增量|FP|FN|','|---:|---:|---:|---|---:|---:|']
    for r in rows:lines.append(f"|{r['xgb_weight']}|{r['pooled']['score']}|{r['gain_vs_xgb']:+d}|{r['period_gains_vs_xgb']}|{r['pooled']['FP']}|{r['pooled']['FN']}|")
    lines+=['',f"预先固定50:50为主要融合对照；仅用更早校准分数选权重的流程score={ad['score']}，各期XGB权重={[f['xgb_weight'] for f in adaptive]}。外层排名最高的固定比例是探索结果，不能视作独立验证。",'', '错误重叠：`'+json.dumps(overlaps,ensure_ascii=False)+'`。','', 'AND/OR是固定阈值决策规则；oracle使用真实标签选择分歧样本，只有诊断意义，不能部署。', '', p['limitations'], '', '未读取官方test，未生成提交、上传查分、push或保存原生权重；旧消融保持暂停。']
    write(HERE/'completion.json',dict(status='complete',new_fits=5,qa_passed=True))
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('COMPLETE',json.dumps(dict(own=byweight[1.]['pooled'],peer=byweight[0.]['pooled'],equal=byweight[.5]['pooled'],overlap=overlaps,adaptive=ad),ensure_ascii=False),flush=True)
def main():
    prepare();check();lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        with ProcessPoolExecutor(max_workers=5) as pool:
            for f in as_completed([pool.submit(fit,k) for k in range(1,6)]):print('FIT_COMPLETE',*f.result(),flush=True)
        summarize()
    finally:lock.unlink(missing_ok=True)
if __name__=='__main__':main()
