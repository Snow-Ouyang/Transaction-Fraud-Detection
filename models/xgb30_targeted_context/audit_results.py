"""Independently recompute candidate thresholds, selection and group confusion."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;R=P.parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def threshold(y,p):
 order=np.argsort(-p,kind='stable'); ps=p[order];ys=y[order];tp=np.cumsum(ys);fp=np.cumsum(1-ys); utility=150*tp-5*fp;ends=np.r_[ps[:-1]!=ps[1:],True];ind=np.flatnonzero(ends);gains=np.r_[0,utility[ind]];choice=int(np.argmax(gains));count=0 if choice==0 else int(ind[choice-1]+1)
 if count==0:return float(np.nextafter(1.,np.inf))
 if count==len(ps):return 0.
 t=float((ps[count-1]+ps[count])/2);return float(ps[count-1]) if t<=ps[count] else t
def main():
 state=read(P/'state.json');assert state['status']=='complete';ids=np.load(R/'models/block_feature_selection/columns/ID.npy');y=np.load(R/'models/block_feature_selection/columns/y.npy');fold=np.load(R/'models/block_feature_selection/columns/fold.npy');raw=pd.read_csv(R/'fraudTrain.csv',usecols=['ID','category','is_fraud']).set_index('ID').loc[ids];np.testing.assert_array_equal(raw.is_fraud,y);cats=raw.category.to_numpy();outer=fold>=3;counts=pd.DataFrame({'cat':cats[outer],'y':y[outer]}).groupby('cat').y.agg(['sum','count']);pure=set(counts.index[counts['sum']==counts['count']]);records=[];sources=[]; current=read(R/'configs/current30_inputs.json'); vocab_cache={}
 for planpath in sorted((P/'rounds').glob('round*_plan.json')):
  plan=read(planpath);n=plan['round'];results=read(P/'rounds'/f'round{n:03d}_results.json');assert len(results)==len(plan['candidates']); assert {x['added'] for x in results}=={x['added'] for x in plan['candidates']};b=plan['baseline_score']; scored=[]
  for candidate in plan['candidates']:
   result=next(x for x in results if x['added']==candidate['added']);jobs=candidate['jobs']; probs={}
   for j in jobs:
    folder=P/'runs'/j['run_id'];r=read(folder/'result.json');assert r['job']==j and r['fit_n']==int((fold<j['spec']['k']).sum()) and r['score_n']==int((fold==j['spec']['k']).sum());assert r['parameters']['scale_pos_weight']==1 and r['parameters']['n_jobs']==4
    for f,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json','native_sha256')]:assert sha(folder/f)==r[key]
    s=np.load(folder/'scores.npz');k=j['spec']['k'];np.testing.assert_array_equal(s['ID'],ids[fold==k]);assert np.isfinite(s['score']).all();probs[k]=s['score'];sources.append(str(folder))
    schema=read(folder/'schema.json');assert schema['features']==candidate['features']
    for col,levels in schema['categorical'].items():
     key=(col,k)
     if key not in vocab_cache:
      vals=np.load(current['columns'][col]['source']['path'],mmap_mode='r')[fold<k];vocab_cache[key]=sorted(set(vals.astype(str)))
     assert levels==vocab_cache[key]
    native=read(folder/'native_parameters.json')['learner'];tree=native['gradient_booster']['tree_train_param']; assert int(tree['max_depth'])==5 and np.isclose(float(tree['reg_lambda']),10) and np.isclose(float(tree['min_child_weight']),1) and np.isclose(float(tree['learning_rate']),.05);assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800 and float(native['objective']['reg_loss_param']['scale_pos_weight'])==1 and int(native['generic_param']['seed'])==7406
   total=0
   for k in (3,4,5):
    mask=np.isin(fold,range(1,k));cal=np.concatenate([probs[i] for i in range(1,k)]);thr=threshold(y[mask],cal);stored=next(x for x in result['folds'] if x['outer_block']==k);assert np.isclose(thr,stored['threshold_choice']['threshold'],rtol=0,atol=1e-15)
    ix=fold==k;yy=y[ix];pred=probs[k]>=thr; cat=cats[ix]
    for group,g in [('all',np.ones(len(yy),dtype=bool)),('fraud_only_outer_sample',np.isin(cat,list(pure))),('other_outer_categories',~np.isin(cat,list(pure)))]:
     tp=int(((yy==1)&pred&g).sum());fp=int(((yy==0)&pred&g).sum());fn=int(((yy==1)&(~pred)&g).sum());tn=int(((yy==0)&(~pred)&g).sum());score=50*tp-100*fn-5*fp;records.append(dict(round=n,added=candidate['added'],block=k,group=group,n=int(g.sum()),TP=tp,TN=tn,FP=fp,FN=fn,score=score))
     if group=='all':total+=score;assert score==stored['metrics']['utility']
   assert total==result['pooled']['utility'] and total-b==result['gain'];scored.append((candidate['added'],total-b))
  best=max(scored,key=lambda x:x[1]);assert results[0]['added']==best[0] and results[0]['gain']==best[1]
  if n<len(state['accepted']):assert best[1]>0 and state['accepted'][n]['feature']==best[0] and state['accepted'][n]['gain']==best[1]
  else:assert best[1]<=0 and state['reason']=='no_positive_gain'
 pd.DataFrame(records).to_csv(P/'group_metrics.csv',index=False);out=dict(all_passed=True,rounds=len(list((P/'rounds').glob('round*_plan.json'))),audited_fits=len(sources),accepted=state['accepted'],stop_reason=state['reason'],retrospective_grouping_only=True,no_test=True);(P/'qa/post_run_audit.json').write_text(json.dumps(out,indent=2)+'\n');print('POST_RUN_AUDIT_PASSED',json.dumps(out),flush=True)
if __name__=='__main__':main()
