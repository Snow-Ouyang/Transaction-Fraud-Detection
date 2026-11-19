"""Independent label-isolation, costs, vocabularies and history audit."""
from pathlib import Path
import importlib.util,json,hashlib
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent;R=H.parents[1];S=R/'models/evaluation_reset_20261109'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def metric(y,flag):
    tp=int(((y==1)&flag).sum());fp=int(((y==0)&flag).sum());fn=int(((y==1)&~flag).sum());tn=int(((y==0)&~flag).sum());return dict(n=len(y),fraud=int(y.sum()),TP=tp,FP=fp,FN=fn,TN=tn,score=50*tp-100*fn-5*fp)
def curve(y,p,t):
    u,ix=np.unique(p,return_inverse=True);g=np.bincount(ix,weights=np.where(y==1,150,-5),minlength=len(u));best=-100*int(y.sum())+max(0,int(np.cumsum(g[::-1]).max()));actual=int(np.where(y==1,np.where(p>=t,50,-100),np.where(p>=t,-5,0)).sum());assert actual==best;return actual

def main():
    p=read(H/'protocol.json');r=read(H/'results.json');risk_report=read(H/'qa/nested_risk_features.json');meta={n:np.load(R/'models/block_feature_selection/columns'/f'{n}.npy',mmap_mode='r') for n in ['ID','y','fold']};N=len(meta['ID']);vocab_checks=0;curves=0
    for path,d in read(H/'manifest.json')['hashes'].items():assert sha(R/path)==d,path
    pooled=np.load(H/'coverage_predictions.npz')
    for outer in range(5):
        z=np.load(S/'splits'/f'coverage_{outer}.npz');F=z['fit'];C=z['calibration'];V=z['score'];perturbed=np.array(meta['y'],copy=True);perturbed[C|V]=1-perturbed[C|V];prob=np.full(N,np.nan)
        assert not (F&(C|V)).any();np.testing.assert_array_equal(perturbed[F],meta['y'][F])
        for stage,k in [('teacher',j) for j in range(1,6)]+[('stage2',0)]:
            folder=H/'runs'/f'{stage}_{outer}_{k}';result=read(folder/'result.json');config=p['teacher'] if stage=='teacher' else p['stage2'];fit=F&(meta['fold']<k) if stage=='teacher' else F;target=meta['fold']==k if stage=='teacher' else C|V
            assert not (fit&(C|V)).any() and result['fit_n']==int(fit.sum());np.testing.assert_array_equal(perturbed[fit],meta['y'][fit])
            assert result['fit_ID_sha256']==hashlib.sha256(np.asarray(meta['ID'][fit],dtype='int64').tobytes()).hexdigest()
            assert result['parameters']=={**p['xgboost_fixed'],**{n:v for n,v in config.items() if n!='id'},'random_state':7406}
            schema=read(folder/'schema.json');assert schema['features']==p['features']+([] if stage=='teacher' else p['sequence_names'])
            for col,levels in schema['categorical'].items():
                values=np.load(p['columns'][col]['path'],mmap_mode='r');assert levels==sorted(set(values[fit].astype(str)));vocab_checks+=1
            for fn,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert sha(folder/fn)==result[key]
            native=read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
            for n in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:assert np.isclose(float(tree[n]),result['parameters'][n],rtol=1e-6)
            assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800 and int(native['generic_param']['seed'])==7406 and float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
            scores=np.load(folder/'scores.npz');np.testing.assert_array_equal(scores['ID'],meta['ID'][target]);assert np.isfinite(scores['score']).all()
            if stage=='teacher':prob[target]=scores['score']
            else:stage2prob=scores['score']
        report=risk_report['outer_risks'][outer];assert report['outer']==outer and sha(H/'risks'/f'outer{outer}.npy')==report['sha256']
        for k in range(2,6):
            cal=F&(meta['fold']>=1)&(meta['fold']<k);np.testing.assert_array_equal(perturbed[cal],meta['y'][cal]);q=report['thresholds'][str(k)]
            assert q['calibration_n']==int(cal.sum()) and q['calibration_ID_sha256']==hashlib.sha256(np.asarray(meta['ID'][cal],dtype='int64').tobytes()).hexdigest()
            assert curve(meta['y'][cal],prob[cal],q['threshold'])==q['threshold_window_utility'];curves+=1
        full=np.full(N,np.nan);full[C|V]=stage2prob;row=r['outer'][outer];assert row['outer']==outer;t=row['choice']['threshold']
        assert curve(meta['y'][C],full[C],t)==row['choice']['threshold_window_utility'];curves+=1
        np.testing.assert_array_equal(pooled['score'][V],full[V]);np.testing.assert_array_equal(pooled['flag'][V],(full[V]>=t).astype('int8'))
        metrics=metric(meta['y'][V],full[V]>=t)
        for n in ['n','fraud','TP','FP','FN','TN']:assert metrics[n]==row['metrics'][n]
        assert metrics['score']==row['metrics']['utility']
    pred=np.load(H/'coverage_predictions.npz');np.testing.assert_array_equal(pred['ID'],meta['ID']);assert sha(H/'coverage_predictions.npz')==r['predictions_sha256']
    total=metric(meta['y'],pred['flag'].astype(bool));assert total==r['coverage_total'];assert total['score']==sum(q['metrics']['utility'] for q in r['outer'])
    for fn,col in [('monthly.csv','month'),('category_metrics.csv','category')]:
        table=pd.read_csv(H/fn)
        for n in ['n','fraud','TP','FP','FN','TN','score']:assert int(table[n].sum())==total[n]
    # Label-informed mixed/pure-month groups are descriptive, not prospective features.
    months=np.load(R/'models/xgb34_training_search/month.npy');cats=np.load(H/'category.npy');df=pd.DataFrame(dict(month=months,category=cats,y=meta['y']));normals=df[df.y==0].groupby(['month','category']).size();hasnormal=np.array([normals.get((m,c),0)>0 for m,c in zip(months,cats)])
    groups={}
    for name,mask in [('month_category_mixed',hasnormal),('month_category_zero_normal',~hasnormal),('warmup_quarters0_1',meta['fold']<2),('mature_quarters2_5',meta['fold']>=2)]:groups[name]=metric(meta['y'][mask],pred['flag'][mask].astype(bool))
    write(H/'pressure_groups.json',dict(groups=groups,limitation='Month-category label-support groups use score labels only for posthoc description, never as model inputs or calibration rules. Warmup reflects absent original earlier teachers, not a separately optimized window.'))
    assert vocab_checks==60 and curves==25
    qa=dict(all_passed=True,fits=30,teacher_fits=25,stage2_fits=5,fit_only_vocabularies=vocab_checks,independent_threshold_curves=curves,outer_score_and_cal_labels_excluded_from_all_teachers=True,excluded_label_perturbation_vectors_unchanged=True,split_masks_unchanged=True,risk_literal_histories=risk_report['literal_histories'],native_schema_ID_hashes=True,all_score_rows_once=True,monthly_category_metrics_exact=True,old_forward_score_not_reinterpreted=True,lock_released=not (H/'pipeline.lock').exists(),audit_source_sha256=sha(__file__))
    write(H/'qa/independent_final_audit.json',qa);print(json.dumps(qa),flush=True)

if __name__=='__main__':main()
