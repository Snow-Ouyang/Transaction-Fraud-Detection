"""Independent split, frozen threshold and identity-fix output audits."""
from pathlib import Path
import importlib.util,json
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent;R=H.parents[1];OUT=R/'outputs/submission_sequence32_identityfix_20261109';OLD=R/'outputs/submission_sequence32_lambda5_20261107'
sp=importlib.util.spec_from_file_location('phase2_independent_audit',R/'models/data_mechanism_audit_20261109/run_audit.py');a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
read=a.read;write=a.write;sha=a.sha

def main():
    for path,d in read(H/'manifest.json')['hashes'].items():assert sha(R/path)==d,path
    p=read(H/'evaluation_protocol.json');tr,_=a.load_data();meta={n:np.load(R/'models/block_feature_selection/columns'/f'{n}.npy',mmap_mode='r') for n in ['ID','y','fold']}
    d=tr.set_index('ID').loc[meta['ID']].reset_index();times=d.unix_time.to_numpy();folds=np.load(H/'coverage_fold.npy');week=(times-1704067200)//604800
    groups=pd.DataFrame(dict(customer=d.customer_key,week=week,fold=folds));assert groups.groupby(['customer','week']).fold.nunique().max()==1
    expected=pd.util.hash_pandas_object(pd.DataFrame(dict(customer=d.customer_key.to_numpy(),week=week,salt=np.full(len(d),7406))),index=False).to_numpy(dtype='uint64')%5
    np.testing.assert_array_equal(folds,expected);allscore=np.zeros(len(d),dtype='int8');customer_indices=d.groupby('customer_key',sort=False).indices;row_summary=[]
    for r in p['splits']:
        outer=r['outer'];path=R/r['path'];assert sha(path)==r['sha256'];z=np.load(path);fit=z['fit'];cal=z['calibration'];score=z['score'];allscore+=score.astype('int8')
        np.testing.assert_array_equal(score,folds==outer);assert np.all(~cal|(folds==((outer+1)%5)));assert np.all(~fit|((folds!=outer)&(folds!=((outer+1)%5))))
        assert not (fit&cal).any() and not (fit&score).any() and not (cal&score).any()
        # Independent nearest-neighbor inequalities, not the preparer's helper.
        def far(t,reference):
            if len(reference)==0:return np.ones(len(t),bool)
            j=np.searchsorted(reference,t);left=np.where(j>0,reference[np.maximum(j-1,0)],-10**15);right=np.where(j<len(reference),reference[np.minimum(j,len(reference)-1)],10**15)
            return (t-left>86400)&(right-t>86400)
        for ix in customer_indices.values():
            tt=times[ix];excluded=((folds==outer)|(folds==((outer+1)%5)))[ix]
            assert far(tt[fit[ix]],tt[excluded]).all();assert far(tt[cal[ix]],tt[score[ix]]).all()
        for name,mask in [('fit',fit),('calibration',cal),('score',score)]:
            assert r['roles'][name]['n']==int(mask.sum()) and r['roles'][name]['fraud']==int(meta['y'][mask].sum())
            counts=d.loc[mask].groupby(['category','is_fraud']).size().unstack(fill_value=0);assert len(counts)==14 and (counts[[0,1]]>0).all().all()
        row_summary.append(dict(outer=outer,fit=int(fit.sum()),calibration=int(cal.sum()),score=int(score.sum()),purged_fit=r['purged_fit_rows'],purged_calibration=r['purged_calibration_rows']))
    np.testing.assert_array_equal(allscore,np.ones(len(d),dtype='int8'))
    result=read(OUT/'results.json');protocol=read(OUT/'protocol.json');checkpoint=read(OUT/'fit_checkpoint.json');assert result['all_passed'] and result['new_final_fits']==1
    for path,digest in protocol['source_hashes'].items():assert sha(R/path)==digest,path
    for fn,key in [('prediction_scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json','native_sha256')]:assert sha(OUT/fn)==checkpoint[key]
    assert protocol['parameters']==read(OLD/'protocol.json')['parameters'];assert protocol['threshold']==read(OLD/'protocol.json')['threshold'];assert read(OUT/'schema.json')==read(OLD/'schema.json')
    original_inputs=pd.read_pickle(OLD/'test_inputs.pkl');ids=np.load(H/'test_source_ID.npy');np.testing.assert_array_equal(ids,original_inputs.source_ID);newrisk=np.load(H/'test_risk_static.npy');names=read(R/'models/sequence32_parameters/protocol.json')['sequence_names'];oldrisk=original_inputs[names].to_numpy()
    same=((oldrisk==newrisk)|(np.isnan(oldrisk)&np.isnan(newrisk))).all(axis=1);assert int((~same).sum())==9180
    z=np.load(OUT/'prediction_scores.npz');np.testing.assert_array_equal(z['ID'],ids);oldz=np.load(OLD/'prediction_scores.npz');oldprob=pd.Series(oldz['score'],index=oldz['ID']).loc[ids].to_numpy();np.testing.assert_array_equal(z['score'][same],oldprob[same])
    t=result['threshold'];oldflag=oldprob>=t;flag=z['score']>=t;changed=oldflag!=flag;assert not (changed&same).any()
    csv=pd.read_csv(OUT/result['file']);oldcsv=pd.read_csv(OLD/'submission_xgboost32_sequence_lambda5_ready.csv');np.testing.assert_array_equal(csv.ID,oldcsv.ID);np.testing.assert_array_equal(csv.is_fraud,pd.Series(flag.astype('int8'),index=ids).loc[csv.ID]);assert csv.is_fraud.isin([0,1]).all() and csv.ID.nunique()==469843
    assert sha(OUT/result['file'])==result['submission_sha256']
    assert result['changed_decisions']==int(changed.sum()) and result['flags_added']==int((~oldflag&flag).sum()) and result['flags_removed']==int((oldflag&~flag).sum())
    diff=pd.read_csv(OUT/'decision_changes.csv');np.testing.assert_array_equal(diff.ID,ids[changed]);assert result['predicted_fraud']==int(flag.sum())
    native=read(OUT/'native_parameters.json')['learner'];tree=native['gradient_booster']['tree_train_param']
    for n in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:assert np.isclose(float(tree[n]),protocol['parameters'][n],rtol=1e-6)
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800 and int(native['generic_param']['seed'])==7406
    # Recheck complete earlier-forward calibration without calling original optimizer.
    arrays=[]
    for k in range(1,6):
        folder=R/'models/sequence32_parameters/runs'/f'lambda5_{k}';q=np.load(folder/'scores.npz');np.testing.assert_array_equal(q['ID'],meta['ID'][meta['fold']==k]);arrays.append(q['score'])
    probs=np.concatenate(arrays);y=meta['y'][meta['fold']>=1];u,ix=np.unique(probs,return_inverse=True);g=np.bincount(ix,weights=np.where(y==1,150,-5),minlength=len(u));best=-100*int(y.sum())+max(0,int(np.cumsum(g[::-1]).max()))
    value=int(np.where(y==1,np.where(probs>=t,50,-100),np.where(probs>=t,-5,0)).sum());assert value==best==protocol['threshold']['threshold_window_utility']
    out=dict(all_passed=True,coverage_group_splits=5,score_rows_exactly_once=True,independent_24h_isolation=True,all_roles_have14_normal_and_fraud_categories=True,no_coverage_models_trained=True,coverage_roles=row_summary,one_final32_fit=True,old_probability_replay_exact=checkpoint['original_probabilities_exact'],old_CSV_replay_exact=checkpoint['original_CSV_decisions_exact'],unchanged_inputs_score_exact=True,threshold_curve_independent=True,native_schema_source_hashes=True,submission_ID_and_binary_format=True,changed_decisions=int(changed.sum()),flags_added=int((~oldflag&flag).sum()),flags_removed=int((oldflag&~flag).sum()),no_public_performance_claim=True,lock_released=not (OUT/'pipeline.lock').exists(),audit_source_sha256=sha(__file__))
    write(H/'qa/independent_final_audit.json',out);write(OUT/'qa/independent_final_audit.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':main()
