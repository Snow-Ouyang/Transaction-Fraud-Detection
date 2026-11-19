"""Freeze coverage evaluation and a corrected own-risk input; no model fit."""
from pathlib import Path
import importlib.util, json, os, time
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent;R=H.parents[1]
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
a=load('phase2_data_audit_helpers',R/'models/data_mechanism_audit_20261109/run_audit.py')
e=load('phase2_model_helpers',R/'models/category_normal_context/run_experiment.py')
read=a.read;write=a.write;sha=a.sha
OLD=R/'outputs/submission_sequence32_lambda5_20261107'

def exclusion_distance(times,excluded):
    """Nearest excluded event in one time-sorted customer, including equal seconds."""
    if not excluded.any():return np.full(len(times),np.inf)
    ref=times[excluded];pos=np.searchsorted(ref,times);dist=np.full(len(times),np.inf)
    left=pos>0;dist[left]=np.minimum(dist[left],times[left]-ref[pos[left]-1])
    right=pos<len(ref);dist[right]=np.minimum(dist[right],ref[pos[right]]-times[right])
    return dist

def make_splits(tr,meta):
    d=tr.set_index('ID').loc[meta['ID']].reset_index();np.testing.assert_array_equal(d.is_fraud,meta['y'])
    times=d.unix_time.to_numpy();assert (np.diff(times)>=0).all()
    week=(times-1704067200)//604800
    hashed=pd.util.hash_pandas_object(pd.DataFrame(dict(customer=d.customer_key.to_numpy(),week=week,salt=np.full(len(d),7406))),index=False).to_numpy(dtype='uint64')
    folds=(hashed%5).astype('uint8');np.save(H/'coverage_fold.npy',folds)
    groups=d.groupby('customer_key',sort=False).indices;summary=[]
    for outer in range(5):
        score=folds==outer;cal_original=folds==((outer+1)%5);cal=cal_original.copy();fit=~(score|cal_original)
        for ix in groups.values():
            tt=times[ix];fit[ix]&=exclusion_distance(tt,(score|cal_original)[ix])>86400
            cal[ix]&=exclusion_distance(tt,score[ix])>86400
        assert not (fit&cal).any() and not (fit&score).any() and not (cal&score).any()
        path=H/'splits'/f'coverage_{outer}.npz';np.savez_compressed(path,fit=fit,calibration=cal,score=score)
        row=dict(outer=outer,calibration_group=(outer+1)%5,path=str(path.relative_to(R)),sha256=sha(path),roles={})
        for role,mask in [('fit',fit),('calibration',cal),('score',score)]:
            percat=d.loc[mask].groupby(['category','is_fraud']).size().unstack(fill_value=0)
            assert len(percat)==14 and (percat[[0,1]]>0).all().all()
            row['roles'][role]=dict(n=int(mask.sum()),fraud=int(meta['y'][mask].sum()),months=d.loc[mask,'month'].nunique(),normal_categories=int((percat[0]>0).sum()),fraud_categories=int((percat[1]>0).sum()))
        row['purged_fit_rows']=int((~(score|cal_original)).sum()-fit.sum());row['purged_calibration_rows']=int(cal_original.sum()-cal.sum());summary.append(row)
    assert np.array_equal(sum(np.load(H/'splits'/f'coverage_{i}.npz')['score'].astype('int8') for i in range(5)),np.ones(len(d),dtype='int8'))
    p=dict(status='frozen_not_executed',seed_salt=7406,n_rows=len(d),features='Own original30 label-free inputs only; no risk teachers, raw identity/time/ID predictors, target encodings or future-label features.',
        model='Start with fixed ownXGB30 depth5/800/LR.05/lambda10/child1/seed7406/unweighted; not fitted in this phase.',
        group='Static customer key x7day week since2024-01-01, pandas hash(customer,week,salt7406)%5. Assignment never reads labels; label support audited without rerolling.',
        roles='outer i scores group i; group(i+1)%5 is separate calibration; remaining3 groups fit. Fit excludes same-customer events within inclusive24h of any score/calibration event. Calibration excludes same-customer events within inclusive24h of score events.',
        thresholds='One original tie-safe official-score threshold per outer, chosen only on its separate calibration role; no score-row labels. Fit-only vocabularies.',
        chronology='This coverage stress intentionally trains on labels from calendar dates before and after held-out events. It is retrospective support testing, NOT forward validation or an independent future holdout.',
        history='Existing raw30 histories remain strictly earlier and label-free. Earlier unlabeled score events may enter later event histories, as permitted in an online replay. Models using supervised risk-history inputs are prohibited from reusing these splits without nested regeneration excluding all outer score/calibration labels.',
        objectives=dict(original_forward='Continue original pooled officialscore on folds3/4/5 and fixed earlier-only calibration, plus quarter2/JulAugSep stress.',coverage='Separately report pooled out-of-sample score across5held-out coverage groups, score/10000, per-month/per-category/support and error counts. Never compare its absolute total to the720005row forward total.',advancement='No weighted sum or fitted mapping to known publicscores. Report both axes and their Pareto frontier. Improvement on both with no loss on either is concordant evidence; conflict is explicitly unresolved and not automatic adoption/rejection. Individual signed period changes remain visible.',public_gate='User must explicitly request upload and score reading; both site4/day and user4/rolling2h caps apply. No local rule promotes a public champion automatically.'),
        limitations='All old labels and periods have been inspected. Customer-week grouping plus24h isolation does not prove all fraud episodes independent. Hash splits are a fixed research stress, not new data or unbiased final estimation.',
        fits_started=0,splits=summary)
    write(H/'evaluation_protocol.json',p)

def risk_inputs(tr,te,meta):
    prob=np.full(len(meta['ID']),np.nan);th=prob.copy()
    for k in range(1,6):
        folder=R/'models/xgb29_behavior_campaign/runs'/f'r002_c025__prefix{k}';r=read(folder/'result.json');assert sha(folder/'scores.npz')==r['score_sha256']
        z=np.load(folder/'scores.npz');mask=meta['fold']==k;np.testing.assert_array_equal(z['ID'],meta['ID'][mask]);prob[mask]=z['score']
    for k in range(2,6):
        cal=(meta['fold']>=1)&(meta['fold']<k);th[meta['fold']==k]=e.select_threshold(meta['y'][cal],prob[cal])['threshold']
    first=R/'outputs/submission_xgb30_context_forward_20261026';testprob=np.load(first/'xgboost/prediction_scores.npz');test_t=read(first/'protocol.json')['thresholds']['xgboost']['threshold']
    d=pd.concat([tr[['ID','unix_time','cc_num','customer_key']].assign(is_train=True),te[['ID','unix_time','cc_num','customer_key']].assign(is_train=False)],ignore_index=True)
    d['joint_ID']=np.arange(len(d));d=d.sort_values(['unix_time','joint_ID'],kind='stable').reset_index(drop=True)
    train=d.is_train.to_numpy();ids=d.ID.to_numpy();times=d.unix_time.to_numpy();pr=np.full(len(d),np.nan);threshold=pr.copy()
    pr[train]=pd.Series(prob,index=meta['ID']).loc[ids[train]];threshold[train]=pd.Series(th,index=meta['ID']).loc[ids[train]]
    pr[~train]=pd.Series(testprob['score'],index=testprob['ID']).loc[ids[~train]];threshold[~train]=test_t
    matrices={}
    for key in ['cc_num','customer_key']:
        values=np.full((len(d),2),np.nan,dtype='float32')
        for ix in d.groupby(key,sort=False).indices.values():values[ix]=a.aggregate(times[ix],pr[ix],threshold[ix])
        matrices[key]=values
    expected=np.load(R/'models/sequence_strength_recency/features.npy');np.testing.assert_array_equal(matrices['customer_key'][train],pd.DataFrame(expected,index=meta['ID']).loc[ids[train]].to_numpy())
    np.testing.assert_array_equal(matrices['customer_key'][train],matrices['cc_num'][train])
    original=pd.read_pickle(OLD/'test_inputs.pkl');names=read(R/'models/sequence32_parameters/protocol.json')['sequence_names']
    np.testing.assert_array_equal(original.source_ID,ids[~train]);np.testing.assert_array_equal(original[names].to_numpy(),matrices['cc_num'][~train])
    corrected=matrices['customer_key'][~train];old=matrices['cc_num'][~train];equal=(old==corrected)|(np.isnan(old)&np.isnan(corrected));assert int((~equal.all(axis=1)).sum())==9180
    np.save(H/'test_risk_static.npy',corrected);np.save(H/'test_source_ID.npy',ids[~train])
    # A future-append check across an actual test cutoff and literal same-customer histories.
    cut=np.searchsorted(times,times[np.flatnonzero(~train)[len(te)//2]],side='left');prefix=np.full((cut,2),np.nan,dtype='float32')
    for ix in d.iloc[:cut].groupby('customer_key',sort=False).indices.values():prefix[ix]=a.aggregate(times[ix],pr[ix],threshold[ix])
    np.testing.assert_array_equal(prefix,matrices['customer_key'][:cut])
    positions=np.flatnonzero(~train);sample=np.unique(np.r_[np.random.default_rng(7406).choice(positions,100,replace=False),positions[np.flatnonzero(~equal.all(axis=1))[:30]]]);groups=d.groupby('customer_key',sort=False).indices;keys=d.customer_key.to_numpy()
    for i in sample:
        ix=groups[keys[i]];oldix=ix[times[ix]<times[i]][-10:];oldix=oldix[times[oldix]>=times[i]-86400];oldix=oldix[np.isfinite(pr[oldix])&np.isfinite(threshold[oldix])]
        strength=max([np.log1p(pr[j]/threshold[j]) for j in oldix],default=np.nan);age=min([np.log1p(times[i]-times[j]) for j in oldix if pr[j]>=threshold[j]],default=np.nan)
        np.testing.assert_allclose(matrices['customer_key'][i],[strength,age],rtol=1e-6,atol=1e-6,equal_nan=True)
    write(H/'qa/risk_inputs.json',dict(all_passed=True,train_risk_exact=True,old_test_risk_exact=True,changed_test_input_rows=9180,static_future_prefix_exact=True,literal_histories=len(sample),source_ID_sha256=sha(H/'test_source_ID.npy'),risk_sha256=sha(H/'test_risk_static.npy')))

def main():
    for n in ['splits','qa']:(H/n).mkdir(exist_ok=True)
    if (H/'qa/prepare_complete.json').exists():
        for path,digest in read(H/'manifest.json')['hashes'].items():assert sha(R/path)==digest,path
        print('PREPARED checkpoint reused',flush=True);return
    lock=H/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        paths=[R/'fraudTrain.csv',R/'fraudTest.csv',OLD/'test_inputs.pkl',OLD/'prediction_scores.npz',OLD/'schema.json',OLD/'protocol.json',R/'models/sequence_strength_recency/features.npy',R/'models/data_mechanism_audit_20261109/RESULTS.json',Path(__file__)]
        before={str(p.relative_to(R)):sha(p) for p in paths};print('Loading original identities',flush=True);tr,te=a.load_data();meta=e.metadata()
        print('Freezing coverage splits; no candidate training',flush=True);make_splits(tr,meta)
        print('Rebuilding static-customer risk inputs; fixed scores and thresholds',flush=True);risk_inputs(tr,te,meta)
        assert all(sha(R/path)==digest for path,digest in before.items())
        for p in [H/'evaluation_protocol.json',H/'coverage_fold.npy',H/'test_risk_static.npy',H/'test_source_ID.npy']:before[str(p.relative_to(R))]=sha(p)
        write(H/'manifest.json',dict(hashes=before))
        write(H/'qa/prepare_complete.json',dict(all_passed=True,coverage_splits=5,new_model_fits=0,identity_risk_inputs=True))
        print('PREPARE COMPLETE',flush=True)
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
