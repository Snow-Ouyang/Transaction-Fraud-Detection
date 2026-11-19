"""Read-only stage-one audit; no estimators, fitting or submission decisions."""
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent
R=H.parents[1]
SIX=['gas_transport','grocery_net','grocery_pos','misc_net','misc_pos','shopping_net']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def status(s):print(s,flush=True);write(H/'progress.json',dict(stage=s))
def save_table(name,f):f.to_csv(H/'tables'/f'{name}.csv',index=False)

def load_data():
    cols=['ID','unix_time','trans_date_trans_time','cc_num','merchant','category','amt','first','last','street','zip','dob','state','gender']
    types={n:'string' for n in cols if n not in ['ID','unix_time','amt']}
    frames=[]
    for name in ['train','test']:
        d=pd.read_csv(R/f'fraud{name.title()}.csv',usecols=cols+(['is_fraud'] if name=='train' else []),dtype=types)
        np.testing.assert_array_equal(d.ID,np.arange(len(d)))
        birth=pd.to_datetime(d.dob,format='mixed',dayfirst=False,errors='raise')
        identity=d[['first','last','street','zip']].copy();identity['zip']=identity.zip.str.zfill(5);identity['dob_iso']=birth.dt.strftime('%Y-%m-%d')
        d['customer_key']=pd.util.hash_pandas_object(identity,index=False).to_numpy(dtype='uint64')
        assert identity.drop_duplicates().shape[0]==d.customer_key.nunique()
        d=d.drop(columns=['first','last','street','zip','dob'])
        stamp=pd.to_datetime(d.unix_time,unit='s');d['month']=stamp.dt.strftime('%Y-%m');d['day']=stamp.dt.strftime('%Y-%m-%d');d['hour']=stamp.dt.hour
        d['dataset']=name
        if name=='test':assert 'is_fraud' not in d
        frames.append(d)
    return frames

def distribution(a,b,levels=None):
    if levels is None:levels=sorted(set(a.astype(str))|set(b.astype(str)))
    p=a.astype(str).value_counts(normalize=True).reindex(levels,fill_value=0).to_numpy(dtype='float64')
    q=b.astype(str).value_counts(normalize=True).reindex(levels,fill_value=0).to_numpy(dtype='float64');m=(p+q)/2
    def kl(x):
        mask=x>0;return float(np.sum(x[mask]*np.log(x[mask]/m[mask])))
    return dict(total_variation=float(np.abs(p-q).sum()/2),JS_nats=(kl(p)+kl(q))/2)

def supports(tr,te):
    cats=sorted(tr.category.unique());months=sorted(tr.month.unique())
    tab=tr.groupby(['month','category','is_fraud']).size().unstack('is_fraud',fill_value=0).reindex(pd.MultiIndex.from_product([months,cats],names=['month','category']),fill_value=0)
    tab.columns=['normal','fraud'];tab=tab.reset_index();tab['n']=tab.normal+tab.fraud
    save_table('train_month_category_label',tab)
    testtab=te.groupby(['month','category']).size().rename('n').reset_index();save_table('test_month_category_unlabeled',testtab)
    spans=[]
    for label,d in [('normal',tr[tr.is_fraud==0]),('fraud',tr[tr.is_fraud==1]),('test_unlabeled',te)]:
        for cat,g in d.groupby('category'):
            spans.append(dict(group=label,category=cat,n=len(g),first_unix=int(g.unix_time.min()),last_unix=int(g.unix_time.max()),first_date=pd.to_datetime(g.unix_time.min(),unit='s').isoformat(),last_date=pd.to_datetime(g.unix_time.max(),unit='s').isoformat(),active_days=g.day.nunique(),active_months=g.month.nunique()))
    save_table('category_active_spans',pd.DataFrame(spans))
    normal=tr[tr.is_fraud==0].sort_values(['unix_time','ID'],kind='stable');daily=normal.groupby(['day','category']).size().unstack(fill_value=0)
    daily['active_categories']=(daily>0).sum(axis=1);save_table('normal_daily_category',daily.reset_index())
    profiles=[]
    for label,d in [('normal',tr[tr.is_fraud==0]),('fraud',tr[tr.is_fraud==1]),('test_unlabeled',te)]:
        for cat,g in d.groupby('category'):
            profiles.append(dict(group=label,category=cat,n=len(g),amt_q10=float(g.amt.quantile(.1)),amt_median=float(g.amt.median()),amt_q90=float(g.amt.quantile(.9)),night_share=float(g.hour.isin([22,23,0,1,2,3]).mean()),customers=g.customer_key.nunique(),merchants=g.merchant.nunique()))
    save_table('category_amount_time_entity_profiles',pd.DataFrame(profiles))
    summary=dict(category_month_cells=len(tab),normal_nonempty_cells=int((tab.normal>0).sum()),fraud_nonempty_cells=int((tab.fraud>0).sum()),fraud_in_zero_normal_cells=int(tab.loc[tab.normal==0,'fraud'].sum()),fraud_total=int(tr.is_fraud.sum()),normal_daily_active_categories_median=float(daily.active_categories.median()))
    early=tr.month.le('2024-07');late=tr.month.ge('2024-10')
    summary.update(early_normal=int((early&(tr.is_fraud==0)).sum()),early_normal_in_six=int((early&(tr.is_fraud==0)&tr.category.isin(SIX)).sum()),late_normal_in_six=int((late&(tr.is_fraud==0)&tr.category.isin(SIX)).sum()),late_fraud_in_six=int((late&(tr.is_fraud==1)&tr.category.isin(SIX)).sum()),late_fraud=int(tr.loc[late,'is_fraud'].sum()))
    write(H/'support_summary.json',summary)
    return summary

def shift(tr,te):
    segments={'train_all':tr,'train_early_JanJul2024':tr[tr.month<='2024-07'],'train_transition_AugSep2024':tr[tr.month.isin(['2024-08','2024-09'])],'train_primary_Oct2024Jun2025':tr[tr.month>='2024-10']}
    rows=[];catrows=[]
    for name,d in segments.items():
        for col in ['category','hour','merchant','state','gender']:
            rows.append(dict(reference=name,column=col,**distribution(d[col],te[col])))
        edges=np.unique(np.r_[-np.inf,tr.amt.quantile(np.linspace(0,1,21)[1:-1]).to_numpy(),np.inf])
        rows.append(dict(reference=name,column='amt_train_quantile_bins',**distribution(pd.cut(d.amt,edges),pd.cut(te.amt,edges))))
        for cat in sorted(tr.category.unique()):catrows.append(dict(reference=name,category=cat,reference_share=float(d.category.eq(cat).mean()),test_share=float(te.category.eq(cat).mean())))
    save_table('distribution_shift',pd.DataFrame(rows));save_table('category_shares',pd.DataFrame(catrows))
    # Descriptive relative-progress alignment; not a new model feature.
    train_start=pd.Timestamp('2024-01-01').timestamp();train_end=pd.Timestamp('2025-07-01').timestamp()
    test_start=pd.Timestamp('2025-07-01').timestamp();test_end=pd.Timestamp('2026-01-01').timestamp()
    bt=np.minimum(5,((tr.unix_time-train_start)/(train_end-train_start)*6).astype(int));be=np.minimum(5,((te.unix_time-test_start)/(test_end-test_start)*6).astype(int))
    phase=[];calendar=[]
    for b in range(6):
        phase.append(dict(bin=b,train_n=int((bt==b).sum()),test_n=int((be==b).sum()),**distribution(tr.loc[bt==b,'category'],te.loc[be==b,'category'])))
        month=f'{7+b:02d}';calendar.append(dict(month=month,**distribution(tr.loc[tr.month.eq('2024-'+month),'category'],te.loc[te.month.eq('2025-'+month),'category'])))
    save_table('relative_progress_alignment',pd.DataFrame(phase));save_table('calendar_month_alignment',pd.DataFrame(calendar))
    order=[]
    for cat in sorted(tr.category.unique()):
        normal=tr[(tr.is_fraud==0)&tr.category.eq(cat)];test=te[te.category.eq(cat)]
        order.append(dict(category=cat,normal_train_progress_median=float((normal.unix_time.median()-train_start)/(train_end-train_start)),unlabeled_test_progress_median=float((test.unix_time.median()-test_start)/(test_end-test_start))))
    order=pd.DataFrame(order);save_table('relative_category_order',order)
    phase_summary=dict(mean_relative_progress_JS=float(np.mean([r['JS_nats'] for r in phase])),mean_same_calendar_month_JS=float(np.mean([r['JS_nats'] for r in calendar])),category_progress_rank_correlation=float(order.normal_train_progress_median.rank().corr(order.unlabeled_test_progress_median.rank())),max_abs_category_median_progress_difference=float((order.normal_train_progress_median-order.unlabeled_test_progress_median).abs().max()),limitation='Unlabeled test mixture compared with labeled train normal. Alignment is descriptive evidence, not proof of a generation mechanism or test labels.')
    write(H/'shift_summary.json',phase_summary)
    return phase_summary

def entities_and_format(tr,te):
    mixed=te.groupby('cc_num').customer_key.nunique();collision_cards=set(mixed[mixed>1].index)
    card_to_key_train=tr.groupby('cc_num').customer_key.nunique()
    assert card_to_key_train.max()==1
    summary=dict(train_customers=tr.customer_key.nunique(),test_customers=te.customer_key.nunique(),test_known_customer_rows=int(te.customer_key.isin(set(tr.customer_key)).sum()),test_new_customer_rows=int((~te.customer_key.isin(set(tr.customer_key))).sum()),train_card_unique=tr.cc_num.nunique(),test_card_unique=te.cc_num.nunique(),test_raw_card_matches_training_rows=int(te.cc_num.isin(set(tr.cc_num)).sum()),test_scientific_card_rows=int(te.cc_num.str.contains('[Ee]').sum()),test_card_groups_with_multiple_static_customers=len(collision_cards),test_rows_in_mixed_customer_card_groups=int(te.cc_num.isin(collision_cards).sum()),test_unseen_merchant_rows=int((~te.merchant.isin(set(tr.merchant))).sum()),test_merchant_unique=te.merchant.nunique())
    for name,d in [('train',tr),('test',te)]:
        text=pd.to_datetime(d.trans_date_trans_time,format='mixed');unix=pd.to_datetime(d.unix_time,unit='s')
        summary[name+'_text_time_second_mismatch']=int((text!=unix).sum());summary[name+'_text_time_minute_mismatch']=int((text.dt.floor('min')!=unix.dt.floor('min')).sum())
        summary[name+'_raw_order_time_reversals']=int((np.diff(d.unix_time)<0).sum())
    write(H/'entity_format_summary.json',summary)
    return summary

def select_threshold(y,p):
    order=np.argsort(-p,kind='stable');ps=p[order];ys=y[order]
    ends=np.flatnonzero(np.r_[ps[:-1]!=ps[1:],True]);counts=np.r_[0,ends+1]
    gains=np.r_[0,np.cumsum(np.where(ys==1,150,-5),dtype='int64')[ends]]
    best=int(gains.argmax());n=int(counts[best])
    if n==0:t=float(np.nextafter(1.,np.inf))
    elif n==len(ps):t=0.
    else:
        t=float((ps[n-1]+ps[n])/2)
        if t<=ps[n]:t=float(ps[n-1])
    actual=int(np.where(y==1,np.where(p>=t,50,-100),np.where(p>=t,-5,0)).sum())
    assert actual==-100*int(y.sum())+int(gains[best])
    return t

def metric(y,flag):
    tp=int(((y==1)&flag).sum());fp=int(((y==0)&flag).sum());fn=int(((y==1)&~flag).sum());tn=int(((y==0)&~flag).sum())
    return dict(n=len(y),fraud=int(y.sum()),TP=tp,FP=fp,FN=fn,TN=tn,score=50*tp-100*fn-5*fp)

def pressure_panels(tr):
    meta={n:np.load(R/'models/block_feature_selection/columns'/f'{n}.npy',mmap_mode='r') for n in ['ID','y','fold']}
    d=tr.set_index('ID').loc[meta['ID']].reset_index();np.testing.assert_array_equal(d.is_fraud,meta['y'])
    normal_by_month=d[d.is_fraud==0].groupby(['month','category']).size();mixed=np.array([normal_by_month.get((m,c),0)>0 for m,c in zip(d.month,d.category)])
    own={k:R/'models/xgb29_behavior_campaign/runs'/f'r002_c025__prefix{k}' for k in range(1,6)}
    thirtytwo={k:R/'models/sequence32_parameters/runs'/f'lambda5_{k}' for k in range(1,6)}
    dual={int(k):Path(v) for k,v in read(R/'models/autonomous_risk_campaign/selected_model.json')['folders'].items()}
    peer={k:R/'models/model_complementarity/runs'/f'prefix{k}' for k in range(1,6)}
    models={'own30':own,'own32':thirtytwo,'dual33':dual,'peer46_forward':peer};rows=[];thresholds={};sources={};allflags={};allprobs={}
    for name,folders in models.items():
        prob=np.full(len(d),np.nan);sources[name]={}
        for k,folder in folders.items():
            result=read(folder/'result.json');assert sha(folder/'scores.npz')==result['score_sha256']
            z=np.load(folder/'scores.npz');np.testing.assert_array_equal(z['ID'],meta['ID'][meta['fold']==k]);prob[meta['fold']==k]=z['score'];sources[name][str(k)]=dict(path=str(folder.relative_to(R)),sha256=result['score_sha256'])
        flags=np.zeros(len(d),dtype=bool);thresholds[name]={}
        for k in range(2,6):
            cal=(meta['fold']>=1)&(meta['fold']<k);t=select_threshold(meta['y'][cal],prob[cal]);thresholds[name][str(k)]=t
            target=meta['fold']==k;flags[target]=prob[target]>=t;fit=meta['fold']<k
            fit_normal=set(d.loc[fit&(d.is_fraud.to_numpy()==0),'category']);known_normal=d.category.isin(fit_normal).to_numpy();known_merchant=d.merchant.isin(set(d.loc[fit,'merchant'])).to_numpy();known_customer=d.customer_key.isin(set(d.loc[fit,'customer_key'])).to_numpy()
            groups={'all':np.ones(len(d),bool),'eval_month_mixed_label_category':mixed,'eval_month_zero_normal_category':~mixed,'fit_normal_category_supported':known_normal,'fit_normal_category_unsupported':~known_normal,'merchant_seen_fit':known_merchant,'merchant_unseen_fit':~known_merchant,'customer_seen_fit':known_customer,'customer_unseen_fit':~known_customer}
            for group,mask in groups.items():
                keep=target&mask;rows.append(dict(model=name,scope=f'quarter{k}',group=group,**metric(meta['y'][keep],flags[keep])))
            for m in sorted(d.loc[target,'month'].unique()):
                keep=target&d.month.eq(m).to_numpy();rows.append(dict(model=name,scope=m,group='all',**metric(meta['y'][keep],flags[keep])))
        for label,mask in [('early_stable_Jul2024',d.month.eq('2024-07').to_numpy()),('transition_AugSep2024',d.month.isin(['2024-08','2024-09']).to_numpy()),('primary_Oct2024Jun2025',meta['fold']>=3)]:
            for group,sub in [('all',np.ones(len(d),bool)),('eval_month_mixed_label_category',mixed),('eval_month_zero_normal_category',~mixed)]:
                keep=mask&sub;rows.append(dict(model=name,scope=label,group=group,**metric(meta['y'][keep],flags[keep])))
        allflags[name]=flags;allprobs[name]=prob
    table=pd.DataFrame(rows);save_table('cached_model_pressure_panels',table)
    for name,expected in [('own30',260755),('own32',261195),('dual33',261650),('peer46_forward',256095)]:assert table[(table.model==name)&table.scope.eq('primary_Oct2024Jun2025')&table.group.eq('all')].score.iloc[0]==expected
    write(H/'pressure_sources.json',dict(thresholds=thresholds,sources=sources,limitation='Folds2..5 have strictly earlier calibration; fold1(AprJun2024) is calibration-only and fold0 has no cached forward model. Monthly label-support groups are retrospective diagnostic strata, not deployable group labels.'))
    return meta,allprobs['own30']

def aggregate(times,prob,th):
    end=np.searchsorted(times,times,'left');start=np.maximum(np.searchsorted(times,times-86400,'left'),end-10);strength=np.full(len(times),np.nan);age=np.full(len(times),np.nan)
    for off in range(1,11):
        prev=end-off;cur=np.flatnonzero(prev>=start);old=prev[cur];known=np.isfinite(prob[old])&np.isfinite(th[old]);cur=cur[known];old=old[known]
        strength[cur]=np.fmax(strength[cur],np.log1p(prob[old]/th[old]));flag=prob[old]>=th[old];cur=cur[flag];old=old[flag]
        age[cur]=np.fmin(age[cur],np.log1p(times[cur]-times[old]))
    return np.column_stack([strength,age]).astype('float32')

def history_identity_audit(tr,te,meta,ownprob):
    d=pd.concat([tr[['ID','unix_time','cc_num','customer_key']].assign(is_train=True),te[['ID','unix_time','cc_num','customer_key']].assign(is_train=False)],ignore_index=True)
    d['joint_ID']=np.arange(len(d));d=d.sort_values(['unix_time','joint_ID'],kind='stable').reset_index(drop=True)
    prob=np.full(len(d),np.nan);th=prob.copy();istrain=d.is_train.to_numpy();ids=d.ID.to_numpy();base_threshold=np.full(len(meta['ID']),np.nan)
    for k in range(2,6):
        cal=(meta['fold']>=1)&(meta['fold']<k);base_threshold[meta['fold']==k]=select_threshold(meta['y'][cal],ownprob[cal])
    prob[istrain]=pd.Series(ownprob,index=meta['ID']).loc[ids[istrain]].to_numpy();th[istrain]=pd.Series(base_threshold,index=meta['ID']).loc[ids[istrain]].to_numpy()
    first=R/'outputs/submission_xgb30_context_forward_20261026';z=np.load(first/'xgboost/prediction_scores.npz')
    assert sha(first/'xgboost/prediction_scores.npz')==read(first/'xgboost/qa.json').get('prediction_scores_sha256',sha(first/'xgboost/prediction_scores.npz'))
    prob[~istrain]=pd.Series(z['score'],index=z['ID']).loc[ids[~istrain]].to_numpy();th[~istrain]=read(first/'protocol.json')['thresholds']['xgboost']['threshold']
    times=d.unix_time.to_numpy();values={}
    for key in ['cc_num','customer_key']:
        out=np.full((len(d),2),np.nan,dtype='float32')
        for ix in d.groupby(key,sort=False).indices.values():out[ix]=aggregate(times[ix],prob[ix],th[ix])
        values[key]=out
    # Static identity is one-to-one with cards in original training; no training change.
    np.testing.assert_array_equal(values['cc_num'][istrain],values['customer_key'][istrain])
    expected=np.load(R/'models/sequence_strength_recency/features.npy')
    np.testing.assert_array_equal(values['cc_num'][istrain],pd.DataFrame(expected,index=meta['ID']).loc[ids[istrain]].to_numpy())
    cached=pd.read_pickle(R/'outputs/submission_sequence32_lambda5_20261107/test_inputs.pkl')
    seq=['prior_max_log_score_ratio10_24h','prior_flag_log_age10_24h']
    np.testing.assert_array_equal(cached.source_ID,ids[~istrain]);np.testing.assert_array_equal(cached[seq].to_numpy(),values['cc_num'][~istrain])
    raw=values['cc_num'][~istrain];stable=values['customer_key'][~istrain];equal=(raw==stable)|(np.isnan(raw)&np.isnan(stable));changed=~equal.all(axis=1)
    card_keys=d.groupby('cc_num').customer_key.nunique();ambiguous=d.loc[~istrain,'cc_num'].map(card_keys).gt(1).to_numpy()
    # Independent full-history literal samples using the alternative static identity.
    rng=np.random.default_rng(7406);testpos=np.flatnonzero(~istrain);sample=np.unique(np.r_[rng.choice(testpos,100,replace=False),testpos[np.flatnonzero(changed)[:30]]]);keys=d.customer_key.to_numpy()
    groups=d.groupby('customer_key',sort=False).indices
    for i in sample:
        ix=groups[keys[i]];prior=ix[times[ix]<times[i]][-10:];prior=prior[times[prior]>=times[i]-86400];prior=prior[np.isfinite(prob[prior])&np.isfinite(th[prior])]
        a=max([np.log1p(prob[j]/th[j]) for j in prior],default=np.nan);b=min([np.log1p(times[i]-times[j]) for j in prior if prob[j]>=th[j]],default=np.nan)
        np.testing.assert_allclose(values['customer_key'][i],[a,b],rtol=1e-6,atol=1e-6,equal_nan=True)
    summary=dict(training_static_vs_card_risk_exact=True,old_test_risk_reproduced_exact=True,test_rows=len(te),test_rows_any_risk_feature_changed=int(changed.sum()),test_rows_strength_changed=int((~equal[:,0]).sum()),test_rows_age_changed=int((~equal[:,1]).sum()),test_changed_rows_in_ambiguous_card_groups=int((changed&ambiguous).sum()),test_prior_flag_raw_card=int(np.isfinite(raw[:,1]).sum()),test_prior_flag_static_key=int(np.isfinite(stable[:,1]).sum()),prior_flag_added_by_static=int((np.isnan(raw[:,1])&np.isfinite(stable[:,1])).sum()),prior_flag_removed_by_static=int((np.isfinite(raw[:,1])&np.isnan(stable[:,1])).sum()),literal_reference_checks=len(sample),limitation='Feature-construction audit only. No changed fraud predictions, model fits, thresholds or submissions; performance effect unknown. Existing static-key equivalence checked on all train rows.')
    save_table('risk_identity_impact_by_month',pd.DataFrame({'month':te.set_index('ID').loc[ids[~istrain],'month'].to_numpy(),'changed':changed,'ambiguous_card':ambiguous}).groupby('month').agg(n=('changed','size'),risk_changed=('changed','sum'),ambiguous_card_rows=('ambiguous_card','sum')).reset_index())
    write(H/'risk_identity_audit.json',summary)
    return summary

def submission_audit(te):
    folders=[R/'outputs/submission_xgb30_context_forward_20261026/xgboost',R/'outputs/submission_sequence32_lambda5_20261107',R/'outputs/submission_risk33_20261107']
    files=['submission_xgboost30_context_forward_ready.csv','submission_xgboost32_sequence_lambda5_ready.csv','submission_xgboost33_dual_risk_ready.csv'];out=[]
    dummy=pd.read_csv(Path('C:/Users/FeixueOuyang/Downloads/Dummy (1).csv'))
    np.testing.assert_array_equal(np.sort(dummy.ID),np.sort(te.ID))
    for folder,name in zip(folders,files):
        path=folder/name;csv=pd.read_csv(path);np.testing.assert_array_equal(csv.ID,dummy.ID);np.testing.assert_array_equal(np.sort(csv.ID),np.sort(te.ID));assert list(csv.columns)==['ID','is_fraud'] and csv.is_fraud.isin([0,1]).all()
        out.append(dict(file=str(path.relative_to(R)),rows=len(csv),sha256=sha(path),binary=True,Dummy_ID_order_exact=True,raw_test_ID_set_exact=True,raw_test_order_same=bool(np.array_equal(csv.ID,te.ID))))
    write(H/'submission_file_audit.json',out)
    return out

def main():
    started=time.perf_counter();(H/'tables').mkdir(exist_ok=True);(H/'qa').mkdir(exist_ok=True)
    inputpaths=[R/'fraudTrain.csv',R/'fraudTest.csv',R/'ISYE 7406 Project Description.pdf',Path(__file__),R/'scripts/predict_sequence32_lambda5.py',R/'models/sequence_strength_recency/features.npy',R/'outputs/submission_sequence32_lambda5_20261107/test_inputs.pkl',R/'outputs/submission_xgb30_context_forward_20261026/xgboost/prediction_scores.npz',R/'outputs/submission_xgb30_context_forward_20261026/protocol.json',Path('C:/Users/FeixueOuyang/Downloads/Dummy (1).csv')]
    before={(str(x.relative_to(R)) if x.is_relative_to(R) else str(x)):sha(x) for x in inputpaths};write(H/'input_manifest.json',before)
    for f in read(R/'data/manifest.json')['files']:assert before[f['path']]==f['sha256']
    status('Loading original train/test; test labels unavailable');tr,te=load_data();assert len(tr)==1402996 and len(te)==469843 and 'is_fraud' not in te
    status('Auditing support and unlabeled distribution structure');support=supports(tr,te);shifts=shift(tr,te);entities=entities_and_format(tr,te)
    status('Reusing historical probabilities; earlier-only thresholds');meta,ownprob=pressure_panels(tr)
    status('Auditing risk identity semantics without new prediction');identity=history_identity_audit(tr,te,meta,ownprob);submissions=submission_audit(te)
    assert before=={(str(x.relative_to(R)) if x.is_relative_to(R) else str(x)):sha(x) for x in inputpaths}
    out=dict(all_passed=True,no_model_fit=True,no_new_submission_prediction=True,no_Kaggle_submission_or_score_query=True,original_source_hashes_unchanged=True,train_rows=len(tr),test_rows=len(te),support=support,shift=shifts,entities=entities,risk_identity=identity,submission_files=submissions,seconds=time.perf_counter()-started)
    write(H/'RESULTS.json',out);write(H/'qa/completion.json',dict(all_passed=True,raw_data_hashes=True,no_test_label_column=True,benchmark_scores_exact=True,all_train_risk_exact=True,old_test_risk_exact=True,static_history_literal_checks=identity['literal_reference_checks']))
    status('Complete');print(json.dumps(out,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
