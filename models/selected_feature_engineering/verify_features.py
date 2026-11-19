"""Independent feature scope, score/threshold, union and ranking verification."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'core_baseline/.deps'))
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from feature_definitions import INPUTS, NEW, build


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=read(HERE/'protocol.json');manifest=read(HERE/'manifest.json');lock=read(HERE/'selection_lock.json');groups=read(HERE/'groups_lock.json');result=read(HERE/'results.json')
    checks={};metrics={};runs={};row_count=0
    def put(k,v):checks[k]=bool(v)
    put('frozen_sources_data_baselines',all(digest(ROOT/k)==v for k,v in manifest['hashes'].items()))
    put('all_locks_bound',result['selection_lock_sha256']==digest(HERE/'selection_lock.json') and result['manifest_sha256']==lock['manifest_sha256']==groups['manifest_sha256']==digest(HERE/'manifest.json') and lock['groups_lock_sha256']==digest(HERE/'groups_lock.json'))
    data=pd.read_pickle(HERE/'feature_cache.pkl');old=pd.read_pickle(HERE.parent/'behavior_context/feature_cache.pkl')
    pd.testing.assert_frame_equal(data[old.columns],old,check_exact=True);put('all_existing_columns_exact',True)
    put('exact_new_derived_columns',set(data.columns)-set(old.columns)==set(NEW)==set(p['new_fields']))
    put('inputs_already_selected',all(set(INPUTS)<=set(b['features']) for b in p['baselines'].values()))
    pd.testing.assert_frame_equal(build(old[INPUTS]),data[NEW],check_exact=True)
    put('derived_values_reconstruct_exactly',True)
    qa=read(HERE/'qa/feature_validation.json')
    put('literal_past_prefix_cold_start_audits',all(qa['checks'].values()) and qa['independent_spots']>=40 and not qa['fit_statistics_used'])
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','unix_time','is_fraud']).set_index('ID')
    put('raw_ID_unique',raw.index.is_unique and data.ID.is_unique)
    for c in ['unix_time','is_fraud']:put('exact_raw_'+c,np.array_equal(data[c],raw.loc[data.ID,c]))
    del old;data=data.set_index('ID',drop=False)
    jobs=p['jobs']+groups['union_jobs'];put('exact_fit_budget',result['new_fits']==3*len(jobs) and len(p['jobs'])==12 and len(groups['union_jobs'])<=2)
    entries=[dict(family=f,run_id=b['run_id'],folder=b['folder'],config=b['config'],features=b['features'],added=[],baseline=True) for f,b in p['baselines'].items()]
    entries += [dict(**j,folder=(HERE/'runs'/j['run_id']).relative_to(ROOT).as_posix(),baseline=False) for j in jobs]
    selected={s[k] for s in lock['selections'].values() for k in ['score_leader','pooled_leader']}
    for entry in entries:
        rid=entry['run_id'];family=entry['family'];folder=ROOT/entry['folder'];r=read(folder/'result.json');runs[rid]=r;b=p['baselines'][family]
        put(rid+'_exact_ordered_inputs',r['features']==entry['features']==b['features']+entry['added'] and set(entry['added'])<=set(NEW))
        put(rid+'_unchanged_parameters',r['config']==entry['config']==b['config'])
        put(rid+'_no_label_identifier_raw_category',not bool(set(r['features'])&{'is_fraud','ID','unix_time','timestamp','category','customer_key','cc_num','first','last','street'}))
        c=b['config'];expected={**p[family+'_fixed'],**{k:v for k,v in c.items() if k!='id'},'random_seed' if family=='catboost' else 'random_state':p['seed']}
        for fold,fp in zip(r['folds'],p['folds']):
            name=fp['name'];prefix=rid+'_'+name;schema=read(folder/f'{name}_schema.json');t=fold['threshold_decision']['threshold'];fit=data.loc[data.timestamp.lt(fp['fit_end'])]
            put(prefix+'_fit_rows_labels',fold['fold']==name and len(fit)==fold['fit_n'] and int(fit.is_fraud.sum())==fold['fit_fraud'])
            put(prefix+'_schema_hash_features',digest(folder/f'{name}_schema.json')==fold['schema_sha256'] and schema['features']==entry['features'])
            put(prefix+'_fit_only_vocab',schema['categorical']=={col:sorted(fit[col].astype(str).unique().tolist()) for col in entry['features'] if col in p['categorical_features']})
            put(prefix+'_constructor_params_fixed',read(folder/f'{name}_model.json')['parameters']==expected)
            path=folder/(name+('.cbm' if family=='catboost' else '.ubj'));model=CatBoostClassifier() if family=='catboost' else XGBClassifier();model.load_model(str(path))
            put(prefix+'_model_hash',digest(path)==fold['model_sha256'])
            put(prefix+'_feature_names',list(model.feature_names_ if family=='catboost' else model.get_booster().feature_names)==entry['features'])
            if family=='catboost':
                a=model.get_all_params();put(prefix+'_actual_trees_depth_L2_LR_seed',model.tree_count_==c['iterations'] and a['depth']==c['depth'] and np.isclose(a['l2_leaf_reg'],c['l2_leaf_reg']) and np.isclose(a['learning_rate'],expected['learning_rate']) and a['random_seed']==p['seed'])
            else:put(prefix+'_actual_tree_budget',model.get_booster().num_boosted_rounds()==c['n_estimators'])
            roles=[('threshold',name,f'{name}_threshold.csv.gz',fp['fit_end'],fp['threshold_end'],fold['threshold_metrics']),('development',name,f'{name}_development.csv.gz',fp['dev_start'],fp['dev_end'],fold['development_metrics'])]
            if name=='D3' and (folder/'June_result.json').exists():roles.append(('diagnostic','June','June_predictions.csv.gz','2025-06-01','2025-07-01',read(folder/'June_result.json')['selected']))
            for role,window,filename,start,end,record in roles:
                pred=pd.read_csv(folder/filename,float_precision='round_trip');row_count+=len(pred);key=prefix+'_'+role
                put(key+'_complete_window',np.array_equal(pred.ID,data.loc[data.timestamp.ge(start)&data.timestamp.lt(end),'ID']))
                put(key+'_labels_times_from_raw',all(np.array_equal(pred[col],raw.loc[pred.ID,col]) for col in ['unix_time','is_fraud']))
                put(key+'_valid_scores',np.isfinite(pred.score).all() and pred.score.between(0,1).all())
                put(key+'_decisions',np.array_equal(pred.decision,pred.score.ge(t).astype(int)))
                y=pred.is_fraud.to_numpy();d=pred.decision.to_numpy(bool);tp=int(((y==1)&d).sum());fpn=int(((y==0)&d).sum());fn=int(((y==1)&~d).sum());tn=int(((y==0)&~d).sum());score=50*tp-100*fn-5*fpn
                put(key+'_confusion_and_score',tuple(record[k] for k in ['TP','FP','FN','TN','utility'])==(tp,fpn,fn,tn,score))
                put(key+'_normalized_score',np.isclose(record['utility_per_10000'],score/len(pred)*10000));metrics[rid,window,role]=dict(score=score,per10000=score/len(pred)*10000)
                if role=='threshold':
                    q=pred.assign(gain=np.where(y==1,150,-5)).groupby('score').agg(gain=('gain','sum'),n=('gain','size')).sort_index(ascending=False);g=q.gain.cumsum();best=max(0,int(g.max()));flags=0 if best==0 else int(q.n.cumsum().loc[g.eq(best)].iloc[0])
                    put(key+'_calibration_optimum_tie_rule',score==-100*int(y.sum())+best and int(d.sum())==flags)
                if role=='diagnostic' and not entry['baseline']:put(key+'_locked_before_june',read(folder/'June_result.json')['selection_lock_sha256']==digest(HERE/'selection_lock.json') and (folder/filename).stat().st_mtime_ns>=(HERE/'selection_lock.json').stat().st_mtime_ns and rid in selected)
                ix=np.arange(len(pred)) if role=='diagnostic' and rid in selected else np.linspace(0,len(pred)-1,min(100,len(pred)),dtype=int);x=data.loc[pred.ID.iloc[ix],schema['features']].copy()
                for col,levels in schema['categorical'].items():x[col]=pd.Categorical(x[col].astype(str),categories=levels) if family=='xgboost' else x[col].astype(str)
                put(key+'_model_rescore',np.allclose(model.predict_proba(x)[:,1],pred.score.iloc[ix],rtol=0,atol=1e-12))
    def mean(rid):return float(np.mean([metrics[rid,w,'development']['per10000'] for w in ['D1','D2','D3']]))
    def rank(rid):return (-mean(rid),-min(metrics[rid,w,'development']['per10000'] for w in ['D1','D2','D3']),len(runs[rid]['features']),rid)
    for family,b in p['baselines'].items():
        natural=[j for j in p['jobs'] if j['family']==family and j['group'] in p['union_source_groups']]
        positive=[j for j in natural if mean(j['run_id'])>mean(b['run_id'])+1e-9];added=[c for j in positive for c in j['added']];dec=groups['decisions'][family]
        existing=next((j for j in p['jobs'] if j['family']==family and set(j['added'])==set(added)),None)
        need=len(positive)>=2 and existing is None
        put(family+'_predeclared_union',dec['mean_positive_natural_groups']==[j['group'] for j in positive] and dec['added']==added and dec['new_fit']==need)
        actual=[j for j in groups['union_jobs'] if j['family']==family]
        put(family+'_union_deduplicated_and_exact',len(actual)==int(need) and (not need or actual[0]['added']==added))
        ids=[b['run_id']]+[j['run_id'] for j in jobs if j['family']==family];s=lock['selections'][family]
        put(family+'_all_candidates_ranked',sorted(ids,key=rank)==s['ranked'])
        put(family+'_mean_leader',min(ids,key=rank)==s['score_leader'])
        put(family+'_pooled_leader',min(ids,key=lambda rid:(-sum(metrics[rid,w,'development']['score'] for w in ['D1','D2','D3']),*rank(rid)))==s['pooled_leader'])
    record=dict(all_passed=all(checks.values()),total_checks=len(checks),passed=sum(checks.values()),failed=[k for k,v in checks.items() if not v],prediction_rows_checked=row_count,no_fits=True,checks=checks)
    (HERE/'qa/verification.json').write_text(json.dumps(record,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in record.items() if k!='checks'}),flush=True)
    assert record['all_passed'],record['failed']


if __name__=='__main__':main()
