"""Independent frozen-input, score, threshold and selection audit; no fitting."""
from pathlib import Path
from itertools import product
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


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=read(HERE/'protocol.json');manifest=read(HERE/'manifest.json');lock=read(HERE/'selection_lock.json');result=read(HERE/'results.json')
    checks={};metrics={};runs={};row_count=0
    def put(k,v):checks[k]=bool(v)
    put('frozen_sources_and_baselines',all(digest(ROOT/k)==v for k,v in manifest['hashes'].items()))
    put('locks_and_manifest_bound',result['selection_lock_sha256']==digest(HERE/'selection_lock.json') and result['manifest_sha256']==lock['manifest_sha256']==digest(HERE/'manifest.json'))
    put('declared_fits_and_candidates',result['new_fits']==48==len(p['jobs'])*3)
    data=pd.read_pickle(HERE.parent/'selected_feature_engineering/feature_cache.pkl').set_index('ID',drop=False)
    sys.path.insert(0,str(HERE.parent/'selected_feature_engineering'))
    from feature_definitions import INPUTS, NEW, build
    pd.testing.assert_frame_equal(build(data[INPUTS]),data[NEW],check_exact=True)
    put('engineered_fields_exact_reconstruction',True)
    put('fixed_input_counts',len(p['baselines']['catboost']['features'])==26 and len(p['baselines']['xgboost']['features'])==25)
    for family,b in p['baselines'].items():
        axes=p['grid_axes'][family];keys=list(axes);configs=[b['config']]+[j['config'] for j in p['jobs'] if j['family']==family]
        put(family+'_complete_cartesian_grid',len(configs)==9 and {tuple(c[k] for k in keys) for c in configs}==set(product(*(axes[k] for k in keys))))
        held={k:v for k,v in b['config'].items() if k not in keys+['id']}
        put(family+'_all_other_parameters_held',all({k:v for k,v in c.items() if k not in keys+['id']}==held for c in configs))
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','unix_time','is_fraud']).set_index('ID')
    put('cached_raw_labels_times',all(np.array_equal(data[k],raw.loc[data.ID,k]) for k in ['unix_time','is_fraud']))
    entries=[dict(family=f,run_id=b['run_id'],folder=b['folder'],config=b['config'],features=b['features'],baseline=True) for f,b in p['baselines'].items()]
    entries += [dict(**j,folder=(HERE/'runs'/j['run_id']).relative_to(ROOT).as_posix(),baseline=False) for j in p['jobs']]
    selected={s[k] for s in lock['selections'].values() for k in ['score_leader','pooled_leader']}
    for entry in entries:
        rid=entry['run_id'];family=entry['family'];folder=ROOT/entry['folder'];r=read(folder/'result.json');runs[rid]=r
        put(rid+'_fixed_exact_inputs',r['features']==entry['features']==p['baselines'][family]['features'])
        put(rid+'_exact_config',r['config']==entry['config'])
        put(rid+'_no_label_raw_category_or_identifiers',not bool(set(r['features'])&{'is_fraud','ID','unix_time','timestamp','category','customer_key','cc_num','first','last','street'}))
        c=entry['config'];expected={**p[family+'_fixed'],**{k:v for k,v in c.items() if k!='id'},'random_seed' if family=='catboost' else 'random_state':p['seed']}
        for fold,fp in zip(r['folds'],p['folds']):
            name=fp['name'];prefix=rid+'_'+name;schema=read(folder/f'{name}_schema.json');t=fold['threshold_decision']['threshold']
            fit=data.loc[data.timestamp.lt(fp['fit_end'])]
            put(prefix+'_fit_rows_labels',fold['fold']==name and len(fit)==fold['fit_n'] and int(fit.is_fraud.sum())==fold['fit_fraud'])
            put(prefix+'_schema_hash_and_features',digest(folder/f'{name}_schema.json')==fold['schema_sha256'] and schema['features']==entry['features'])
            put(prefix+'_fit_only_vocab',schema['categorical']=={k:sorted(fit[k].astype(str).unique().tolist()) for k in entry['features'] if k in p['categorical_features']})
            put(prefix+'_exact_constructor_parameters',read(folder/f'{name}_model.json')['parameters']==expected)
            modelpath=folder/(name+('.cbm' if family=='catboost' else '.ubj'))
            model=CatBoostClassifier() if family=='catboost' else XGBClassifier();model.load_model(str(modelpath))
            put(prefix+'_model_hash',digest(modelpath)==fold['model_sha256'])
            put(prefix+'_feature_names',list(model.feature_names_ if family=='catboost' else model.get_booster().feature_names)==entry['features'])
            if family=='catboost':
                actual=model.get_all_params()
                put(prefix+'_actual_tree_budget_depth_L2_LR_seed',model.tree_count_==c['iterations'] and actual['depth']==c['depth'] and np.isclose(actual['l2_leaf_reg'],c['l2_leaf_reg']) and np.isclose(actual['learning_rate'],expected['learning_rate']) and actual['random_seed']==p['seed'])
            else:put(prefix+'_actual_tree_budget',model.get_booster().num_boosted_rounds()==c['n_estimators'])
            roles=[('threshold',name,f'{name}_threshold.csv.gz',fp['fit_end'],fp['threshold_end'],fold['threshold_metrics']),
                   ('development',name,f'{name}_development.csv.gz',fp['dev_start'],fp['dev_end'],fold['development_metrics'])]
            if name=='D3' and (folder/'June_result.json').exists():
                roles.append(('diagnostic','June','June_predictions.csv.gz','2025-06-01','2025-07-01',read(folder/'June_result.json')['selected']))
            for role,window,filename,start,end,record in roles:
                pred=pd.read_csv(folder/filename,float_precision='round_trip');row_count+=len(pred);key=prefix+'_'+role
                put(key+'_complete_window',np.array_equal(pred.ID,data.loc[data.timestamp.ge(start)&data.timestamp.lt(end),'ID']))
                put(key+'_raw_label_time_alignment',all(np.array_equal(pred[k],raw.loc[pred.ID,k]) for k in ['unix_time','is_fraud']))
                put(key+'_finite_valid_scores',np.isfinite(pred.score).all() and pred.score.between(0,1).all())
                put(key+'_threshold_decisions',np.array_equal(pred.decision,pred.score.ge(t).astype(int)))
                y=pred.is_fraud.to_numpy();d=pred.decision.to_numpy(bool)
                tp=int(((y==1)&d).sum());fpn=int(((y==0)&d).sum());fn=int(((y==1)&~d).sum());tn=int(((y==0)&~d).sum());score=50*tp-100*fn-5*fpn
                put(key+'_official_counts_score',tuple(record[k] for k in ['TP','FP','FN','TN','utility'])==(tp,fpn,fn,tn,score))
                put(key+'_normalized_score',np.isclose(record['utility_per_10000'],score/len(pred)*10000))
                metrics[rid,window,role]=dict(score=score,per10000=score/len(pred)*10000)
                if role=='threshold':
                    q=pred.assign(gain=np.where(y==1,150,-5)).groupby('score').agg(gain=('gain','sum'),n=('gain','size')).sort_index(ascending=False)
                    gains=q.gain.cumsum();best=max(0,int(gains.max()));flags=0 if best==0 else int(q.n.cumsum().loc[gains.eq(best)].iloc[0])
                    put(key+'_calibration_optimum_tie_rule',score==-100*int(y.sum())+best and int(d.sum())==flags)
                if role=='diagnostic' and not entry['baseline']:
                    put(key+'_locked_before_june',read(folder/'June_result.json')['selection_lock_sha256']==digest(HERE/'selection_lock.json') and (folder/filename).stat().st_mtime_ns>=(HERE/'selection_lock.json').stat().st_mtime_ns and rid in selected)
                ix=np.arange(len(pred)) if role=='diagnostic' and rid in selected else np.linspace(0,len(pred)-1,min(100,len(pred)),dtype=int)
                x=data.loc[pred.ID.iloc[ix],schema['features']].copy()
                for col,levels in schema['categorical'].items():x[col]=pd.Categorical(x[col].astype(str),categories=levels) if family=='xgboost' else x[col].astype(str)
                put(key+'_saved_model_rescore',np.allclose(model.predict_proba(x)[:,1],pred.score.iloc[ix],rtol=0,atol=1e-12))
    def rank(rid):
        v=[metrics[rid,w,'development']['per10000'] for w in ['D1','D2','D3']];c=runs[rid]['config']
        return (-float(np.mean(v)),-float(min(v)),c.get('depth',c.get('max_depth')),c.get('iterations',c.get('n_estimators')),-c.get('l2_leaf_reg',c.get('reg_lambda')),rid)
    for family,b in p['baselines'].items():
        ids=[b['run_id']]+[j['run_id'] for j in p['jobs'] if j['family']==family]
        s=lock['selections'][family]
        put(family+'_all_candidates_ranked',sorted(ids,key=rank)==s['ranked'])
        put(family+'_mean_leader',min(ids,key=rank)==s['score_leader'])
        put(family+'_pooled_leader',min(ids,key=lambda rid:(-sum(metrics[rid,w,'development']['score'] for w in ['D1','D2','D3']),*rank(rid)))==s['pooled_leader'])
    record=dict(all_passed=all(checks.values()),total_checks=len(checks),passed=sum(checks.values()),failed=[k for k,v in checks.items() if not v],prediction_rows_checked=row_count,no_fits=True,checks=checks)
    write=HERE/'qa/verification.json';write.write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k!='checks'}),flush=True)
    assert record['all_passed'],record['failed']


if __name__=='__main__':main()
