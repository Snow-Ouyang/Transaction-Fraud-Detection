"""Recover post-execution metadata QA from saved original outputs; zero fits."""
import ast,hashlib,json,platform,sys
from pathlib import Path
import numpy as np
import pandas as pd
from run_comparison import HERE,ROOT,read,write_json,sha256,evaluate,select_threshold,check

def main():
    native=HERE/'native'
    if (native/'qa.json').exists():assert read(native/'qa.json')['all_passed'];return
    check()
    original=read(HERE/'source/fraud_detection_final.ipynb');executed=read(native/'executed.ipynb')
    codecells=[i for i,c in enumerate(original['cells']) if c['cell_type']=='code']
    for i in codecells:
        assert executed['cells'][i]['source']==original['cells'][i]['source']
        assert executed['cells'][i]['execution_count']==codecells.index(i)+1
    from catboost import CatBoostClassifier
    code=''.join(original['cells'][10]['source']);node=next(x for x in ast.parse(code).body if isinstance(x,ast.FunctionDef) and x.name=='make_model')
    function=ast.get_source_segment(code,node);observed={}
    def constructor(**kwargs):observed.update(kwargs);return CatBoostClassifier(**kwargs)
    ns=dict(CatBoostClassifier=constructor,SEED=42,CB_PARAMS=dict(iterations=800,learning_rate=.05,depth=8))
    exec(compile(function,'original_make_model_definition','exec'),ns)
    fresh=ns['make_model']()
    assert observed==dict(random_seed=42,verbose=0,thread_count=-1,allow_writing_files=False,iterations=800,learning_rate=.05,depth=8)
    normalized=fresh.get_params();assert 'thread_count' not in normalized
    assert CatBoostClassifier(thread_count=4).get_params()['thread_count']==4
    final=read(native/'final_parameters.json');oofp=read(native/'oof_parameters.json')
    assert final['constructor']==normalized and oofp['constructor']==normalized
    for params in [final['native'],oofp['native_last_fold']]:
        assert params['iterations']==800 and params['depth']==8 and params['random_seed']==42 and np.isclose(params['learning_rate'],.05)
    assert final['tree_count']==800
    a=np.load(native/'oof_scores.npz');b=np.load(native/'test_scores.npz')
    assert len(a['ID'])==1402996 and len(b['ID'])==469843 and np.isfinite(a['score']).all() and np.isfinite(b['score']).all()
    cached=pd.read_pickle(native/'labeled_features.pkl');contract=read(native/'feature_contract.json')
    assert sha256(native/'labeled_features.pkl')==contract['features_sha256']
    assert np.array_equal(cached.ID,a['ID']) and np.array_equal(cached.is_fraud,a['y'])
    assert np.array_equal((((cached.ts.dt.year-2024)*12+cached.ts.dt.month-1)//3).to_numpy(),a['fold'])
    ns={'np':np};exec(''.join(original['cells'][3]['source']),ns)
    threshold,claimed=ns['best_threshold'](a['y'],a['score']);actual=int(ns['utility'](a['y'],(a['score']>=threshold).astype(int)))
    metrics=evaluate(a['y'],a['score'],threshold);assert metrics['utility']==actual
    original_oof=pd.read_csv(native/'outputs/oof.csv',float_precision='round_trip')
    assert np.array_equal(original_oof.ID,a['ID']) and np.array_equal(original_oof.oof,a['score'])
    probabilities=pd.read_csv(native/'outputs/test_probabilities.csv',float_precision='round_trip')
    assert np.array_equal(probabilities.ID,b['ID']) and np.array_equal(probabilities.prob,b['score'])
    sub=pd.read_csv(native/'outputs/submission.csv');assert np.array_equal(sub.ID,b['ID']) and np.array_equal(sub.is_fraud,(b['score']>=threshold).astype(int))
    sample=pd.read_csv('C:/Users/FeixueOuyang/Downloads/Dummy (1).csv')
    rawids=pd.read_csv(ROOT/'fraudTest.csv',usecols=['ID']).ID
    assert sub.ID.is_unique and set(sub.ID)==set(sample.ID)==set(rawids) and sub.is_fraud.isin([0,1]).all()
    ready=sub.set_index('ID').loc[sample.ID].reset_index();ready.to_csv(native/'submission_teammate_original_ready.csv',index=False)
    assert ready.columns.tolist()==['ID','is_fraud'] and np.array_equal(ready.ID,sample.ID)
    import catboost,sklearn
    q=dict(all_passed=True,source_sha256=sha256(HERE/'source/fraud_detection_final.ipynb'),source_code_cells_unchanged=True,
        dataset_adaptation='After unchanged original config cell1, DATA_DIR/OUT_DIR paths only overridden. Exact algorithm cells executed.',
        runtime=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,catboost=catboost.__version__,sklearn=sklearn.__version__),
        original_notebook_python='3.10.19; other dependency versions not pinned',threshold=threshold,original_scan_claimed_utility=int(claimed),
        actual_threshold_utility=actual,tie_safe_choice=select_threshold(a['y'],a['score']),scan_threshold_reconciles=actual==int(claimed),pooled_oof_metrics=metrics,
        notebook_saved_reference=dict(utility=492410,threshold_rounded=.0175,test_flag_rate_rounded=.029823),utility_difference_from_saved=actual-492410,
        test_rows=len(ready),test_flags=int(ready.is_fraud.sum()),test_flag_rate=float(ready.is_fraud.mean()),native_submission_sha256=sha256(native/'outputs/submission.csv'),ready_submission_sha256=sha256(native/'submission_teammate_original_ready.csv'),
        native_weights_saved=False,no_upload_or_push=True,private_or_new_public_score=None,
        metadata_recovery='CatBoost1.2.8 normalizes thread_count=-1 away already at construction. Original source call verified with fresh constructor observation, original native depth/trees/LR/seed and all completed code cells checked. No training repeated.',
        feature_importance_note='Original cell14 executed, but final importance Series not persisted before metadata assertion; no retraining solely to regenerate importance.',
        limitations='Six-block CV includes future labels for earlier blocks; pooled threshold chosen/evaluated on same OOF labels. Original same-second semantics and original threshold function preserved.')
    write_json(native/'qa.json',q)
    write_json(native/'progress.json',dict(stage='complete; QA recovered from original outputs',fits=7,retrained_fits=0))
    write_json(HERE/'qa/native_metadata_recovery.json',dict(all_passed=True,original_raw_constructor_call=observed,normalized_constructor_parameters=normalized,normalization_precedes_fit=True,all_original_cells_executed=True,original_oof_and_test_csvs_match_compact_scores_exactly=True,retrained_fits=0,finalizer_sha256=sha256(HERE/'finalize_native.py')))
    print('NATIVE_QA_RECOVERED_ZERO_RETRAIN',flush=True)

if __name__=='__main__':main()
