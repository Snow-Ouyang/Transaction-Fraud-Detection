"""Execute every original teammate code cell, without editing its source.
Only DATA_DIR/OUT_DIR path configuration after original cell1 and post-cell observation are added.
"""
from pathlib import Path
import contextlib,hashlib,io,json,os,platform,sys,time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'core_baseline'))
sys.path.insert(0,str(HERE.parent/'core_baseline/.deps'))
from run_core import write_json,sha256,select_threshold,evaluate

class Tee(io.StringIO):
    def __init__(self,stream):super().__init__();self.stream=stream
    def write(self,s):self.stream.write(s);self.stream.flush();return super().write(s)
    def flush(self):self.stream.flush()

def main():
    native=HERE/'native';native.mkdir(parents=True,exist_ok=True)
    if (native/'qa.json').exists():
        assert json.loads((native/'qa.json').read_text(encoding='utf-8'))['all_passed'];print('NATIVE_REPLAY_ALREADY_COMPLETE',flush=True);return
    source=HERE/'source/fraud_detection_final.ipynb';nb=json.loads(source.read_text(encoding='utf-8'))
    original_codes={i:''.join(c['source']) for i,c in enumerate(nb['cells']) if c['cell_type']=='code'}
    executed=json.loads(source.read_text(encoding='utf-8'));namespace={'__name__':'__main__'}
    previous=Path.cwd();os.chdir(native)
    try:
        for i,code in original_codes.items():
            write_json(native/'progress.json',dict(stage='executing original cell',cell=i,code_sha256=hashlib.sha256(code.encode()).hexdigest()))
            tick=time.time();capture=Tee(sys.stdout)
            with contextlib.redirect_stdout(capture):exec(compile(code,str(source)+f':cell{i}','exec'),namespace)
            if i==1:
                namespace['DATA_DIR']=ROOT
                namespace['OUT_DIR']=native/'outputs'
                namespace['OUT_DIR'].mkdir(exist_ok=True)
            executed['cells'][i]['execution_count']=list(original_codes).index(i)+1
            executed['cells'][i]['outputs']=[dict(output_type='stream',name='stdout',text=capture.getvalue().splitlines(keepends=True))]
            executed['cells'][i].setdefault('metadata',{})['local_replay_seconds']=time.time()-tick
            (native/'executed.ipynb').write_text(json.dumps(executed,ensure_ascii=False,indent=1),encoding='utf-8')
            # Observations only: never mutate notebook variables, features, thresholds or model settings.
            if i==8:
                lab=namespace['lab'];features=namespace['FEATS']
                assert len(features)==50 and len(lab)==1402996
                cached=lab[features+['ID','ts','is_fraud']].copy()
                cached['peer_card_hash']=pd.util.hash_pandas_object(lab['card'],index=False).to_numpy(dtype='uint64')
                cached.to_pickle(native/'labeled_features.pkl')
                write_json(native/'feature_contract.json',dict(features=features,categorical=namespace['CAT_FEATS'],rows=len(lab),source_code_cells_unchanged=True,features_sha256=sha256(native/'labeled_features.pkl')))
            if i==10:
                np.savez_compressed(native/'oof_scores.npz',ID=namespace['lab'].ID.to_numpy(),fold=namespace['fold'],y=namespace['y'],score=namespace['oof'])
                write_json(native/'oof_parameters.json',dict(constructor=namespace['make_model']().get_params(),native_last_fold=namespace['m'].get_all_params()))
            if i==12:
                np.savez_compressed(native/'test_scores.npz',ID=namespace['prob'].index.to_numpy(),score=namespace['prob'].to_numpy())
                write_json(native/'final_parameters.json',dict(constructor=namespace['final'].get_params(),native=namespace['final'].get_all_params(),tree_count=namespace['final'].tree_count_,native_weights_saved=False))
        threshold=float(namespace['THRESHOLD']);y=namespace['y'];oof=namespace['oof']
        assert np.isfinite(oof).all() and np.isfinite(namespace['prob']).all()
        assert namespace['RUN_CV'] is True and namespace['SEED']==42 and namespace['CB_PARAMS']==dict(iterations=800,learning_rate=.05,depth=8)
        assert namespace['final'].get_params()['thread_count']==-1
        original_choice=namespace['best_threshold'](y,oof);assert original_choice[0]==threshold
        actual=int(namespace['utility'](y,(oof>=threshold).astype(int)));tie_safe=select_threshold(y,oof)
        metrics=evaluate(y,oof,threshold);assert metrics['utility']==actual
        submitted=pd.read_csv(native/'outputs/submission.csv');sample=pd.read_csv('C:/Users/FeixueOuyang/Downloads/Dummy (1).csv')
        assert len(submitted)==469843 and submitted.ID.is_unique and set(sample.ID)==set(submitted.ID)
        ready=submitted.set_index('ID').loc[sample.ID].reset_index()
        ready.to_csv(native/'submission_teammate_original_ready.csv',index=False)
        assert ready.columns.tolist()==['ID','is_fraud'] and ready.is_fraud.isin([0,1]).all()
        namespace['imp'].rename('importance').to_csv(native/'feature_importance.csv',index_label='feature')
        import catboost,sklearn
        result=dict(all_passed=True,source_sha256=sha256(source),source_code_cells_unchanged=True,
            dataset_adaptation='After original config cell1, only DATA_DIR=workspace root and OUT_DIR=native/outputs are overridden. All original code cells executed byte-for-byte; raw CSVs read only. Hardlink attempt failed before model fitting and is preserved in initial log.',
            runtime=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,catboost=catboost.__version__,sklearn=sklearn.__version__),
            original_notebook_python='3.10.19; teammate CatBoost/NumPy/Pandas versions not pinned in notebook',
            threshold=threshold,original_scan_claimed_utility=int(original_choice[1]),actual_threshold_utility=actual,tie_safe_choice=tie_safe,
            scan_threshold_reconciles=actual==int(original_choice[1]),pooled_oof_metrics=metrics,
            notebook_saved_reference=dict(utility=492410,threshold_rounded=.0175,test_flag_rate_rounded=.029823),
            utility_difference_from_saved=actual-492410,test_rows=len(ready),test_flags=int(ready.is_fraud.sum()),test_flag_rate=float(ready.is_fraud.mean()),
            native_submission_sha256=sha256(native/'outputs/submission.csv'),ready_submission_sha256=sha256(native/'submission_teammate_original_ready.csv'),
            private_or_new_public_score=None,no_upload_or_push=True,native_weights_saved=False,
            limitations='Original six-block CV uses future labels for earlier validation blocks; pooled threshold is selected and evaluated on same OOF labels. Same-second row-based histories and original threshold code deliberately preserved.')
        write_json(native/'qa.json',result);write_json(native/'progress.json',dict(stage='complete; original code replay QA passed',fits=7))
        print('NATIVE_REPLAY_COMPLETE',flush=True)
    finally:os.chdir(previous)

if __name__=='__main__':main()
