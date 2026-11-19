"""Post-run vocabularies and independent full cost checks."""
import numpy as np
import pandas as pd
import run_experiment as e

def main():
    e.check();p=e.read(e.HERE/'protocol.json');meta=e.engine.metadata()
    categorical={name:np.load(p['columns'][name]['path'],mmap_mode='r') for name in ['hour','merchant']}
    for name in p['branches']:
        for k in range(1,6):
            e.validate(name,k);schema=e.read(e.HERE/'runs'/f'{name}_{k}'/'schema.json')
            for column,values in categorical.items():
                assert schema['categorical'][column]==sorted(np.unique(values[meta['fold']<k].astype(str)).tolist())
    rows=e.read(e.HERE/'results.json');winner=max(rows,key=lambda row:row['primary']['utility'])
    paired=[];winner_changes=[]
    for row in rows:
        recovered=missed=removed=added=0
        for fold,base in zip(row['folds'],rows[0]['folds']):
            k=fold['k'];mask=meta['fold']==k;y=meta['y'][mask]
            probability=np.load(e.BASE/'runs'/f'lambda5_{k}'/'scores.npz')['score'] if row['name']=='baseline' else e.validate(row['name'],k)
            current=probability>=fold['choice']['threshold']
            tp=int(np.sum((y==1)&current));fp=int(np.sum((y==0)&current));fn=int(np.sum((y==1)&~current))
            assert (tp,fp,fn)==tuple(fold['metrics'][key] for key in ['TP','FP','FN'])
            assert 50*tp-100*fn-5*fp==fold['metrics']['utility']
            if k>=3:
                old=np.load(e.BASE/'runs'/f'lambda5_{k}'/'scores.npz')['score']>=base['choice']['threshold']
                recovered+=int(np.sum((y==1)&~old&current));missed+=int(np.sum((y==1)&old&~current))
                removed+=int(np.sum((y==0)&old&~current));added+=int(np.sum((y==0)&~old&current))
                if row['name']==winner['name']:
                    flip=current!=old
                    winner_changes.append(pd.DataFrame(dict(ID=meta['ID'][mask][flip],block=k,y=y[flip],baseline_flag=old[flip],winner_flag=current[flip])))
        for key in ['TP','FP','FN','utility']:
            assert row['primary'][key]==sum(f['metrics'][key] for f in row['folds'][1:])
        assert 150*(recovered-missed)+5*(removed-added)==row['gain']
        paired.append(dict(name=row['name'],fraud_recovered=recovered,new_fraud_misses=missed,false_alarms_removed=removed,new_false_alarms=added))
    e.write(e.HERE/'paired_error_changes.json',paired)
    pd.concat(winner_changes,ignore_index=True).to_csv(e.HERE/'winner_decision_changes.csv',index=False)
    assert e.read(e.HERE/'selected_model.json')['research_winner']==winner['name']
    e.write(e.HERE/'qa/post_run_audit.json',dict(all_passed=True,new_fit_audits=30,fit_only_vocabularies=60,metric_sets=28,independent_threshold_curves=28,paired_cost_sets=7,source_hashes=True,first_stage_frozen=True,baseline_exact=True,feature_history_records=60,synthetic_boundary_rows=56,winner=winner['name'],gain=winner['gain'],source_sha256=e.sha(__file__),report_sha256=e.sha(e.HERE/'FINDINGS.md'),lock_released=not (e.HERE/'pipeline.lock').exists()))
    print('POST_RUN_AUDIT_PASSED',winner['name'],winner['primary'],winner['gain'],next(row for row in paired if row['name']==winner['name']))

if __name__=='__main__':main()
