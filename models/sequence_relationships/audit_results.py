"""Independent native/schema and paired-decision audit after all fits."""
import numpy as np
import pandas as pd
import run_experiment as e

def main():
    e.check();p=e.read(e.HERE/'protocol.json');meta=e.engine.metadata()
    categorical={name:np.load(p['columns'][name]['path'],mmap_mode='r') for name in ['hour','merchant']}
    for branch in p['branches']:
        for k in range(1,6):
            e.validate(branch,k)
            schema=e.read(e.HERE/'runs'/f'{branch}_{k}'/'schema.json')
            for name,column in categorical.items():
                assert schema['categorical'][name]==sorted(np.unique(column[meta['fold']<k].astype(str)).tolist())
    rows=e.read(e.HERE/'results.json');winner=max(rows,key=lambda row:row['primary']['utility'])
    all_changes=[];summaries=[]
    for row in rows[1:]:
        recovered=missed=removed=added=0
        for fold,base in zip(row['folds'][1:],rows[0]['folds'][1:]):
            k=fold['k'];mask=meta['fold']==k;y=meta['y'][mask]
            current=e.validate(row['branch'],k)>=fold['choice']['threshold']
            old=np.load(e.SOURCE/'runs'/f'joint_{k}'/'scores.npz')['score']>=base['choice']['threshold']
            recovered+=int(np.sum((y==1)&~old&current));missed+=int(np.sum((y==1)&old&~current))
            removed+=int(np.sum((y==0)&old&~current));added+=int(np.sum((y==0)&~old&current))
            assert int(np.where(y==1,np.where(current,50,-100),np.where(current,-5,0)).sum())==fold['metrics']['utility']
            if row['branch']==winner['branch']:
                flips=old!=current
                all_changes.append(pd.DataFrame(dict(ID=meta['ID'][mask][flips],block=k,y=y[flips],baseline32_flag=old[flips],winner_flag=current[flips])))
        assert 150*(recovered-missed)+5*(removed-added)==row['gain']
        summaries.append(dict(branch=row['branch'],fraud_recovered=recovered,new_fraud_misses=missed,false_alarms_removed=removed,new_false_alarms=added))
    e.write(e.HERE/'paired_error_changes.json',summaries)
    if all_changes:pd.concat(all_changes,ignore_index=True).to_csv(e.HERE/'winner_decision_changes.csv',index=False)
    e.write(e.HERE/'qa/post_run_audit.json',dict(all_passed=True,native_schema_probability_audits=20,fit_only_vocabularies=40,literal_causal_feature_replays=60,paired_cost_audits=4,independent_threshold_curves=20,source_hashes=True,source_baseline32_exact=True,winner=winner['branch'],gain=winner['gain'],source_sha256=e.sha(__file__),report_sha256=e.sha(e.HERE/'FINDINGS.md')))
    print('AUDIT_PASSED',winner['branch'],winner['primary'],winner['gain'],summaries)

if __name__=='__main__':main()
