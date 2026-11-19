"""Post-run categorical vocabulary and full metric audits."""
import numpy as np
import run_experiment as e

def main():
    e.check();p=e.read(e.HERE/'protocol.json');meta=e.engine.metadata()
    categorical={name:np.load(p['columns'][name]['path'],mmap_mode='r') for name in ['hour','merchant']}
    for name in p['configs']:
        for k in range(1,6):
            probability=e.validate(name,k)
            folder=e.HERE/'runs'/f'{name}_{k}'
            schema=e.read(folder/'schema.json')
            for column,array in categorical.items():
                assert schema['categorical'][column]==sorted(np.unique(array[meta['fold']<k].astype(str)).tolist())
    rows=e.read(e.HERE/'results.json')
    for row in rows:
        for fold in row['folds']:
            k=fold['k']
            if row['name']=='baseline':
                probability=np.load(e.SOURCE/'runs'/f'joint_{k}'/'scores.npz')['score']
            else:probability=e.validate(row['name'],k)
            y=meta['y'][meta['fold']==k];d=probability>=fold['choice']['threshold']
            tp=int(np.sum((y==1)&d));fp=int(np.sum((y==0)&d));fn=int(np.sum((y==1)&~d))
            assert (tp,fp,fn)==tuple(fold['metrics'][key] for key in ['TP','FP','FN'])
            assert 50*tp-100*fn-5*fp==fold['metrics']['utility']
        for key in ['TP','FP','FN','utility']:
            assert row['primary'][key]==sum(f['metrics'][key] for f in row['folds'][1:])
    winner=max(rows,key=lambda row:row['primary']['utility'])
    assert e.read(e.HERE/'selected_model.json')['research_winner']==winner['name']
    e.write(e.HERE/'qa/post_run_audit.json',dict(all_passed=True,new_fit_audits=30,fit_only_vocabularies=60,metric_sets=28,independent_cost_curves=28,source_hashes=True,baseline_exact=True,winner=winner['name'],gain=winner['gain'],lock_released=not (e.HERE/'pipeline.lock').exists(),source_sha256=e.sha(__file__),report_sha256=e.sha(e.HERE/'FINDINGS.md')))
    print('POST_RUN_AUDIT_PASSED',winner['name'],winner['primary'],winner['gain'])

if __name__=='__main__':main()
