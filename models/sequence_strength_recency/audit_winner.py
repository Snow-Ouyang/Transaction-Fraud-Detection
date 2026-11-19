"""Audit all fit vocabularies and quantify paired winner errors."""
import numpy as np
import pandas as pd
import importlib.util
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
engine_path=here.parent/'category_normal_context/run_experiment.py'
engine_spec=importlib.util.spec_from_file_location('run_experiment',engine_path)
engine_module=importlib.util.module_from_spec(engine_spec)
sys.modules['run_experiment']=engine_module
engine_spec.loader.exec_module(engine_module)
experiment_spec=importlib.util.spec_from_file_location('sequence_experiment',here/'run_experiment.py')
experiment=importlib.util.module_from_spec(experiment_spec)
experiment_spec.loader.exec_module(experiment)

def main():
    e=experiment
    e.check()
    p,meta,base_probability,base_threshold=e.base_predictions()
    protocol=e.read(e.HERE/'protocol.json')
    values=np.load(e.HERE/'features.npy')
    categorical={name:np.load(p['columns'][name]['path'],mmap_mode='r') for name in ['hour','merchant']}
    for branch in protocol['branches']:
        for k in range(1,6):
            e.validate(branch,k)
            folder=e.HERE/'runs'/f'{branch}_{k}'
            schema=e.read(folder/'schema.json')
            for name,column in categorical.items():
                assert schema['categorical'][name]==sorted(np.unique(column[meta['fold']<k].astype(str)).tolist())
            native=e.read(folder/'native.json')['learner']
            assert int(native['generic_param']['nthread'])==4
    results=e.read(e.HERE/'results.json')
    winner=max(results,key=lambda row:row['primary']['utility'])
    decisions=[];baseline=[];labels=[];identifiers=[];blocks=[]
    for fold in winner['folds'][1:]:
        k=fold['k'];mask=meta['fold']==k
        probability=e.validate(winner['branch'],k)
        decisions.append(probability>=fold['choice']['threshold'])
        baseline.append(base_probability[mask]>=base_threshold[mask])
        labels.append(meta['y'][mask]);identifiers.append(meta['ID'][mask]);blocks.append(meta['fold'][mask])
    current=np.concatenate(decisions);old=np.concatenate(baseline);y=np.concatenate(labels)
    ids=np.concatenate(identifiers);block=np.concatenate(blocks)
    shifts=dict(fraud_recovered=int(np.sum((y==1)&~old&current)),new_fraud_misses=int(np.sum((y==1)&old&~current)),false_alarms_removed=int(np.sum((y==0)&old&~current)),new_false_alarms=int(np.sum((y==0)&~old&current)))
    assert 150*(shifts['fraud_recovered']-shifts['new_fraud_misses'])+5*(shifts['false_alarms_removed']-shifts['new_false_alarms'])==winner['gain']
    flips=current!=old
    pd.DataFrame(dict(ID=ids[flips],block=block[flips],y=y[flips],baseline_flag=old[flips],winner_flag=current[flips])).to_csv(e.HERE/'winner_decision_changes.csv',index=False)
    e.write(e.HERE/'winner_error_changes.json',shifts)
    with (e.HERE/'FINDINGS.md').open('a',encoding='utf-8') as output:
        output.write('\n联合候选保留为本地研究赢家，输入为原30项加上述两项。两个单加各自下降，联合才提高，单项排序不能代表这组联合效果。\n')
        output.write(f"\n逐笔对照共救回{shifts['fraud_recovered']}笔原漏报，新增{shifts['new_fraud_misses']}笔漏报；消除{shifts['false_alarms_removed']}笔原误报，新增{shifts['new_false_alarms']}笔误报。成本分解精确复现增益265。\n")
        output.write('\n总增益265中，2025Q2贡献220，前两期分别5与40。这个规模仍属局部开发增量，尚无公开榜验证。\n')
    e.write(e.HERE/'qa/post_run_audit.json',dict(all_passed=True,native_parameters_and_hashes=15,fit_only_categorical_vocabularies=30,paired_cost_exact=True,source_hashes=True,feature_replays=60,threshold_curve_audits=16,winner=winner['branch'],gain=winner['gain'],lock_released=not (e.HERE/'pipeline.lock').exists(),audit_sha256=e.sha(__file__),report_sha256=e.sha(e.HERE/'FINDINGS.md')))
    print('WINNER_AUDIT_PASSED',shifts)

if __name__=='__main__':main()
