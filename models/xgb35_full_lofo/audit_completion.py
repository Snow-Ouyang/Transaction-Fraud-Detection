"""Recheck all35 rankings, including cached folds; no fitting or test use."""
from pathlib import Path
import importlib.util,sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('all35_lofo_postrun_engine',HERE/'run_lofo.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)

def main():
    m.core.check();m.initialize();p=m.core.P
    assert m.read(HERE/'qa/completion.json')['all_passed']
    rows=m.read(HERE/'results.json');assert len(rows)==len(p['candidates'])==35
    assert rows==sorted(rows,key=lambda r:(r['score_loss'],r['removed']))
    assert {r['removed'] for r in rows}==set(p['features'])
    bycolumn={r['removed']:r for r in rows};fits=0;old=m.core.engine.validate;m.core.engine.validate=m.validate
    try:
        for candidate in p['candidates']:
            assert candidate['features']==[f for f in p['features'] if f!=candidate['removed']]
            for job in candidate['jobs']:m.validate(job);fits+=1
            result=m.core.engine.policy_result(p['config'],'forward_oof',candidate['jobs'],candidate['aliases'])
            saved=bycolumn[candidate['removed']]
            assert result['folds']==saved['folds'] and result['pooled']==saved['pooled']
            assert saved['score_loss']==260195-result['pooled']['utility']==150*saved['delta_FN']+5*saved['delta_FP']
    finally:m.core.engine.validate=old
    assert fits==175 and len(p['reused'])==10 and len(list((HERE/'runs').glob('*/result.json')))==165
    assert not (HERE/'pipeline.lock').exists()
    m.write(HERE/'qa/post_run_audit.json',dict(all_passed=True,candidates=35,all_candidate_fits_verified=175,new_fits=165,reused_fits=10,
        all_metrics_and_thresholds_recomputed=True,all_feature_deletions_once_and_ordered=True,all_native_parameters_probability_ID_schema_hashes_verified=True,
        ascending_score_loss_and_cost_decomposition_verified=True,frozen_sources_unchanged=True,no_auto_feature_selection=True,no_training=True,no_official_test=True))
    print('ALL35_POST_RUN_AUDIT_PASSED',fits,flush=True)

if __name__=='__main__':main()
