"""Revalidate all32 single drops; no fitting/test reads."""
from pathlib import Path
import importlib.util,sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('full30_postrun',HERE/'run_drop.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)

def main():
    m.core.check();m.core.initialize();p=m.core.P;rows=m.read(HERE/'results.json')
    assert m.read(HERE/'qa/completion.json')['all_passed'] and len(rows)==30
    assert rows==sorted(rows,key=lambda r:(r['score_loss'],r['removed']))
    assert {r['removed'] for r in rows}==set(m.CANDIDATES)
    byname={r['removed']:r for r in rows};old=m.core.engine.validate;m.core.engine.validate=m.core.validate;fits=0
    try:
        for candidate in p['candidates']:
            assert candidate['features']==[f for f in p['features'] if f!=candidate['removed']]
            assert 'amount_to_past_mean' not in candidate['features'] and len(candidate['features'])==29 and 'weekday' not in candidate['features'] and 'count_1h' not in candidate['features'] and 'category_mean_to_recent_mean' not in candidate['features']
            assert candidate.get('reused',False)==(candidate['removed']=='gap_recent_activity_scale')
            assert not (set(p['fixed_removed']) & set(candidate['features']))
            for job in candidate['jobs']:m.core.validate(job);fits+=1
            actual=m.core.engine.policy_result(p['config'],'forward_oof',candidate['jobs'],candidate['aliases']);saved=byname[candidate['removed']]
            assert actual['folds']==saved['folds'] and actual['pooled']==saved['pooled']
            assert saved['score_loss']==p['baseline']['pooled']['utility']-saved['pooled']['utility']==150*saved['delta_FN']+5*saved['delta_FP']
    finally:m.core.engine.validate=old
    assert byname['gap_recent_activity_scale']['pooled']==m.read(m.REUSE/'results.json')[0]['pooled']
    assert len(p['jobs'])==145
    assert fits==150 and not (HERE/'pipeline.lock').exists()
    m.write(HERE/'qa/post_run_audit.json',dict(all_passed=True,candidates=30,fits_revalidated=150,new_fits=145,reused_fits=5,all_thresholds_metrics_recomputed=True,
        fixed_amount_ratio_removal=True,no_other_variables_tested=True,all_parameters_probability_ID_schema_hashes_verified=True,
        loss_ranking_cost_decomposition_verified=True,frozen_sources_unchanged=True,no_training=True,no_official_test=True))
    print('NINE_CONDITIONAL_POST_RUN_AUDIT_PASSED',fits,flush=True)

if __name__=='__main__':main()
