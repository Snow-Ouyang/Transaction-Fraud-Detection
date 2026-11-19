"""Read-only post-run model/source/selection audit, no training or test access."""
from pathlib import Path
import importlib.util,sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('sequence_screened_postrun_engine',HERE/'run_iteration.py')
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)

def main():
    m.check();m.c.core.initialize();s=m.c.state();assert s['status']=='complete' and s['stop_reason']=='NO_REMAINING_POSITIVE_CANDIDATES'
    p=m.c.core.P;baseline=p['initial_baseline'];accepted=[];nextpool=None;fits=0
    for summary in s['completed_rounds']:
        k=summary['round'];plan=m.read(HERE/'rounds'/f'round{k:03d}.json');rows=m.read(HERE/'rounds'/f'round{k:03d}_results.json')
        assert m.read(HERE/'qa'/f'round{k:03d}.json')['all_passed'] and plan['baseline']==baseline
        assert len(rows)==len(plan['candidates'])==summary['candidates']
        if nextpool is not None:assert plan['pool']==nextpool
        for candidate in plan['candidates']:
            assert candidate['features']==baseline['features']+[candidate['added']]
            assert len(set(candidate['features']))==len(candidate['features'])
            for job in candidate['jobs']:m.c.core.validate(job);fits+=1
        for r in rows:
            a=r['pooled'];assert a['utility']==50*a['TP']-100*a['FN']-5*a['FP']
            assert a['utility']==sum(f['metrics']['utility'] for f in r['folds'])
            assert r['gain']==a['utility']-baseline['pooled']['utility']
        assert rows==sorted(rows,key=lambda r:(-r['pooled']['utility'],r['added']))
        positive=[r for r in rows if r['gain']>0];winner=positive[0] if positive else None
        assert summary['winner']==(winner['added'] if winner else None) and summary['positive_candidates']==len(positive)
        if winner:
            old=m.c.core.engine.validate;m.c.core.engine.validate=m.c.core.validate
            try:verified=m.c.core.engine.policy_result(p['config'],'forward_oof',winner['jobs'],winner['aliases'])
            finally:m.c.core.engine.validate=old
            assert verified['folds']==winner['folds'] and verified['pooled']==winner['pooled']
            baseline=winner;accepted.append(winner['added'])
        nextpool=[r['added'] for r in positive[1:]] if winner else []
    assert not nextpool and not s['pool'] and baseline==s['baseline'] and accepted==s['accepted']
    selected=m.read(HERE/'selected_model.json');assert selected['model']==baseline and selected['accepted']==accepted
    assert fits==sum(5*r['candidates'] for r in s['completed_rounds']) and not (HERE/'pipeline.lock').exists()
    m.write(HERE/'qa/post_run_audit.json',dict(all_passed=True,fits_revalidated=fits,complete_rounds=len(s['completed_rounds']),
        native_parameters_probability_schema_ID_hashes_verified=True,winning_thresholds_and_metrics_recomputed=True,
        positive_only_next_pools_exact=True,selected_matches_last_winner=True,no_remaining_positive_candidates=True,
        sources_and_feature_hashes_unchanged=True,pipeline_lock_released=True,no_training=True,no_official_test=True))
    print('POST_RUN_AUDIT_PASSED',fits,flush=True)

if __name__=='__main__':main()
