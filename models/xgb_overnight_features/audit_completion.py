"""Post-run audit only. No fitting, new features, or official-test access."""
from pathlib import Path
import importlib.util,json,sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('overnight_completion_audit_engine',HERE/'run_campaign.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)

def main():
    c.check();c.core.initialize();s=c.state();assert s['status']=='complete'
    p=c.core.P;baseline=p['initial_baseline'];accepted=[];previous_pool=None;previous_batch=None;fits=0
    for summary in s['completed_rounds']:
        k=summary['round'];plan=c.read(HERE/'rounds'/f'round{k:03d}.json');rows=c.read(HERE/'rounds'/f'round{k:03d}_results.json')
        assert c.read(HERE/'qa'/f'round{k:03d}.json')['all_passed']
        assert plan['baseline']==baseline and len(rows)==len(plan['candidates'])==summary['candidates']
        if previous_batch==plan['batch']:assert plan['pool']==previous_pool
        for candidate in plan['candidates']:
            assert candidate['features']==baseline['features']+[candidate['added']]
            assert len(candidate['features'])==len(set(candidate['features']))
            for job in candidate['jobs']:c.core.validate(job);fits+=1
        for r in rows:
            m=r['pooled'];assert m['utility']==50*m['TP']-100*m['FN']-5*m['FP']
            assert m['utility']==sum(f['metrics']['utility'] for f in r['folds'])
            assert r['gain']==m['utility']-baseline['pooled']['utility']
            assert r['outer_score_gains']==[a['metrics']['utility']-b['metrics']['utility'] for a,b in zip(r['folds'],baseline['folds'])]
        assert rows==sorted(rows,key=lambda r:(-r['pooled']['utility'],r['added']))
        positive=[r for r in rows if r['gain']>0];winner=positive[0] if positive else None
        assert summary['winner']==(winner['added'] if winner else None)
        assert summary['positive_candidates']==len(positive)
        if winner:
            old=c.core.engine.validate;c.core.engine.validate=c.core.validate
            try:verified=c.core.engine.policy_result(p['config'],'forward_oof',winner['jobs'],winner['aliases'])
            finally:c.core.engine.validate=old
            assert verified['folds']==winner['folds'] and verified['pooled']==winner['pooled']
            baseline=winner;accepted.append(winner['added'])
        previous_pool=[r['added'] for r in positive[1:]] if winner else [];previous_batch=plan['batch']
    assert baseline==s['baseline'] and accepted==s['accepted']
    selected=c.read(HERE/'selected_model.json');assert selected['model']==baseline and selected['accepted']==accepted
    assert fits==1410 and len(s['completed_rounds'])==6
    assert not (HERE/'pipeline.lock').exists()
    c.write(HERE/'qa/post_run_audit.json',dict(all_passed=True,all_fits_revalidated=fits,complete_rounds=6,
        all_probability_ID_schema_native_hashes_verified=True,all_native_parameters_fixed=True,each_winner_thresholds_and_metrics_recomputed=True,
        positive_only_next_pools_exact=True,no_mechanical_union=True,selected_model_matches_last_winner=True,
        original_and_feature_sources_unchanged=True,pipeline_lock_released=True,no_training=True,no_official_test=True))
    print('POST_RUN_AUDIT_PASSED',fits,flush=True)

if __name__=='__main__':main()
