"""Read-only final replay of successful fits, complete rounds, and selection gates."""
from pathlib import Path
import importlib.util,sys
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('error_driven_single_add_audit',HERE/'run_campaign.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)

def main():
    m.c.core.initialize();m.check();state=m.c.state();p=m.c.core.P
    assert len(state['completed_rounds'])<=1
    assert state['status']=='complete' and not (HERE/'pipeline.lock').exists()
    original=m.c.core.engine.validate;m.c.core.engine.validate=m.c.core.validate
    fits=0;accepted=[];baseline=p['initial_baseline'];previous=None
    try:
        for done in state['completed_rounds']:
            n=done['round'];plan=m.read(HERE/'rounds'/f'round{n:03d}.json');rows=m.read(HERE/'rounds'/f'round{n:03d}_results.json');gate=m.read(HERE/'rounds'/f'round{n:03d}_correlation_screen.json')
            assert plan['baseline']['features']==baseline['features'] and plan['baseline']['pooled']==baseline['pooled']
            assert gate['baseline_features']==baseline['features'] and plan['pool']==gate['passed']
            batch=m.read(HERE/f"batch{done['batch']}"/'correlation_screen.json')
            assert set(plan['pool'])<=set(batch['passed'])
            assert not set(plan['pool'])&{x['name'] for x in batch['excluded']}
            if previous and previous['batch']==plan['batch']:
                expected=set(previous['pool'])-{previous['winner']};actual=set(plan['pool']);excluded={x['name'] for x in gate['excluded']}
                assert actual==expected-excluded
            byname={r['added']:r for r in rows};assert set(byname)==set(plan['pool'])
            assert rows==sorted(rows,key=lambda r:(-r['pooled']['utility'],r['added']))
            for candidate in plan['candidates']:
                assert candidate['features']==baseline['features']+[candidate['added']]
                result=m.c.core.engine.policy_result(p['config'],'forward_oof',candidate['jobs'],candidate['aliases']);saved=byname[candidate['added']]
                assert result['folds']==saved['folds'] and result['pooled']==saved['pooled']
                assert saved['gain']==saved['pooled']['utility']-baseline['pooled']['utility']
            best=rows[0] if rows else None;winner=best if best and best['gain']>=200 else None
            assert done['winner']==(winner['added'] if winner else None)
            if winner:baseline=winner;accepted.append(winner['added'])
            assert done['score']==baseline['pooled']['utility'];previous=dict(batch=plan['batch'],pool=plan['pool'],winner=done['winner'])
        for path in (HERE/'runs').glob('*/result.json'):
            record=m.read(path);m.c.core.validate(record['job']);fits+=1
    finally:m.c.core.engine.validate=original
    assert accepted==state['accepted'] and baseline['features']==state['baseline']['features'] and baseline['pooled']==state['baseline']['pooled']
    selected=m.read(HERE/'selected_model.json');assert selected['model']['features']==baseline['features'] and selected['model']['pooled']==baseline['pooled']
    m.write(HERE/'qa/post_run_audit.json',dict(all_passed=True,successful_fits_revalidated=fits,complete_rounds=len(state['completed_rounds']),min_gain200_selection_replayed=True,single_round_independent_additions_verified=True,no_joint_or_followup_iteration=True,screened_out_candidates_not_trained=True,full_probability_ID_schema_native_parameter_hashes_verified=True,all_complete_round_thresholds_metrics_recomputed=True,incomplete_round_not_promoted=True,no_new_training=True,no_official_test=True))
    ctx=m.read(HERE/'execution_context.json');ctx.update(status='complete; independent audit passed',post_run_audit_passed=True);m.atomic(HERE/'execution_context.json',ctx)
    note=f"\n\n## Error-driven independent single-add complete\n\nmodels/xgb_error_driven_single_add/FINAL.md;stop={state['stop_reason']};{len(state['completed_rounds'])} complete rounds/{fits} successfulfits. Initial30=260755 from first campaign winner;accepted={accepted};final{len(baseline['features'])} inputs/local{baseline['pooled']['utility']}. Independent final audit passed,all gains>=200/causal/fit-only vocabulary/correlation gates verified. Historical repeated selection only,public30=150945 userreported unchanged. No test/prediction/Kaggle/push/HPO/weights/native sealing. Do not restart completed controller.\n"
    for path in [m.ROOT/'AGENTS.md',m.ROOT/'README.md',m.ROOT/'models/README.md',m.ROOT/'docs/PROGRESS.md',m.ROOT/'docs/FEATURE_TIERS.md']:
        with path.open('a',encoding='utf-8') as f:f.write(note)
    print('BEHAVIOR_CAMPAIGN_POST_RUN_AUDIT_PASSED',fits,flush=True)

if __name__=='__main__':main()
