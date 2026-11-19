"""User-authorized continuation ONLY after the original soft-budget stop.

Never interrupts/duplicates an active controller. Frozen sources and plan remain
unchanged; saved successful fits are validated and reused by the original engine.
"""
from pathlib import Path
import importlib.util,json,shutil,sys
import pandas as pd

HERE=Path(__file__).resolve().parent

def main():
    assert not (HERE/'pipeline.lock').exists(),'Existing controller lock; do not launch another'
    read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
    s=read(HERE/'state.json');ctx=read(HERE/'execution_context.json')
    assert s['status']=='complete' and s['stop_reason']=='SOFT_TIME_BUDGET'
    assert ctx['status']=='complete; final QA passed' and ctx['stop_reason']=='SOFT_TIME_BUDGET'
    assert read(HERE/'continuation_authorization.json')['continue_until_local_convergence']
    spec=importlib.util.spec_from_file_location('peer_behavior_authorized_continuation',HERE/'run_iteration.py')
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    m.check()
    stamp=pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%SZ');archive=HERE/'budget_stops'/stamp;archive.mkdir(parents=True,exist_ok=False)
    for name in ['state.json','execution_context.json','progress.json','selected_model.json','FINAL.md','qa/completion.json','timings.csv']:
        path=HERE/name
        if path.exists():
            dest=archive/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    m.write(archive/'continuation_record.json',dict(user_scope='Continue until no positive candidate, supersedes soft dispatch limit only.',
        original_plan_sha256=m.sha(HERE/'plan.json'),original_controller_sha256=m.sha(HERE/'run_iteration.py'),wrapper_sha256=m.sha(Path(__file__)),
        successful_fits_retained=True,old_budget_artifacts_preserved=True,no_parameter_or_feature_or_evaluation_change=True))
    s['status']='running';s['resumed_after_soft_budget_utc']=pd.Timestamp.now(tz='UTC').isoformat();s.pop('stop_reason',None)
    m.c.atomic(HERE/'state.json',s)
    ctx.update(status='resuming until local convergence',continuation_wrapper='models/xgb_peer_behavior/resume_until_convergence.py')
    m.c.atomic(HERE/'execution_context.json',ctx)
    # Finite candidate pool shrinks on every successful round. Override only the
    # now-superseded dispatch clock, not fixed train/validation/features/ranking.
    m.c.remaining=lambda:1e12
    sys.argv=[str(Path(__file__))]
    m.main()

if __name__=='__main__':main()
