"""Use remaining authorized two-hour budget to finish the already declared pool."""
from pathlib import Path
import importlib.util, os, shutil, sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('capacity_completion_engine',HERE/'run_campaign.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)

def main():
    c.initialize();state=c.read(HERE/'state.json')
    assert state['status']=='complete' and not (HERE/'pipeline.lock').exists()
    plan=c.read(HERE/'plans/capacity.json')
    existing=c.read(HERE/'rounds/capacity.json')
    expected={c.identifier(x) for x in plan['planned_candidates']}
    actual={c.identifier(x['candidate']) for x in existing}
    if actual==expected:return
    assert c.now()<c.pd.Timestamp('2026-11-07T18:40:32Z')
    archive=HERE/'qa/first_time_cutoff';archive.mkdir(exist_ok=True)
    for name in ['FINAL.md','state.json','selected_model.json','qa/completion.json']:
        shutil.copy2(HERE/name,archive/Path(name).name)
    c.write(HERE/'qa/capacity_completion_authorization.json',dict(reason='Complete remaining candidates of the already declared20config pool within user-authorized90–120minutes; no new candidate definitions',initial_dispatch_deadline=c.P['dispatch_deadline'],completion_dispatch_deadline='2026-11-07T18:48:32Z',user_latest_end='2026-11-07T19:00:32Z',source_plan_sha256=c.sha(HERE/'plans/capacity.json'),entry_sha256=c.sha(__file__),already_complete_candidates=len(actual),planned_candidates=len(expected)))
    c.P['dispatch_deadline']='2026-11-07T18:48:32Z'
    state['status']='running_capacity_completion';c.write(HERE/'state.json',state)
    lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        rows=c.batch(plan['planned_candidates'],'capacity_completion')
        c.promote(rows,state,'capacity_completion')
        c.finish(state)
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
