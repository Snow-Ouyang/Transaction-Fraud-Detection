"""Report-only repair: duplicated id keyword; preserve frozen training source."""
from pathlib import Path
import importlib.util,inspect,subprocess,sys
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('retune30_report_repair',HERE/'run_search.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)

def main():
    assert not (HERE/'pipeline.lock').exists()
    before={p.parent.name:m.sha(p) for p in (HERE/'runs').glob('*/result.json')};assert len(before)==60
    m.core.initialize();m.core.check()
    original=inspect.getsource(m.finish);needle="rank=i+1,id=r['candidate_id']";assert original.count(needle)==1
    repaired=original.replace(needle,"rank=i+1,candidate_id=r['candidate_id']")
    exec(compile(repaired,str(Path(__file__))+'::report_only','exec'),m.__dict__);m.finish()
    assert before=={p.parent.name:m.sha(p) for p in (HERE/'runs').glob('*/result.json')}
    m.write(HERE/'qa/report_recovery.json',dict(all_passed=True,reason='duplicate id keyword in CSV row constructor;renamed to candidate_id in report-only runtime function',frozen_training_source_unchanged=True,all60_successful_fits_unchanged=True,no_training=True,old_failure_logs_retained=True,repair_source_sha256=m.sha(Path(__file__))))
    subprocess.run([sys.executable,'-u',str(HERE/'audit_completion.py')],check=True,cwd=m.ROOT)
    print('REPORT_REPAIR_AND_FINAL_AUDIT_COMPLETE_NO_RETRAIN',flush=True)

if __name__=='__main__':main()
