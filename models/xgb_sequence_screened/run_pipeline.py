"""Wait existing feature preparation, then run only screen-passing candidates."""
from pathlib import Path
import json,subprocess,sys,time,traceback

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def main():
    try:
        print('WAIT_EXISTING_FEATURE_PREPARATION; do not duplicate',flush=True)
        while not (HERE/'feature_manifest.json').exists():
            log=(HERE/'feature_preparation.log').read_text(encoding='utf-8',errors='replace') if (HERE/'feature_preparation.log').exists() else ''
            if 'Traceback (most recent call last)' in log:raise RuntimeError('Existing feature preparation failed; see feature_preparation.log; no training started')
            time.sleep(20)
        assert read(HERE/'qa/features.json')['all_passed']
        print('CORRELATION_QA_READY; STARTING_RETAINED_ONLY',flush=True)
        subprocess.run([sys.executable,'-u',str(HERE/'run_iteration.py')],cwd=ROOT,check=True)
        subprocess.run([sys.executable,'-u',str(HERE/'audit_completion.py')],cwd=ROOT,check=True)
        print('PIPELINE_COMPLETE; POST_RUN_AUDIT_PASSED',flush=True)
    except Exception:
        (HERE/'pipeline_failure.json').write_text(json.dumps(dict(traceback=traceback.format_exc(),successful_fits_preserved=True),indent=2)+'\n',encoding='utf-8');raise

if __name__=='__main__':main()
