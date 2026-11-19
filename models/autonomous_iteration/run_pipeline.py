"""Sequential local controller: finish factorial, construct audited crosses, run42 fits.
No intermediate model score inspection, no uploads. Agent follow-up reviews phase2.
"""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
DEPENDENCY=ROOT/'models/category_frequency_depth'
CROSS=ROOT/'models/unused_cross'

def write(stage,**extra):
    (HERE/'state.json').write_text(json.dumps(dict(stage=stage,controller_pid=os.getpid(),updated_unix=time.time(),**extra),ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    HERE.mkdir(exist_ok=True)
    lock=HERE/'pipeline.lock'
    try:fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise SystemExit('Controller lock exists; inspect saved process/session rather than starting duplicate jobs.')
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        if not (CROSS/'qa/features.json').exists():
            write('building_cross_features')
            with (CROSS/'feature_build.log').open('a',encoding='utf-8') as log:
                subprocess.run([sys.executable,'-u',str(CROSS/'feature_builder.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
        assert json.loads((CROSS/'qa/features.json').read_text(encoding='utf-8'))['all_passed']
        write('waiting_for_factorial_completion',instruction='Current factorial runner remains unchanged; no score reads until completion.')
        while True:
            qa=DEPENDENCY/'qa/verification.json';report=DEPENDENCY/'FINDINGS.md';log=DEPENDENCY/'execution.log'
            tail=log.read_text(encoding='utf-8',errors='replace')[-3000:] if log.exists() else ''
            if 'Traceback (most recent call last)' in tail:raise RuntimeError('Factorial failed; preserve successful folds, inspect error before resume.')
            if qa.exists() and report.exists() and 'ALL_COMPLETE' in tail:
                assert json.loads(qa.read_text(encoding='utf-8'))['all_passed'];break
            time.sleep(300)
        write('running_cross_increment_42fits',workers=6,instruction='No duplicate start. Agent heartbeat reviews only after all folds/QA complete.')
        with (CROSS/'execution.log').open('a',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u',str(CROSS/'run_cross.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
        assert json.loads((CROSS/'qa/verification.json').read_text(encoding='utf-8'))['all_passed']
        write('cross_complete_needs_review',next_stage=json.loads((CROSS/'next_stage.json').read_text(encoding='utf-8')))
        print('PIPELINE_PHASE1_COMPLETE',flush=True)
    except Exception as e:
        write('failed',error=str(e),instruction='Preserve successes and frozen sources. Repair narrowly and resume; do not launch duplicates or retrain completed folds.')
        raise
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
