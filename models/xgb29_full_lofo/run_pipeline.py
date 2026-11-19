from pathlib import Path
import subprocess,sys,json,traceback
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
try:
 for folder in ['xgb30_gap_drop','xgb29_full_lofo']:
  target=ROOT/'models'/folder
  with (target/'execution.log').open('a',encoding='utf-8') as log:
   subprocess.run([sys.executable,'-u',str(target/'run_drop.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
  with (target/'post_run_audit.log').open('a',encoding='utf-8') as log:
   subprocess.run([sys.executable,'-u',str(target/'audit_completion.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
 print('PIPELINE_COMPLETE_BOTH_AUDITS_PASSED',flush=True)
except Exception:
 (HERE/'pipeline_failure.json').write_text(json.dumps(dict(traceback=traceback.format_exc()),indent=2),encoding='utf-8')
 raise
