from pathlib import Path
import subprocess,sys,json,traceback
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
import time
try:
 while not (HERE/'qa/features.json').exists():
  log=(HERE/'feature_preparation.log').read_text(encoding='utf-8',errors='replace')
  if 'Traceback (most recent call last)' in log:raise RuntimeError('Feature preparation failed; inspect preserved log')
  time.sleep(15)
 for script,name in [('run_additions.py','execution.log'),('audit_results.py','post_run_audit.log')]:
  with (HERE/name).open('a',encoding='utf-8') as f:subprocess.run([sys.executable,'-u',str(HERE/script)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('CATBOOST_POSTPRUNE_PIPELINE_COMPLETE',flush=True)
except Exception:
 (HERE/'pipeline_failure.json').write_text(json.dumps(dict(traceback=traceback.format_exc(),successful_fits_preserved=True),indent=2)+'\n',encoding='utf-8');raise
