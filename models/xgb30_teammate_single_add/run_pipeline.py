from pathlib import Path
import subprocess,sys,json,traceback
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
try:
 for script,name in [('run_experiment.py','execution.log'),('audit_results.py','post_run_audit.log')]:
  with (HERE/name).open('a',encoding='utf-8') as f:subprocess.run([sys.executable,'-u',str(HERE/script)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('XGB30_TEAMMATE_ADD_PIPELINE_COMPLETE',flush=True)
except Exception:
 (HERE/'pipeline_failure.json').write_text(json.dumps(dict(traceback=traceback.format_exc(),successful_fits_preserved=True),indent=2)+'\n',encoding='utf-8');raise
