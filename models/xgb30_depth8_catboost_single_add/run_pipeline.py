"""Train, independently audit, then finalize only on success."""
from pathlib import Path
import subprocess,sys,json,traceback
P=Path(__file__).resolve().parent;R=P.parents[1]
try:
 for script,log in [('run_experiment.py','execution.log'),('audit_results.py','audit.log'),('finalize.py','finalize.log')]:
  with (P/log).open('a',encoding='utf8') as f:subprocess.run([sys.executable,'-u',str(P/script)],cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('SINGLE_ADD_PIPELINE_COMPLETE',flush=True)
except Exception:
 (P/'pipeline_failure.json').write_text(json.dumps(dict(traceback=traceback.format_exc(),checkpoints_preserved=True),indent=2)+'\n',encoding='utf8');raise
