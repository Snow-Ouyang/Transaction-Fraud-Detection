from pathlib import Path
import subprocess,sys,time,json,traceback
p=Path(__file__).resolve().parent;prior=p.parent/'teammate_lofo_priority'
try:
 while not (prior/'results.json').exists() or (prior/'pipeline.lock').exists():
  if (prior/'failure.json').exists():raise RuntimeError('priority stage failed; inspect failure before continuation')
  time.sleep(20)
 with (p/'audit_priority.log').open('a',encoding='utf-8') as f:subprocess.run([sys.executable,'-u',str(p/'audit_priority.py')],cwd=p.parents[1],stdout=f,stderr=subprocess.STDOUT,check=True)
 with (p/'execution.log').open('a',encoding='utf-8') as f:subprocess.run([sys.executable,'-u',str(p/'run_campaign.py')],cwd=p.parents[1],stdout=f,stderr=subprocess.STDOUT,check=True)
except Exception:(p/'pipeline_failure.json').write_text(json.dumps(dict(traceback=traceback.format_exc()),indent=2),encoding='utf-8');raise
