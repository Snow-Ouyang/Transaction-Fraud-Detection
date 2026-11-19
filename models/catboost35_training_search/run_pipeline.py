from pathlib import Path
import subprocess,sys
p=Path(__file__).resolve().parent
for script,log in [('run_search.py','execution.log'),('audit_results.py','audit.log')]:
 with (p/log).open('a',encoding='utf-8') as f:subprocess.run([sys.executable,'-u',str(p/script)],cwd=p.parents[1],stdout=f,stderr=subprocess.STDOUT,check=True)
print('CB35_PIPELINE_COMPLETE',flush=True)
