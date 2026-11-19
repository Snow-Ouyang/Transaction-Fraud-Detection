from pathlib import Path
import subprocess,sys
p=Path(__file__).resolve().parent
with (p/'execution.log').open('a',encoding='utf-8') as f:subprocess.run([sys.executable,'-u',str(p/'run_search.py')],cwd=p.parents[1],stdout=f,stderr=subprocess.STDOUT,check=True)
print('CB35_VALIDATION_PIPELINE_COMPLETE',flush=True)
