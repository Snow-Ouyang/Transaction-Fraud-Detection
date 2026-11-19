from pathlib import Path
import subprocess,sys
p=Path(__file__).resolve().parent
for script,log in [('prepare_features.py','feature_preparation.log'),('run_experiment.py','execution.log')]:
 with (p/log).open('a',encoding='utf-8') as f:subprocess.run([sys.executable,'-u',str(p/script)],cwd=p.parents[1],stdout=f,stderr=subprocess.STDOUT,check=True)
print('TEAMMATE_LOFO_PIPELINE_COMPLETE',flush=True)
