from pathlib import Path
import json,time,subprocess,sys
p=Path(__file__).resolve().parent
while not (p/'screen.json').exists() or not (p/'thread_compatibility.json').exists():
 for log in ['screen.log','benchmark.log']:
  if (p/log).exists() and 'Traceback (most recent call last)' in (p/log).read_text(encoding='utf-8',errors='replace'):raise RuntimeError(log+' failed')
 time.sleep(15)
assert json.loads((p/'thread_compatibility.json').read_text())['bitwise_equal'],'Thread compatibility failed; do not start new fits'
with (p/'execution.log').open('a',encoding='utf-8') as f:subprocess.run([sys.executable,'-u',str(p/'run_priority.py')],cwd=p.parents[1],stdout=f,stderr=subprocess.STDOUT,check=True)
