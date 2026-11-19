from pathlib import Path
import json,subprocess,sys
import run_additions as m
HERE=Path(__file__).resolve().parent
original=m.make_round
def namespaced(state):
 plan=original(state)
 if state['round']==0:return plan
 changed=False
 for c in plan['candidates']:
  for j in c['jobs']:
   if not j['run_id'].startswith('expanded_'):
    old=j['run_id'];j['run_id']='expanded_'+old
    c['aliases']={k:(j['run_id'] if v==old else v) for k,v in c['aliases'].items()};changed=True
   (HERE/'runs'/j['run_id']).mkdir(exist_ok=True)
 if changed:
  plan['jobs']=[j for c in plan['candidates'] for j in c['jobs']];m.write(HERE/'rounds'/f"round{state['round']:03d}.json",plan)
 return plan
m.make_round=namespaced
if __name__=='__main__':
 m.main()
 subprocess.run([sys.executable,'-u',str(HERE/'audit_results.py')],check=True)
