"""Replay all completed backward rounds,step200 acceptance and full remaining pools."""
from pathlib import Path
import importlib.util,json
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('cb40_backward_audit_engine',HERE/'run_additions.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def main():
 m.initialize();m.check();p=m.P;state=m.read(HERE/'state.json');assert state['status']=='complete' and not (HERE/'pipeline.lock').exists();assert m.read(HERE/'qa/completion.json')['all_passed'];base=m.read(HERE/'baseline.json');initial=base;bestpath=base;accepted=[];count=0;old=m.e.validate;m.e.validate=m.validate
 try:
  got=m.evaluate([p['initial_baseline_candidate']])[0];assert got['pooled']==base['pooled'] and got['folds']==base['folds']
  for n,done in enumerate(state['completed_rounds']):
   plan=m.read(HERE/'rounds'/f'round{n:03d}.json');rows=m.read(HERE/'rounds'/f'round{n:03d}_results.json');assert plan['baseline']==base and plan['round']==n;assert [c['added'] for c in plan['candidates']]==[f for f in p['candidates'] if f not in base['features']];assert len(rows)==len(plan['candidates'])
   for c in plan['candidates']:
    assert c['features']==base['features']+[c['added']];r=m.e.policy_result(p['config'],'forward_oof',c['jobs'],c['aliases']);saved=next(x for x in rows if x['added']==c['added']);assert r['pooled']==saved['pooled'] and r['folds']==saved['folds'];assert saved['gain']==saved['pooled']['utility']-base['pooled']['utility'];count+=1
   order={f:i for i,f in enumerate(p['candidates'])};assert rows==sorted(rows,key=lambda r:(-r['pooled']['utility'],order[r['added']]));winner=rows[0];accept=winner['gain']>=200;assert done['accepted']==accept and done['gain']==winner['gain'] and done['best_added']==winner['added']
   if accept:
    accepted.append(winner['added']);base=winner
    if base['pooled']['utility']>bestpath['pooled']['utility']:bestpath=base
   else:assert n==len(state['completed_rounds'])-1 and state['stop_reason']=='BEST_SINGLE_ADDITION_GAIN_BELOW_200'
  assert base==state['current'] and bestpath==state['best_score_model'] and accepted==[r['added'] for r in state['accepted']];chosen=m.read(HERE/'selected_model.json');assert chosen['model']==base and chosen['best_score_model']==bestpath
  if state['stop_reason']=='CANDIDATES_EXHAUSTED':assert all(f in base['features'] for f in p['candidates'])
 finally:m.e.validate=old
 m.write(HERE/'qa/post_run_audit.json',dict(all_passed=True,rounds_recomputed=len(state['completed_rounds']),candidate_metrics_recomputed=count,baseline_verified=True,all_remaining_features_retested=True,step_gain_not_cumulative_verified=True,gain200_equality_accepted=True,stopping_round_not_applied=True,fixed_parameters_native_ID_prob_schema_hashes_verified=True,greedy_additions_verified=True,no_training=True,no_test=True));ctx=m.read(HERE/'execution_context.json');ctx.update(status='complete; independent full-path audit passed',post_run_audit_passed=True);m.write(HERE/'execution_context.json',ctx);print('ADDITIONS_FULL_PATH_INDEPENDENT_AUDIT_PASSED',flush=True)
if __name__=='__main__':main()
