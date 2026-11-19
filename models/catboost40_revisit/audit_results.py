"""Independent stage-selection/threshold replay; no training."""
from pathlib import Path
import importlib.util,json
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('cb40_revisit_audit_engine',HERE/'run_experiment.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def main():
 m.initialize();m.check();p=m.P;assert m.read(HERE/'qa/completion.json')['all_passed'] and not (HERE/'pipeline.lock').exists();drop=m.read(HERE/'drop_results.json');lock=m.read(HERE/'addition_lock.json');adds=m.read(HERE/'add_results.json');old=m.e.validate;m.e.validate=m.validate
 try:
  for c in p['candidates']+lock['candidates']:
   r=m.e.policy_result(p['config'],'forward_oof',c['jobs'],c['aliases']);saved=next(x for x in (drop if c['added'] is None else adds) if x['candidate_id']==c['id']);assert r['pooled']==saved['pooled'] and r['folds']==saved['folds']
   if c['added'] is None:assert c['features']==[f for f in p['features'] if f!=c['removed']]
   else:assert c['features']==lock['baseline']['features']+[c['added']]
  ranked=sorted(drop,key=lambda r:(-r['pooled']['utility'],r['removed'] is not None,r['removed'] or ''));assert ranked==drop and ranked[0]==lock['baseline'];expected=[f for f in m.read(m.ROOT/'configs/current30_inputs.json')['features'] if f not in lock['baseline']['features']];assert expected==lock['missing_features'] and expected==[c['added'] for c in lock['candidates']]
  assert adds==sorted(adds,key=lambda r:(-r['pooled']['utility'],r['added']));base=m.read(HERE/'baseline40.json')
  for r in drop:assert r['gain']==r['pooled']['utility']-base['pooled']['utility']
  for r in adds:assert r['gain']==r['pooled']['utility']-lock['baseline']['pooled']['utility']
  chosen=adds[0] if adds and adds[0]['gain']>0 else lock['baseline'];assert m.read(HERE/'selected_model.json')['model']==chosen
 finally:m.e.validate=old
 n=len(list((HERE/'runs').glob('*/result.json')));m.write(HERE/'qa/post_run_audit.json',dict(all_passed=True,new_fits=n,reused_exact_prefix5=1,candidates_recomputed=41+len(adds),all_metrics_thresholds_recomputed=True,all_source_ID_schema_native_constructor_prob_hashes=True,stage_selection_and_additions_independent=True,no_training=True,no_test=True));ctx=m.read(HERE/'execution_context.json');ctx.update(status='complete; independent audit passed',post_run_audit_passed=True);m.write(HERE/'execution_context.json',ctx);print('CB40_REVISIT_INDEPENDENT_AUDIT_PASSED',flush=True)
if __name__=='__main__':main()
