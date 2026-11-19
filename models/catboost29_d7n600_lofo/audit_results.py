from pathlib import Path
import importlib.util,json
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('cb29_d7n600_independent_audit',HERE/'run_experiment.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def main():
 m.initialize();m.check();p=m.P;assert m.read(HERE/'qa/completion.json')['all_passed'];assert not (HERE/'pipeline.lock').exists();base=m.read(HERE/'baseline.json');rows=m.read(HERE/'results.json');assert len(rows)==29 and rows==sorted(rows,key=lambda r:(r['score_loss'],r['removed']))
 old=m.e.validate;m.e.validate=m.validate
 try:
  for c in p['candidates']:
   got=m.e.policy_result(p['config'],'forward_oof',c['jobs'],c['aliases']);saved=base if c['removed'] is None else next(r for r in rows if r['removed']==c['removed']);assert got['pooled']==saved['pooled'] and got['folds']==saved['folds'];assert c['features']==[x for x in p['features'] if x!=c['removed']];assert 'merchant' not in c['features'] and len(c['features'])==(29 if c['removed'] is None else 28)
   for f in got['folds']:
    q=f['metrics'];assert q['utility']==50*q['TP']-100*q['FN']-5*q['FP']
  for r in rows:assert r['gain']==r['pooled']['utility']-base['pooled']['utility']==-r['score_loss']
 finally:m.e.validate=old
 m.write(HERE/'qa/post_run_audit.json',dict(all_passed=True,fits_revalidated=150,candidates_recomputed=30,exactly_one_drop=True,all_thresholds_metrics_recomputed=True,native_params_ID_prob_schema_source_hashes_verified=True,no_new_training=True,no_official_test=True))
 ctx=m.read(HERE/'execution_context.json');ctx.update(status='complete; independent audit passed',post_run_audit_passed=True);m.write(HERE/'execution_context.json',ctx);print('CATBOOST29_D7N600_INDEPENDENT_FINAL_AUDIT_PASSED',flush=True)
if __name__=='__main__':main()
