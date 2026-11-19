from pathlib import Path
import importlib.util
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('xgb30_pruned_addback_audit',HERE/'run_experiment.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def main():
 m.initialize();m.check();p=m.P;assert m.read(HERE/'qa/completion.json')['all_passed'] and not (HERE/'pipeline.lock').exists();rows=m.read(HERE/'results.json');source=m.read(HERE/'candidate_sources.json');assert len(rows)==48 and {x['added'] for x in rows}==set(source['candidates']);assert rows==sorted(rows,key=lambda r:(-r['pooled']['utility'],r['added']));old=m.engine.validate;m.engine.validate=m.validate
 try:
  b=m.engine.policy_result(p['config'],'forward_oof',p['baseline']['jobs'],p['baseline']['aliases']);assert b['pooled']==p['baseline']['pooled'] and b['folds']==p['baseline']['folds']
  for c in p['candidates']:
   assert c['features']==p['features']+[c['added']];r=m.engine.policy_result(p['config'],'forward_oof',c['jobs'],c['aliases']);saved=next(x for x in rows if x['added']==c['added']);assert r['pooled']==saved['pooled'] and r['folds']==saved['folds'];assert saved['gain']==r['pooled']['utility']-260755
   for j in c['jobs']:
    _,rec=m.validate(j);fit,_=m.engine.masks(j['spec']);schema=m.read(HERE/'runs'/j['run_id']/'schema.json')
    for col,levels in schema['categorical'].items():assert levels==sorted(m.pd.Series(m.np.load(p['columns'][col]['path'],mmap_mode='r')[fit]).astype(str).unique().tolist())
  expected=rows[0] if rows[0]['gain']>0 else p['baseline'];assert m.read(HERE/'selected_model.json')['model']==expected
 finally:m.engine.validate=old
 m.write(HERE/'qa/post_run_audit.json',dict(all_passed=True,new_fits_verified=240,reused_baseline_fits=5,all49_threshold_metric_sets_recomputed=True,forty_eight_teammate_candidates=True,fit_only_vocab_verified=True,native_ID_prob_schema_source_hashes_verified=True,no_union_or_adoption=True,no_training=True,no_test=True));ctx=m.read(HERE/'execution_context.json');ctx.update(status='complete; independent audit passed',post_run_audit_passed=True);m.write(HERE/'execution_context.json',ctx);print('XGB30_TEAMMATE_ADD_INDEPENDENT_AUDIT_PASSED',flush=True)
if __name__=='__main__':main()
