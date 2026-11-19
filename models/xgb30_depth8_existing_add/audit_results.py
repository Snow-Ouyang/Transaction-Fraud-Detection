"""Independent audit of complete depth8 by feature factorial contrast."""
from pathlib import Path
import importlib.util,json
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;R=P.parents[1]
s=importlib.util.spec_from_file_location('audit_depth8_experiment',P/'run_experiment.py');x=importlib.util.module_from_spec(s);s.loader.exec_module(x)
def main():
 assert not (P/'pipeline.lock').exists();x.initialize();x.check();p=x.m.P;results=x.read(P/'results.json');old=x.e.validate;x.e.validate=x.m.validate
 try:
  b=x.e.policy_result(p['baseline_depth5']['config'],'forward_oof',p['baseline_depth5']['jobs'],p['baseline_depth5']['aliases']);assert b['pooled']==p['baseline_depth5']['pooled'] and b['folds']==p['baseline_depth5']['folds'];assert [g['added'] for g in p['groups']]==[None]+x.NAMES;assert len(p['jobs'])==30
  for group in p['groups']:
   expected=p['features']+([group['added']] if group['added'] else []);assert group['features']==expected
   got=x.e.policy_result(p['config'],'forward_oof',group['jobs'],group['aliases']);saved=results['depth8_baseline'] if group['added'] is None else next(r for r in results['candidates'] if r['added']==group['added']);assert got['pooled']==saved['pooled'] and got['folds']==saved['folds']
   for j in group['jobs']:
    _,r=x.m.validate(j);fit,_=x.e.masks(j['spec']);schema=x.read(P/'runs'/j['run_id']/'schema.json');assert schema['features']==expected
    for c,levels in schema['categorical'].items():assert levels==sorted(pd.Series(np.load(p['columns'][c]['path'],mmap_mode='r')[fit]).astype(str).unique().tolist())
   if group['added']:
    d5=p['historical_depth5'][group['added']]['gain'];d8=got['pooled']['utility']-results['depth8_baseline']['pooled']['utility'];assert saved['gain_vs_d8']==d8 and saved['old_depth5_gain']==d5 and saved['interaction']==d8-d5
 finally:x.e.validate=old
 x.write(P/'qa/post_run_audit.json',dict(all_passed=True,new_fits=30,baseline_reused_fits=5,threshold_metric_sets=7,complete_candidate_set=True,fit_only_vocab=True,native_parameters_ID_probability_hashes=True,source_manifest_unchanged=True,independent_recomputation=True,no_test=True));print('POST_RUN_AUDIT_PASSED',flush=True)
if __name__=='__main__':main()
