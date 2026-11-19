"""Independent replay of completed union metrics and fit-only categorical vocabularies."""
from pathlib import Path
import importlib.util,json
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;R=P.parents[1]
s=importlib.util.spec_from_file_location('audit_union_experiment',P/'run_experiment.py');x=importlib.util.module_from_spec(s);s.loader.exec_module(x)
def main():
 assert not (P/'pipeline.lock').exists();x.initialize();x.check();p=x.m.P;r=x.read(P/'results.json');cb=x.read(R/'models/teammate_lightweight_backward/rounds/round003_results.json')[0];sources=x.read(R/'models/xgb30_teammate_single_add/candidate_sources.json');lookup={z['original']:z['feature'] for z in sources['records']};expected=[lookup[c] for c in cb['features'] if c not in ['amt','rel_category_1d']];assert expected==p['added'] and p['union_features']==p['features']+expected and len(expected)==44 and len(p['union_features'])==74
 old=x.e.validate;x.e.validate=x.m.validate
 try:
  for jobs,aliases,saved in [(p['baseline_depth8']['jobs'],p['baseline_depth8']['aliases'],r['depth8_baseline']),(p['jobs'],p['aliases'],r['union'])]:
   got=x.e.policy_result(p['config'],'forward_oof',jobs,aliases);assert got['pooled']==saved['pooled'] and got['folds']==saved['folds']
   for j in jobs:
    _,rec=x.m.validate(j);folder=Path(p['reused'][j['run_id']]) if j['run_id'] in p['reused'] else P/'runs'/j['run_id'];schema=x.read(folder/'schema.json');assert schema['features']==j['features'];fit,_=x.e.masks(j['spec'])
    for col,levels in schema['categorical'].items():assert levels==sorted(pd.Series(np.load(p['columns'][col]['path'],mmap_mode='r')[fit]).astype(str).unique().tolist())
  assert r['gain_vs_depth8']==r['union']['pooled']['utility']-r['depth8_baseline']['pooled']['utility'];assert r['gain_vs_depth5']==r['union']['pooled']['utility']-r['depth5_baseline']['pooled']['utility']
 finally:x.e.validate=old
 x.write(P/'qa/post_run_audit.json',dict(all_passed=True,new_fits=5,reused_depth8_fits=5,union_added=44,union_features=74,source_hashes_and_candidate_set=True,fit_only_vocab=True,native_parameters_ID_probability_hashes=True,thresholds_and_metrics_recomputed=True,no_test=True));print('POST_RUN_AUDIT_PASSED',flush=True)
if __name__=='__main__':main()
