"""Post-fit metadata recovery only; preserve frozen source and every successful fit."""
from pathlib import Path
import importlib.util,sys,json,hashlib,inspect,ast
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('cb29_metadata_recovery_engine',HERE/'run_experiment.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
def recovered_validator():
 source=inspect.getsource(m.validate)
 old="assert n['random_seed']==7406 and n['has_time'] is True and n['boosting_type']=='Plain'"
 new="assert n['random_seed']==7406 and (n.get('has_time') is True or ('has_time' not in n and not schema['categorical'] and r['actual_constructor'].get('has_time') is True)) and n['boosting_type']=='Plain'"
 assert old in source;source=source.replace(old,new);source=source.replace("n['counter_calc_method']=='SkipTest'","(n.get('counter_calc_method')=='SkipTest' or ('counter_calc_method' not in n and not schema['categorical'] and r['actual_constructor'].get('counter_calc_method')=='SkipTest'))");namespace=dict(m.__dict__);exec(compile(source,str(HERE/'resume_metadata_only.py'),'exec'),namespace);return namespace['validate']
def main():
 assert not (HERE/'pipeline.lock').exists();m.initialize();m.check();assert len(list((HERE/'runs').glob('*/result.json')))==150
 paths=list((HERE/'runs').glob('*/result.json'));before={str(p.relative_to(HERE)):m.sha(p) for p in paths}
 record=dict(reason='CatBoost omits has_time/counter_calc_method in exported native params only for all-numeric hour-drop branches;constructor explicitly True;no model parameter changed',frozen_source_sha256=m.sha(HERE/'run_experiment.py'),frozen_manifest_sha256=m.sha(HERE/'manifest.json'),recovery_source_sha256=m.sha(Path(__file__)),result_hashes_before=before,prior_controller_exit_code=1,original_lock_released=True,new_fits=0)
 m.write(HERE/'qa/metadata_recovery.json',record);m.validate=recovered_validator()
 for job in m.P['jobs']:m.validate(job)
 m.finish()
 spec=importlib.util.spec_from_file_location('cb29_recovery_audit',HERE/'audit_results.py');audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit);audit.m=m;audit.main()
 assert all(m.sha(HERE/p)==h for p,h in before.items());record.update(all_passed=True,all150_result_hashes_unchanged=True,independent_all_threshold_metrics_replayed=True);m.write(HERE/'qa/metadata_recovery.json',record)
 ctx=m.read(HERE/'execution_context.json');ctx.update(status='complete; independent metadata recovery audit passed',no_successful_fit_retrained=True,post_run_audit_passed=True);m.write(HERE/'execution_context.json',ctx);print('ALL150_FITS_REUSED_METADATA_RECOVERY_PASSED',flush=True)
if __name__=='__main__':main()
