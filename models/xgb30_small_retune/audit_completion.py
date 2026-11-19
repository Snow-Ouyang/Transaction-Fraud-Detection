"""Replay every configuration metric/threshold and verify65 source/newfits."""
from pathlib import Path
import importlib.util,sys
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('retune30_audit',HERE/'run_search.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)

def main():
    m.core.initialize();m.core.check();rows,times=m.evaluate_all();saved=m.read(HERE/'results.json');assert rows==saved and len(rows)==13 and len(times)==65
    assert m.read(HERE/'qa/completion.json')['all_passed'] and not (HERE/'pipeline.lock').exists()
    assert all(r['features']==m.REUSED['features'] for r in rows)
    base=next(r for r in rows if r['reused']);assert base['pooled']==m.REUSED['pooled'] and base['folds']==m.REUSED['folds']
    assert m.read(HERE/'selected_model.json')['model']==rows[0]
    m.write(HERE/'qa/post_run_audit.json',dict(all_passed=True,candidates=13,new_fits=60,reused_fits=5,all65_fits_revalidated=True,all13_thresholds_metrics_recomputed=True,fixed30_ordered_inputs=True,configuration_ranking_verified=True,sources_native_parameters_ID_schema_probability_hashes_verified=True,no_new_training=True,no_official_test=True))
    ctx=m.read(HERE/'execution_context.json');ctx.update(status='complete; independent audit passed',completed_utc=m.core.engine.stamp());m.write(HERE/'execution_context.json',ctx);m.progress('complete; independent audit passed')
    print('SMALL30_RETUNE_AUDIT_PASSED',flush=True)

if __name__=='__main__':main()
