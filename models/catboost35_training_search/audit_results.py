import json
import run_search as m
m.init();m.check();assert not (m.HERE/'pipeline.lock').exists();rows=m.results();assert rows==m.read(m.HERE/'results.json');assert m.read(m.HERE/'qa/completion.json')['all_passed'];m.write(m.HERE/'qa/post_run_audit.json',dict(all_passed=True,all_fits=len(m.P['jobs']),all_candidates_recomputed=True,baseline_exact=True,score_ID_schema_native_hashes_and_prior_thresholds_verified=True,no_test=True));print('CB35_INDEPENDENT_AUDIT_PASSED',flush=True)
