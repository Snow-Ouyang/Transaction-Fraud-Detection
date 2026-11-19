"""Synthetic protocol selection checks; no model fits or live score reads."""
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('test_addback',HERE/'run_addback.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
written={}
base=dict(seed=7406,categorical_features=[],catboost_fixed={},xgboost_fixed={},folds=[],utility={},
    models={f:dict(features=['amt'],config={},source_folder='models/context_ablation/runs/example') for f in ['catboost','xgboost']})
def fake_read(path):
    path=Path(path)
    if path.name=='verification.json':return dict(all_passed=True,folds_checked=114)
    if path.name=='selected_models.json':return base
    if path.name=='design.json':return {}
    if path.name=='results.json':
        c='neutral_old' if path.parent.name=='context_ablation' else 'neutral_recent'
        rows=[dict(kind='single',removed_features=[c],mean_gain=0.,window_gains=[0.,0.,0.],near_zero=True),
            dict(kind='single',removed_features=['amt'],mean_gain=0.,window_gains=[0.,0.,0.],near_zero=True),
            dict(kind='single',removed_features=['harmful_to_remove'],mean_gain=-20.,window_gains=[-20.,-20.,-20.],near_zero=False)]
        return {f:dict(ranked=rows) for f in ['catboost','xgboost']}
    raise AssertionError(path)
m.read=fake_read;m.sha256=lambda p:'synthetic';m.write_json=lambda p,d:written.__setitem__(Path(p).name,d)
m.prepare();p=written['protocol.json']
assert p['total_configurations']==6 and p['total_fits']==18
for family in base['models']:
    jobs=[j for j in p['jobs'] if j['family']==family]
    assert len(jobs)==3
    assert {tuple(j['added_features']) for j in jobs}=={('neutral_old',),('neutral_recent',),('neutral_old','neutral_recent')}
    assert all('amt' not in j['added_features'] and 'harmful_to_remove' not in j['features'] for j in jobs)
# Empty eligible set retains baseline, with zero new fits planned.
for b in base['models'].values():b['features']+=['neutral_old','neutral_recent']
m.prepare();assert written['protocol.json']['total_fits']==0
qa=dict(all_passed=True,checks=['Absent-only neutral singles from both rounds','Exclude already-present and non-neutral fields',
    'Joint branch construction and deduplication','No-eligible case schedules zero fits'],synthetic_only=True)
(HERE/'qa').mkdir(exist_ok=True)
(HERE/'qa/design_checks.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
print('DESIGN_CHECKS_PASSED')
