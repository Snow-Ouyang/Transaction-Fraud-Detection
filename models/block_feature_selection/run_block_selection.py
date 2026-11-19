"""Frozen six-block single-drop then individual add-back campaign. No test use."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import gc
import hashlib
import json
import os
import sys
import time
import traceback
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMPARE = HERE.parent/'teammate_comparison'
sys.path.insert(0, str(HERE.parent/'core_baseline'))
sys.path.insert(0, str(HERE.parent/'capacity_comparison'))
from run_core import sha256, write_json, select_threshold, evaluate, check_cost_logic
from model_io import schema_for, transform, make_model, predict, parameters

META = None


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stamp():
    return pd.Timestamp.now(tz='UTC').isoformat()


def signature(features):
    return hashlib.sha256(json.dumps(features).encode()).hexdigest()[:16]


def update(stage, **extra):
    done = len(list((HERE/'runs').glob('*/block*/result.json')))
    value = dict(stage=stage, completed_new_fits=done, updated_utc=stamp(), **extra)
    write_json(HERE/'progress.json', value)


def historical_neutral():
    """Freeze exact individual historical neutrality; groups never imply neutral members."""
    audit = {f: [] for f in ['catboost', 'xgboost']}
    for stage in ['context_ablation', 'earlier_engineering_ablation']:
        prior = read(HERE.parent/stage/'results.json')
        for family in audit:
            for row in prior[family]['ranked']:
                if row['kind'] != 'single':
                    continue
                neutral = abs(row['mean_gain']) <= 5 and max(abs(x) for x in row['window_gains']) <= 10
                assert neutral == row['near_zero']
                audit[family].append(dict(feature=row['removed_features'][0], source=stage,
                                          near_zero=neutral, old_mean_gain=row['mean_gain'], old_window_gains=row['window_gains']))
    # Older single-drop records, when the same practical tolerance applies.
    rows = read(HERE.parent/'leave_one_out/singles_lock.json')['single_rows']
    for row in rows:
        changes = list(row['changes_per_10000'].values())
        mean = float(np.mean(changes))
        audit[row['family']].append(dict(feature=row['dropped'][0], source='leave_one_out',
            near_zero=abs(mean) <= 5 and max(abs(x) for x in changes) <= 10,
            old_mean_gain=mean, old_window_gains=changes))
    return audit


def prepare():
    if (HERE/'manifest.json').exists():
        verify_sources()
        return
    HERE.mkdir(exist_ok=True)
    for name in ['columns', 'runs', 'qa']:
        (HERE/name).mkdir(exist_ok=True)
    assert read(COMPARE/'qa/verification.json')['all_passed']
    current = read(HERE.parent/'context_retuning/selected_models.json')
    contract = read(COMPARE/'native/feature_contract.json')
    assert sha256(COMPARE/'native/labeled_features.pkl') == contract['features_sha256']
    base = pd.read_pickle(HERE.parent/'selected_feature_engineering/feature_cache.pkl')
    new = pd.read_pickle(HERE.parent/'new_context/new_features.pkl')
    teammate = pd.read_pickle(COMPARE/'native/labeled_features.pkl')
    assert np.array_equal(base.ID, new.ID) and np.array_equal(base.ID, teammate.ID)
    assert np.array_equal(base.is_fraud, teammate.is_fraud)
    assert np.array_equal(base.timestamp.to_numpy(), teammate.ts.to_numpy())
    assert len(base) == 1402996 and base.ID.is_unique and base.timestamp.is_monotonic_increasing
    assert int(base.is_fraud.sum()) == 10593
    blocks = ((base.timestamp.dt.year-2024)*4+(base.timestamp.dt.month-1)//3).to_numpy(dtype='int8')
    assert set(blocks) == set(range(6))
    metadata = {'ID': base.ID.to_numpy(), 'y': base.is_fraud.to_numpy(dtype='int8'), 'fold': blocks}
    for name, values in metadata.items():
        np.save(HERE/'columns'/f'{name}.npy', values, allow_pickle=False)
    own = {c: base[c].to_numpy() for c in base.columns if c not in ['ID', 'timestamp', 'is_fraud', 'customer_key']}
    own.update({c: new[c].to_numpy() for c in new.columns if c != 'ID'})
    categorical = set(current['categorical_features'])
    candidates = {}
    for c in contract['features']:
        key = 'peer__'+c
        own[key] = teammate[c].to_numpy()
        if c in contract['categorical']:
            categorical.add(key)
        candidates[key] = dict(source='teammate_original', original_feature=c,
            semantics='Exact replay cache; original row-based same-second histories retained, label-free. Distinct from own strict-second history.')
    audit = historical_neutral()
    historical = {f: sorted({r['feature'] for r in audit[f] if r['near_zero']}) for f in audit}
    needed = set(c for b in current['models'].values() for c in b['features']) | set(candidates)
    needed |= set(c for cols in historical.values() for c in cols)
    assert needed <= set(own)
    columns = {}
    for index, c in enumerate(sorted(needed)):
        values = own[c]
        if c in categorical:
            values = pd.Series(values).astype(str).to_numpy(dtype=str)
        else:
            assert pd.api.types.is_numeric_dtype(values.dtype), c
            assert not np.isinf(values).any(), c
        name = f'feature_{index:03d}.npy'
        np.save(HERE/'columns'/name, values, allow_pickle=False)
        columns[c] = dict(path='columns/'+name, categorical=c in categorical, dtype=str(values.dtype))
    # Exclude only exact full-row duplicates with the same numeric/categorical role.
    # A semantic analogue with changed histories stays a separate candidate.
    duplicates = {}
    for peer in candidates:
        duplicates[peer] = []
        for c in sorted(needed-set(candidates)):
            if (peer in categorical) != (c in categorical):
                continue
            left = np.load(HERE/columns[peer]['path'], mmap_mode='r')
            right = np.load(HERE/columns[c]['path'], mmap_mode='r')
            if peer in categorical:
                equal = np.array_equal(left, right)
            else:
                equal = np.array_equal(left, right, equal_nan=True)
            if equal:
                duplicates[peer].append(c)
    p = {k: current[k] for k in ['seed', 'categorical_features', 'catboost_fixed', 'xgboost_fixed', 'utility']}
    p['categorical_features'] = sorted(categorical)
    p.update(models=current['models'], workers=6, threads_per_fit=4, columns=columns,
             drop_jobs=[], teammate_candidates=candidates, exact_duplicate_aliases=duplicates,
             historical_neutral=historical, historical_neutral_audit=audit,
             primary='Pooled actual official utility on all six OOF blocks, one globally selected tie-safe threshold. Higher score selects winner; ties fewer inputs then run_id.',
             secondary='Score/10000 pooled; equal-block mean; all six block scores/gains; confusion and probability metrics. Stable flag is descriptive, not a selection veto.',
             threshold='Tie-safe exact utility maximum, ties fewer flags. Existing original-function baselines must reproduce same actual utility; all new branches use this rule.',
             phase1='Each original40 input removed separately, remaining input values unchanged. No union, iterative elimination, or automatic merge. Winner includes original40.',
             phase2='Lock phase1 highest pooled-score actually tested model for each family; individually add each absent teammate feature and previously neutral historical column. Independent tests, no cumulative merge.',
             candidate_policy='All50 original teammate features reviewed, not name-only matching. Exact same-valued same-role duplicates use canonical own column when absent, skipped if already retained. Numeric peer hour remains distinct from own categorical hour.',
             validation_limit='OOF selection score is not independent performance. Older held-out blocks train using future labels. No public/private score inferred.',
             constraints='Fixed existing hyperparameters/seeds/unweighted loss; fit-only categorical vocabulary; own histories unchanged. Exact teammate feature variants explicitly namespaced. No official test read, prediction, HPO, Kaggle, push, or native weights.')
    for family, b in p['models'].items():
        for c in b['features']:
            features = [v for v in b['features'] if v != c]
            p['drop_jobs'].append(dict(family=family, run_id=family+'__drop__'+c, kind='drop', changed=c,
                                      features=features, config=b['config']))
    p['drop_fits'] = len(p['drop_jobs'])*6
    write_json(HERE/'protocol.json', p)
    paths = [Path(__file__), HERE/'protocol.json', HERE.parent/'context_retuning/selected_models.json',
             COMPARE/'protocol.json', COMPARE/'qa/verification.json', COMPARE/'native/feature_contract.json',
             COMPARE/'native/labeled_features.pkl', HERE.parent/'selected_feature_engineering/feature_cache.pkl',
             HERE.parent/'new_context/new_features.pkl', HERE.parent/'capacity_comparison/model_io.py',
             HERE.parent/'core_baseline/run_core.py', HERE.parent/'leave_one_out/singles_lock.json']
    paths += [HERE.parent/stage/'results.json' for stage in ['context_ablation', 'earlier_engineering_ablation']]
    paths += list((HERE/'columns').glob('*.npy'))
    for family in p['models']:
        paths += [COMPARE/f'{family}_block_oof.npz']
        for k in range(6):
            paths += [COMPARE/'runs'/f'{family}__block{k}'/name for name in ['result.json', 'scores.npz']]
    write_json(HERE/'manifest.json', dict(created_utc=stamp(), hashes={x.relative_to(ROOT).as_posix(): sha256(x) for x in paths}))
    del base, new, teammate, own
    gc.collect()
    initialize()
    baselines = {}
    for family, b in p['models'].items():
        saved = np.load(COMPARE/f'{family}_block_oof.npz')
        for key in ['ID', 'y', 'fold']:
            np.testing.assert_array_equal(saved[key], META[key])
        for k in range(6):
            folder = COMPARE/'runs'/f'{family}__block{k}'
            record = read(folder/'result.json')
            assert record['parameters'] == parameters(p, family, b['config'])
            assert record['features'] == b['features'] and record['score_sha256'] == sha256(folder/'scores.npz')
        baselines[family] = summarize_scores(saved['score'], dict(family=family, run_id=family+'__baseline', kind='baseline', changed=None, features=b['features'], config=b['config']))
        expected = read(COMPARE/'comparison_results.json')['block'][family]['actual_metrics']['utility']
        assert baselines[family]['metrics']['utility'] == expected
    write_json(HERE/'baselines.json', baselines)
    write_json(HERE/'qa/preflight.json', dict(all_passed=True, rows=len(META['ID']), fraud=int(META['y'].sum()), blocks=6,
        drop_configurations=len(p['drop_jobs']), new_drop_fits=p['drop_fits'], cached_baseline_fits=12,
        teammate_columns_reviewed=len(candidates), historical_neutral=historical,
        checks='Exact ID/order/labels/times; own and teammate frozen cache provenance;6block baseline reproduction; preserved parameter constructor; duplicate values and categorical role audited.'))
    text = '''# 六块OOF：先单删，再逐项添加

固定现有CatBoost40/XGBoost40参数、seed和未加权loss。2024-01至2025-06分六个连续三月块，每块使用其余五块训练；阈值在全部OOF上按官方score最大化，同分概率成组处理、同效用更少标记。主排序为pooled总score，另报每万笔和逐块，不与旧等窗口平均混用。

第一阶段各40项单删，共80分支/480拟合；原始12折基线概率复用。只从已实际测过的单删或原始模型中锁定最高总分，不合并删除集合。第二阶段以各自锁定模型为共同基准，逐项加入队友全部50列中未保留的信息，以及历史单删近似持平列（旧标准均值绝对≤5、每窗≤10/万笔）。候选来源先冻结，具体缺席集合与拟合数在第一阶段QA通过后锁定。无逐步累加或联合加回，单项增益不机械合并。

队友列使用peer__前缀，保留原语义和同秒历史，与本方严格过去定义明确区分。全行精确相同且数值/分类角色相同的列去重；数值hour与本方分类hour不去重。所有词表只在当折fit行建立，官方test不读取、不调阈值、不生成提交。6进程、每拟合4线程，逐折保存概率/schema/来源/参数，成功折可恢复且不重训；不保存原生权重。无自动Kaggle、push、HPO或新特征工程。

OOF同时用于变量和阈值选择，较早块使用未来标签；这是选择分数，不是独立验证或公开分数。完整protocol/manifest/qa记录设计与来源。所有分支完成后统一读取结果，不频繁查看中间score。
'''
    (HERE/'README.md').write_text(text, encoding='utf-8')
    update('prepared; preflight passed', planned_drop_fits=p['drop_fits'])


def verify_sources():
    for path, value in read(HERE/'manifest.json')['hashes'].items():
        assert sha256(ROOT/path) == value, path
    check_cost_logic()


def initialize():
    global META
    META = {key: np.load(HERE/'columns'/f'{key}.npy', mmap_mode='r') for key in ['ID', 'y', 'fold']}


def summarize_scores(scores, job):
    assert np.isfinite(scores).all() and ((scores >= 0)&(scores <= 1)).all()
    choice = select_threshold(META['y'], scores)
    metrics = evaluate(META['y'], scores, choice['threshold'])
    assert metrics['utility'] == choice['threshold_window_utility']
    # Independent tie-group utility scan.
    grouped = pd.DataFrame({'p': scores, 'gain': np.where(META['y'] == 1, 150, -5)}).groupby('p').gain.sum().sort_index(ascending=False)
    assert metrics['utility'] == -100*int(META['y'].sum())+max(0, int(grouped.cumsum().max()))
    blocks = [evaluate(META['y'][META['fold'] == k], scores[META['fold'] == k], choice['threshold']) for k in range(6)]
    return dict(**job, threshold_choice=choice, metrics=metrics, block_metrics=blocks,
                equal_block_mean=float(np.mean([m['utility_per_10000'] for m in blocks])))


def fit_fold(job, k):
    p = read(HERE/'protocol.json')
    folder = HERE/'runs'/job['run_id']/f'block{k}'
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder/'result.json'
    if result_path.exists():
        validate_fold(job, k)
        return job['run_id'], k, 'reused'
    columns = {c: np.load(HERE/p['columns'][c]['path'], mmap_mode='r') for c in job['features']}
    data = pd.DataFrame(columns, copy=False)
    mask = META['fold'] == k
    fit = data.loc[~mask]
    dev = data.loc[mask]
    schema = schema_for(fit, job['features'], p['categorical_features'])
    model = make_model(p, job['family'], job['config'], job['features'])
    if job['family'] == 'catboost':
        model.set_params(verbose=False)
    tick = time.time()
    model.fit(transform(fit, schema, job['family']), META['y'][~mask])
    scores = predict(model, dev, schema, job['family'])
    assert np.isfinite(scores).all() and ((scores >= 0)&(scores <= 1)).all()
    np.savez_compressed(folder/'scores.npz', ID=META['ID'][mask], y=META['y'][mask], score=scores)
    write_json(folder/'schema.json', schema)
    write_json(result_path, dict(job=job, fold=k, fit_n=int((~mask).sum()), validation_n=int(mask.sum()),
               parameters=parameters(p, job['family'], job['config']), fit_seconds=time.time()-tick,
               schema_sha256=sha256(folder/'schema.json'), score_sha256=sha256(folder/'scores.npz')))
    del model, data, fit, dev, columns
    gc.collect()
    return job['run_id'], k, 'trained'


def validate_fold(job, k):
    p = read(HERE/'protocol.json')
    folder = HERE/'runs'/job['run_id']/f'block{k}'
    record = read(folder/'result.json')
    assert record['job'] == job and record['fold'] == k
    assert record['parameters'] == parameters(p, job['family'], job['config'])
    assert record['score_sha256'] == sha256(folder/'scores.npz')
    assert record['schema_sha256'] == sha256(folder/'schema.json')
    assert read(folder/'schema.json')['features'] == job['features']
    mask = META['fold'] == k
    assert record['fit_n'] == int((~mask).sum()) and record['validation_n'] == int(mask.sum())
    saved = np.load(folder/'scores.npz')
    np.testing.assert_array_equal(saved['ID'], META['ID'][mask])
    np.testing.assert_array_equal(saved['y'], META['y'][mask])
    assert np.isfinite(saved['score']).all() and ((saved['score'] >= 0)&(saved['score'] <= 1)).all()
    return saved['score']


def train(jobs, stage):
    p = read(HERE/'protocol.json')
    tasks = [(job, k) for job in jobs for k in range(6)]
    pending = []
    for job, k in tasks:
        if (HERE/'runs'/job['run_id']/f'block{k}'/'result.json').exists():
            validate_fold(job, k)
        else:
            pending.append((job, k))
    update(stage, phase_total_fits=len(tasks), phase_pending_at_start=len(pending))
    with ProcessPoolExecutor(max_workers=p['workers'], initializer=initialize) as pool:
        futures = {pool.submit(fit_fold, job, k): (job['run_id'], k) for job, k in pending}
        for future in as_completed(futures):
            rid, k, status = future.result()
            print('FOLD_COMPLETE', rid, k, status, flush=True)
            update(stage, phase_total_fits=len(tasks))


def summarize_jobs(jobs, baselines, phase):
    grouped = {f: [] for f in baselines}
    for job in jobs:
        scores = np.empty(len(META['ID']), dtype='float64')
        for k in range(6):
            scores[META['fold'] == k] = validate_fold(job, k)
        r = summarize_scores(scores, job)
        b = baselines[job['family']]
        r['gain'] = r['metrics']['utility']-b['metrics']['utility']
        r['gain_per_10000'] = r['gain']/len(scores)*10000
        r['block_gains_per_10000'] = [m['utility_per_10000']-n['utility_per_10000'] for m, n in zip(r['block_metrics'], b['block_metrics'])]
        r['positive_blocks'] = sum(x > 0 for x in r['block_gains_per_10000'])
        r['near_zero'] = abs(r['gain_per_10000']) <= 5 and max(abs(x) for x in r['block_gains_per_10000']) <= 10
        r['stable_increment_flag'] = r['gain_per_10000'] > 5 and r['positive_blocks'] >= 4
        grouped[job['family']].append(r)
    for family in grouped:
        grouped[family].sort(key=lambda r: (-r['metrics']['utility'], len(r['features']), r['run_id']))
    write_json(HERE/f'{phase}_results.json', grouped)
    write_json(HERE/'qa'/f'{phase}.json', dict(all_passed=True, fits_checked=len(jobs)*6,
        rows_checked=len(jobs)*len(META['ID']), all_scores_recomputed=True, source_manifest_sha256=sha256(HERE/'manifest.json')))
    return grouped


def lock_additions(drop_results):
    p = read(HERE/'protocol.json')
    baselines = read(HERE/'baselines.json')
    selected = {}
    jobs = []
    audit = []
    for family in baselines:
        winner = sorted([baselines[family]]+drop_results[family], key=lambda r: (-r['metrics']['utility'], len(r['features']), r['run_id']))[0]
        selected[family] = winner
        candidate_sources = {key: [dict(**value)] for key, value in p['teammate_candidates'].items()}
        for c in p['historical_neutral'][family]:
            candidate_sources.setdefault(c, []).append(dict(source='historical_neutral', original_feature=c))
        seen = {}
        for original, sources in candidate_sources.items():
            c = original
            aliases = p['exact_duplicate_aliases'].get(original, [])
            retained = [v for v in aliases if v in winner['features']]
            if original in winner['features'] or retained:
                audit.append(dict(family=family, candidate=original, status='already_present_exact', aliases=retained))
                continue
            if aliases:
                c = aliases[0]
            features = winner['features']+[c]
            key = signature(features)
            if key in seen:
                seen[key]['candidate_sources'] += sources
                audit.append(dict(family=family, candidate=original, status='deduplicated', canonical=c))
                continue
            # All ordered feature lists exactly tested in phase1/baseline are reused.
            equivalent = next((r for r in [baselines[family]]+drop_results[family]
                               if r['features'] == features), None)
            rid = family+'__add__'+c
            job = dict(family=family, run_id=rid, kind='add', changed=c, features=features,
                       config=p['models'][family]['config'], candidate_sources=sources)
            jobs.append(job)
            seen[key] = job
            audit.append(dict(family=family, candidate=original, status='test', canonical=c,
                              ordered_equivalent_run=equivalent['run_id'] if equivalent else None))
    lock = dict(selected=selected, jobs=jobs, candidate_audit=audit, total_fits=len(jobs)*6,
                drop_results_sha256=sha256(HERE/'drop_results.json'),
                drop_qa_sha256=sha256(HERE/'qa/drop.json'), protocol_sha256=sha256(HERE/'protocol.json'))
    if (HERE/'addition_lock.json').exists():
        assert read(HERE/'addition_lock.json') == lock
    else:
        write_json(HERE/'addition_lock.json', lock)
    return lock


def finish(lock, additions):
    winners = {}
    lines = ['# 六块OOF变量选择结果', '', '主排序：全部OOF实际官方总score。逐块与每万笔另列；无独立泛化或公开提分声明。', '',
             '|模型|阶段|输入数|OOF score|相对该阶段基线增益|变化|', '|---|---|---:|---:|---:|---|']
    for family, baseline in read(HERE/'baselines.json').items():
        drop = lock['selected'][family]
        winner = sorted([drop]+additions[family], key=lambda r: (-r['metrics']['utility'], len(r['features']), r['run_id']))[0]
        winners[family] = winner
        for stage, value, gain in [('original', baseline, 0), ('single-drop winner', drop, drop['metrics']['utility']-baseline['metrics']['utility']),
                                   ('individual-add winner', winner, winner['metrics']['utility']-drop['metrics']['utility'])]:
            lines.append(f"|{family}|{stage}|{len(value['features'])}|{value['metrics']['utility']}|{gain:+}|{value.get('changed')}|")
    lines += ['', '单项增益不合并。全部分支和6块增益见drop_results.json/add_results.json。最高分候选可能只在部分块获益，stable_increment_flag仅辅助描述。阈值、变量选择复用OOF标签，旧块有未来标签训练；仍需独立比赛验证，官方test未读取，未生成提交。']
    for phase in ['drop', 'add']:
        rows = read(HERE/f'{phase}_results.json')
        lines += ['', f'## {phase}全部分支', '', '|模型|变量|score增益|增益/万笔|提分块数|六块增益/万笔|', '|---|---|---:|---:|---:|---|']
        for family, values in rows.items():
            for value in values:
                gains = ', '.join(f'{x:+.2f}' for x in value['block_gains_per_10000'])
                lines.append(f"|{family}|{value['changed']}|{value['gain']:+}|{value['gain_per_10000']:+.2f}|{value['positive_blocks']}/6|{gains}|")
    write_json(HERE/'selected_models.json', dict(models=winners, selection='Best actually tested pooled-score candidate per family; no merged removals/additions.', no_public_score=True))
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    verify_sources()
    write_json(HERE/'qa/verification.json', dict(all_passed=True, drop=read(HERE/'qa/drop.json'), add=read(HERE/'qa/add.json'),
                                              addition_lock_sha256=sha256(HERE/'addition_lock.json'), no_test_access=True))
    update('complete; all QA passed', total_new_fits=480+lock['total_fits'])
    print('ALL_COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.prepare_only:
        prepare()
        return
    lock_path = HERE/'pipeline.lock'
    # O_EXCL prevents accidental duplicate controllers; failures leave successful folds intact.
    fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        prepare(); initialize(); verify_sources()
        p = read(HERE/'protocol.json')
        train(p['drop_jobs'], 'single-drop training')
        drops = summarize_jobs(p['drop_jobs'], read(HERE/'baselines.json'), 'drop')
        verify_sources()
        lock = lock_additions(drops)
        print('DROP_QA_COMPLETE; ADDITION_PROTOCOL_LOCKED', len(lock['jobs']), lock['total_fits'], flush=True)
        train(lock['jobs'], 'individual-add training')
        additions = summarize_jobs(lock['jobs'], lock['selected'], 'add')
        finish(lock, additions)
    except Exception:
        write_json(HERE/'failure.json', dict(time_utc=stamp(), traceback=traceback.format_exc(), successful_folds_preserved=True))
        update('failed; see failure.json; successful folds preserved')
        raise
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
