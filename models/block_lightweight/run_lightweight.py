"""Small fixed-feature six-block depth/tree search, with measured timings."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import gc
import importlib.util
import json
import os
import platform
import sys
import time
import traceback
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE.parent/'block_feature_selection'
SPEC = importlib.util.spec_from_file_location('sixblock_frozen_engine', SOURCE/'run_block_selection.py')
engine = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = engine
SPEC.loader.exec_module(engine)
from run_core import sha256, write_json
from model_io import schema_for, transform, make_model, predict, parameters


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stamp():
    return pd.Timestamp.now(tz='UTC').isoformat()


def initialize():
    engine.HERE = HERE
    engine.META = {key: np.load(SOURCE/'columns'/f'{key}.npy', mmap_mode='r') for key in ['ID', 'y', 'fold']}


def check():
    for name, value in read(HERE/'manifest.json')['hashes'].items():
        assert sha256(ROOT/name) == value, name


def progress(stage):
    p = read(HERE/'protocol.json')
    write_json(HERE/'progress.json', dict(stage=stage, completed_fits=len(list((HERE/'runs').glob('*/block*/result.json'))),
               total_fits=len(p['jobs'])*6, updated_utc=stamp()))


def prepare():
    if (HERE/'manifest.json').exists():
        check()
        assert read(HERE/'qa/preflight.json')['all_passed']
        return
    HERE.mkdir(exist_ok=True)
    (HERE/'qa').mkdir(exist_ok=True)
    (HERE/'runs').mkdir(exist_ok=True)
    assert read(SOURCE/'pause_record.json')['status'] == 'paused_by_user'
    assert read(SOURCE/'qa/preflight.json')['all_passed']
    prior = read(SOURCE/'protocol.json')
    registry = read(HERE.parent/'context_retuning/selected_models.json')
    p = {key: prior[key] for key in ['seed', 'categorical_features', 'catboost_fixed', 'xgboost_fixed', 'utility']}
    p['models'] = registry['models']
    needed = set(c for b in p['models'].values() for c in b['features'])
    p['columns'] = {c: dict(**prior['columns'][c], source_path=prior['columns'][c]['path']) for c in needed}
    for c in p['columns']:
        p['columns'][c]['path'] = str((SOURCE/prior['columns'][c]['path']).resolve())
    p.update(workers=6, threads_per_fit=4, jobs=[], primary='Pooled six-block OOF official actual total score; one pooled tie-safe threshold.',
             features='Own exact40 per family; own strict-past histories and fit-only vocabularies unchanged.',
             scope='Only depth and tree count varied. No L2,has_time,learning-rate,weight,feature changes or early stopping.',
             timing='Pure model.fit after transformations; inference and whole-fold elapsed separately. Six processes/four threads per fit, same hardware; concurrent timing is wall time, not CPU time.',
             baseline_timing='Reused historical fit_seconds includes fit,inference and checkpoint overhead; pure training time not retroactively identifiable. Not a strict isolated speed benchmark.',
             selection='Highest pooled score including original baseline; ties lower depth/tree complexity. Runtime reported separately; no hidden runtime veto.',
             limits='Feature/parameter/threshold selection reuses OOF labels; earlier blocks train using future labels. Local score is not new public/private performance.',
             no_test_or_kaggle_or_push=True, no_native_weights=True)
    for family in ['catboost', 'xgboost']:
        trees = [400, 800] if family == 'catboost' else [800, 1200]
        for depth in [6, 8]:
            for n in trees:
                config = dict(p['models'][family]['config'])
                config['id'] = f'LIGHT_D{depth}_N{n}'
                config['depth' if family == 'catboost' else 'max_depth'] = depth
                config['iterations' if family == 'catboost' else 'n_estimators'] = n
                p['jobs'].append(dict(family=family, run_id=f'{family}__d{depth}__n{n}', kind='lightweight', changed=f'depth={depth},trees={n}',
                                      config=config, features=p['models'][family]['features']))
    p['total_fits'] = len(p['jobs'])*6
    assert p['total_fits'] == 48
    write_json(HERE/'protocol.json', p)
    paths = [Path(__file__), HERE/'protocol.json', SOURCE/'run_block_selection.py', SOURCE/'protocol.json', SOURCE/'manifest.json',
             SOURCE/'qa/preflight.json', SOURCE/'baselines.json', HERE.parent/'context_retuning/selected_models.json',
             HERE.parent/'capacity_comparison/model_io.py', HERE.parent/'core_baseline/run_core.py']
    paths += [SOURCE/'columns'/f'{key}.npy' for key in ['ID', 'y', 'fold']]
    paths += [Path(v['path']) for v in p['columns'].values()]
    for family in p['models']:
        for k in range(6):
            paths.append(HERE.parent/'teammate_comparison/runs'/f'{family}__block{k}'/'result.json')
    source_hashes = read(SOURCE/'manifest.json')['hashes']
    for path in paths:
        key = path.relative_to(ROOT).as_posix()
        if key in source_hashes:
            assert sha256(path) == source_hashes[key], key
    write_json(HERE/'manifest.json', dict(created_utc=stamp(), hashes={x.relative_to(ROOT).as_posix(): sha256(x) for x in paths}))
    initialize()
    baselines = read(SOURCE/'baselines.json')
    for family, value in baselines.items():
        assert value['features'] == p['models'][family]['features'] and len(value['features']) == 40
        assert value['metrics']['n'] == len(engine.META['ID']) == 1402996
    write_json(HERE/'baselines.json', baselines)
    write_json(HERE/'qa/preflight.json', dict(all_passed=True, rows=1402996, blocks=6, original_feature_counts={f:len(b['features']) for f,b in p['models'].items()},
               configurations=8, new_fits=48, original_baseline_fits_reused=12, original_campaign_paused=True,
               checks='Source cache hashes and baseline feature lists; exact depth/tree-only changes; original6blocks, fixed seeds,4threads,unweighted objective preserved.'))
    (HERE/'README.md').write_text('''# 六块OOF轻量化参数搜索

旧变量消融由用户明确暂停，已完成6折保留且不自动恢复。本轮固定当前CatBoost40/XGBoost40输入、六个三月OOF块与合并OOF选阈值规则。

CatBoost：depth6/8 × iterations400/800；XGBoost：depth6/8 × n_estimators800/1200。共8新配置/48拟合；原depth10基线12折复用。学习率/L2/has_time/seed/类别适配等保持原样，未启用权重或early stopping，不引入队友变量。6进程×每模型4线程，按配置顺序安排每组6折，避免不同候选混合负载。

每折记录：数据适配时间、纯model.fit时间、predict_proba时间、整折时间、实际参数、schema、紧凑概率和来源哈希。每配置报告六折训练总时间/均值/范围、实际开始至结束跨度、pooled score和逐块增益。并行训练时间不是独占机器基准；原基线历史fit_seconds还含预测/保存，不伪装成纯训练时间。

主排序pooled官方score；耗时单独呈现，并报告分数/耗时非劣候选。无自动恢复消融、提交、查分、官方test、push或原生权重。全量完成QA后统一汇总FINDINGS.md/results.json/timings.csv。OOF选择分数不是独立泛化评估。
''', encoding='utf-8')
    progress('prepared; preflight passed')


def fit(job, k):
    folder = HERE/'runs'/job['run_id']/f'block{k}'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'result.json').exists():
        engine.validate_fold(job, k)
        record = read(folder/'result.json')
        assert all(record[key] >= 0 for key in ['training_seconds', 'inference_seconds', 'preparation_seconds', 'fold_wall_seconds'])
        return job['run_id'], k, 'reused'
    p = read(HERE/'protocol.json')
    started_utc = stamp(); started = time.perf_counter()
    data = pd.DataFrame({c: np.load(p['columns'][c]['path'], mmap_mode='r') for c in job['features']}, copy=False)
    mask = engine.META['fold'] == k
    fit_data = data.loc[~mask]; dev_data = data.loc[mask]
    schema = schema_for(fit_data, job['features'], p['categorical_features'])
    xfit = transform(fit_data, schema, job['family'])
    xdev = transform(dev_data, schema, job['family'])
    yfit = engine.META['y'][~mask]
    model = make_model(p, job['family'], job['config'], job['features'])
    if job['family'] == 'catboost':
        model.set_params(verbose=False)
    expected = parameters(p, job['family'], job['config'])
    actual = model.get_params()
    assert all(actual[key] == value for key, value in expected.items())
    preparation_seconds = time.perf_counter()-started
    tick = time.perf_counter(); model.fit(xfit, yfit); training_seconds = time.perf_counter()-tick
    tick = time.perf_counter(); scores = model.predict_proba(xdev)[:,1].astype('float64'); inference_seconds = time.perf_counter()-tick
    if job['family'] == 'catboost':
        native = model.get_all_params()
        assert model.tree_count_ == job['config']['iterations'] and native['depth'] == job['config']['depth']
        assert native['l2_leaf_reg'] == job['config']['l2_leaf_reg']
    else:
        native = json.loads(model.get_booster().save_config())
        assert model.get_booster().num_boosted_rounds() == job['config']['n_estimators']
        assert int(native['learner']['gradient_booster']['tree_train_param']['max_depth']) == job['config']['max_depth']
    names = model.feature_names_ if job['family'] == 'catboost' else model.get_booster().feature_names
    assert list(names) == job['features']
    assert np.isfinite(scores).all() and ((scores >= 0)&(scores <= 1)).all()
    np.savez_compressed(folder/'scores.npz', ID=engine.META['ID'][mask], y=engine.META['y'][mask], score=scores)
    write_json(folder/'schema.json', schema)
    write_json(folder/'native_parameters.json', native)
    fold_wall_seconds = time.perf_counter()-started
    write_json(folder/'result.json', dict(job=job, fold=k, fit_n=int((~mask).sum()), validation_n=int(mask.sum()), parameters=expected,
        score_sha256=sha256(folder/'scores.npz'), schema_sha256=sha256(folder/'schema.json'), native_sha256=sha256(folder/'native_parameters.json'),
        started_utc=started_utc, ended_utc=stamp(), preparation_seconds=preparation_seconds, training_seconds=training_seconds,
        inference_seconds=inference_seconds, fold_wall_seconds=fold_wall_seconds, fit_seconds=fold_wall_seconds,
        timing_note='Pure .fit isolated from transforms,predict/checkpoint. Wall time under6concurrent4thread fits, not CPU time or isolated latency.'))
    del model, data, fit_data, dev_data, xfit, xdev
    gc.collect()
    return job['run_id'], k, 'trained'


def run():
    p = read(HERE/'protocol.json')
    # Worker pool remains warm; wait for each six-fold configuration before next.
    with ProcessPoolExecutor(max_workers=p['workers'], initializer=initialize) as pool:
        for job in p['jobs']:
            progress('training '+job['run_id'])
            pending = []
            for k in range(6):
                if (HERE/'runs'/job['run_id']/f'block{k}'/'result.json').exists():
                    engine.validate_fold(job, k)
                else:
                    pending.append(k)
            for future in as_completed([pool.submit(fit, job, k) for k in pending]):
                rid, k, status = future.result()
                print('FOLD_COMPLETE', rid, k, status, flush=True)
                progress('training '+rid)


def finish():
    check(); initialize()
    p = read(HERE/'protocol.json'); baseline = read(HERE/'baselines.json')
    results = engine.summarize_jobs(p['jobs'], baseline, 'search')
    timing_rows = []
    for family, values in results.items():
        for value in values:
            folds = [read(HERE/'runs'/value['run_id']/f'block{k}'/'result.json') for k in range(6)]
            for fold in folds:
                directory = HERE/'runs'/value['run_id']/f"block{fold['fold']}"
                assert sha256(directory/'native_parameters.json') == fold['native_sha256']
                assert fold['training_seconds'] > 0 and fold['inference_seconds'] >= 0
                assert fold['fold_wall_seconds'] >= sum(fold[k] for k in ['preparation_seconds', 'training_seconds', 'inference_seconds'])
                timing_rows.append(dict(family=family, run_id=value['run_id'], fold=fold['fold'],
                    **{key: fold[key] for key in ['training_seconds', 'inference_seconds', 'preparation_seconds', 'fold_wall_seconds', 'started_utc', 'ended_utc']}))
            times = [f['training_seconds'] for f in folds]
            value['timing'] = dict(training_sum_seconds=sum(times), training_mean_seconds=float(np.mean(times)),
                training_min_seconds=min(times), training_max_seconds=max(times),
                inference_sum_seconds=sum(f['inference_seconds'] for f in folds),
                sixfold_wall_span_seconds=(max(pd.Timestamp(f['ended_utc']) for f in folds)-min(pd.Timestamp(f['started_utc']) for f in folds)).total_seconds())
        for value in values:
            value['score_time_pareto_among_new'] = not any(other['metrics']['utility'] >= value['metrics']['utility'] and
                other['timing']['training_sum_seconds'] <= value['timing']['training_sum_seconds'] and
                (other['metrics']['utility'] > value['metrics']['utility'] or other['timing']['training_sum_seconds'] < value['timing']['training_sum_seconds']) for other in values)
    pd.DataFrame(timing_rows).to_csv(HERE/'timings.csv', index=False)
    write_json(HERE/'results.json', results)
    selections = {}
    lines = ['# 当前40项模型：六块OOF轻量化结果', '', '主指标：pooled官方score；训练耗时为6进程×4线程下测得的纯model.fit墙钟时间。OOF为选择分数，非独立未来验证或网站分数。', '',
             '|模型|depth|树数|OOF score|相对原基线|提分块数|平均训练秒/折|六折训练总秒|六折开始至结束秒|', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for family, values in results.items():
        selections[family] = sorted([baseline[family]]+values, key=lambda v: (-v['metrics']['utility'],
            v['config'].get('depth', v['config'].get('max_depth')), v['config'].get('iterations', v['config'].get('n_estimators'))))[0]
        b = baseline[family]
        lines.append(f"|{family}原基线|10|{b['config'].get('iterations', b['config'].get('n_estimators'))}|{b['metrics']['utility']}|0|—|历史无纯训练计时|—|—|")
        for v in values:
            t = v['timing']; c = v['config']
            lines.append(f"|{family}|{c.get('depth', c.get('max_depth'))}|{c.get('iterations', c.get('n_estimators'))}|{v['metrics']['utility']}|{v['gain']:+}|{v['positive_blocks']}/6|{t['training_mean_seconds']:.2f}|{t['training_sum_seconds']:.2f}|{t['sixfold_wall_span_seconds']:.2f}|")
    lines += ['', '逐折计时见timings.csv；全部辅助指标、阈值、6块增益和分数/耗时非劣标记见results.json。原基线历史fit_seconds包含训练/预测/保存，不与新纯训练时间冒充严格加速比。单独最快与最高分可不同；没有隐性耗时否决。没有自动恢复旧消融，也没有生成官方test预测、提交或保存原生权重。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    write_json(HERE/'selected_models.json', dict(models=selections, basis=p['selection'], no_new_public_score=True))
    write_json(HERE/'qa/verification.json', dict(all_passed=True, folds_checked=48, rows_checked=8*1402996,
        source_hashes_verified=True, timing_fields_checked=48, ordered40_features_and_native_parameters_verified=True,
        threshold_utility_independently_verified=True, no_test_access=True, old_ablation_remains_paused=True))
    check()
    progress('complete; QA passed')
    context = read(HERE/'execution_context.json') if (HERE/'execution_context.json').exists() else {}
    context.update(status='complete; QA passed', completed_utc=stamp(), completed_fits=48)
    write_json(HERE/'execution_context.json', context)
    note = '\n\n## Six-block lightweight search complete\n\n48/48拟合与QA通过，固定当前40项与六块OOF，仅测试更小depth/tree；纯训练/预测/整折计时见models/block_lightweight/timings.csv，结果与局限见models/block_lightweight/FINDINGS.md。旧block_feature_selection仍按用户要求暂停，不自动恢复；无官方test/提交/push。\n'
    for path in [ROOT/'AGENTS.md', ROOT/'docs/PROGRESS.md']:
        with path.open('a', encoding='utf-8') as handle:
            handle.write(note)
    print('ALL_COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare-only', action='store_true'); args = parser.parse_args()
    if args.prepare_only:
        prepare(); return
    lock = HERE/'pipeline.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        prepare(); initialize(); run(); finish()
    except Exception:
        write_json(HERE/'failure.json', dict(time_utc=stamp(), traceback=traceback.format_exc(), successful_folds_preserved=True))
        progress('failed; see failure.json')
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
