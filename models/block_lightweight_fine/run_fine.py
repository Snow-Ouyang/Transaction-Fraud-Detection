"""Fine lighter depth/tree exploration with a frozen OOF score floor."""
from pathlib import Path
import argparse
import importlib.util
import os
import sys
import traceback
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent/'block_lightweight'
SPEC = importlib.util.spec_from_file_location('fine_lightweight_engine', PRIOR/'run_lightweight.py')
engine = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = engine
SPEC.loader.exec_module(engine)
# Set on import as well as in the worker initializer, for Windows spawn.
engine.HERE = HERE


def prepare():
    if (HERE/'manifest.json').exists():
        engine.check()
        assert engine.read(HERE/'qa/preflight.json')['all_passed']
        return
    HERE.mkdir(exist_ok=True)
    (HERE/'qa').mkdir(exist_ok=True)
    (HERE/'runs').mkdir(exist_ok=True)
    assert engine.read(PRIOR/'qa/verification.json')['all_passed']
    baseline = engine.read(PRIOR/'selected_models.json')['models']
    previous = engine.read(PRIOR/'protocol.json')
    p = {k: previous[k] for k in ['seed', 'categorical_features', 'catboost_fixed', 'xgboost_fixed', 'utility', 'columns']}
    specs = dict(catboost=[(7, 600), (7, 700), (7, 800), (8, 600), (8, 700)],
                 xgboost=[(5, 1000), (5, 1200), (6, 900), (6, 1000), (6, 1100)])
    p.update(workers=6, threads_per_fit=4, models=baseline, jobs=[], total_fits=60,
        primary='Pooled actual official score on all six OOF blocks. Baseline floors CB467730/XGB477635 frozen before search.',
        selection='Eligible when score>=family baseline floor and mean pure-fit seconds<baseline measured mean. Select fastest eligible configuration; ties higher score then lower structural complexity. Also report highest-score and Pareto leaders; retain baseline if none qualifies.',
        timing='Reuse prior pure-fit baseline measurements; new6fold groups also run6processes×4threads. Wall-clock hardware load may vary, so observed speed differences are not an isolated benchmark or guaranteed deployment speedup.',
        scope='Own same40 features, same6blocks, same pooled tie-aware threshold. Depth/tree count only; seeds,LR,L2,has_time,weights,history and fit-only vocabulary unchanged.',
        no_test_or_kaggle_or_push=True, no_native_weights=True, old_ablation_remains_paused=True)
    assert baseline['catboost']['metrics']['utility'] == 467730
    assert baseline['xgboost']['metrics']['utility'] == 477635
    for family, settings in specs.items():
        for depth, trees in settings:
            b = baseline[family]
            config = dict(b['config'])
            config.update(id=f'FINE_D{depth}_N{trees}')
            config['depth' if family == 'catboost' else 'max_depth'] = depth
            config['iterations' if family == 'catboost' else 'n_estimators'] = trees
            for key, value in b['config'].items():
                if key not in ['id', 'depth', 'max_depth', 'iterations', 'n_estimators']:
                    assert config[key] == value
            p['jobs'].append(dict(family=family, run_id=f'{family}__d{depth}__n{trees}', kind='fine_lightweight',
                changed=f'depth={depth},trees={trees}', features=b['features'], config=config))
    engine.write_json(HERE/'protocol.json', p)
    engine.write_json(HERE/'baselines.json', baseline)
    paths = [Path(__file__), HERE/'protocol.json', HERE/'baselines.json', PRIOR/'run_lightweight.py', PRIOR/'protocol.json',
        PRIOR/'selected_models.json', PRIOR/'results.json', PRIOR/'qa/verification.json', PRIOR/'manifest.json',
        engine.SOURCE/'run_block_selection.py', ROOT/'models/capacity_comparison/model_io.py', ROOT/'models/core_baseline/run_core.py']
    paths += [engine.SOURCE/'columns'/f'{key}.npy' for key in ['ID', 'y', 'fold']]
    paths += [Path(v['path']) for v in p['columns'].values()]
    for family, b in baseline.items():
        assert len(b['features']) == 40 and b['timing']['training_mean_seconds'] > 0
        for k in range(6):
            folder = PRIOR/'runs'/b['run_id']/f'block{k}'
            r = engine.read(folder/'result.json')
            assert engine.sha256(folder/'scores.npz') == r['score_sha256']
            paths += [folder/name for name in ['result.json', 'scores.npz', 'schema.json', 'native_parameters.json']]
    prior_hashes = engine.read(PRIOR/'manifest.json')['hashes']
    for path in paths:
        name = path.relative_to(ROOT).as_posix()
        if name in prior_hashes:
            assert engine.sha256(path) == prior_hashes[name]
    engine.write_json(HERE/'manifest.json', dict(created_utc=engine.stamp(), hashes={x.relative_to(ROOT).as_posix():engine.sha256(x) for x in paths}))
    engine.initialize()
    engine.write_json(HERE/'qa/preflight.json', dict(all_passed=True, rows=len(engine.engine.META['ID']),
        new_configurations=10, new_fits=60, reused_baseline_fits=12,
        score_floors={f:b['metrics']['utility'] for f,b in baseline.items()},
        baseline_mean_training_seconds={f:b['timing']['training_mean_seconds'] for f,b in baseline.items()},
        checks='Prior final QA/selected probability provenance; ordered40 features; unchanged source cache hashes; depth/tree-only changes; score/time selection rule frozen.'))
    (HERE/'README.md').write_text('''# 六块OOF轻量化精细搜索

保持当前两模型各40项输入、六块OOF和合并阈值规则。只改depth/tree，其余学习率、L2、has_time、seed、loss和类别适配固定。

- CatBoost：depth7×600/700/800树，depth8×600/700树。
- XGBoost：depth5×1000/1200树，depth6×900/1000/1100树。

10新配置、60拟合，6进程×4线程，逐配置6折，复用前轮最佳CB8/800和XGB6/1200的12折与纯训练计时。所有输出目录在主进程顺序预建并写入探测，成功折可恢复不重跑。

分数门槛冻结CB467730、XGB477635。严格要求pooled OOF score不低于门槛；合格配置中优先选择平均纯fit时间更短者，另报最高分和score/time非劣候选。若无达标更快配置，保留原方案，不用任意容差偷换“分数不降”。逐块分数仅辅助呈现，不作隐性否决。

每折记录纯训练、预测、数据适配及整折时间，最终timings.csv和FINDINGS.md/results.json统一汇总。旧计时来自上轮同6进程×4线程，环境负载可能不同，观察到的加速不是严格独占硬件基准；较小模型也可能不因调度而更快。OOF重复用于变量/模型/阈值选择，达标仅指本地OOF，不承诺网站分数不降。

不读取官方test，不生成新预测/提交、不push、不保存原生权重、不恢复旧变量消融，不自动扩展搜索。原文件不改。
''', encoding='utf-8')
    engine.progress('prepared; preflight passed')


def prepare_directories():
    p = engine.read(HERE/'protocol.json')
    for job in p['jobs']:
        for k in range(6):
            folder = HERE/'runs'/job['run_id']/f'block{k}'
            assert folder.resolve().is_relative_to(HERE.resolve())
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder/'.write_probe'
            probe.write_text('directory QA only', encoding='utf-8'); probe.unlink()


def complexity(value):
    c = value['config']
    return (c.get('depth', c.get('max_depth')), c.get('iterations', c.get('n_estimators')))


def finish():
    engine.check(); engine.initialize()
    p = engine.read(HERE/'protocol.json'); baselines = engine.read(HERE/'baselines.json')
    results = engine.engine.summarize_jobs(p['jobs'], baselines, 'search')
    timing_rows = []
    selected = {}; leaders = {}
    for family, values in results.items():
        base = baselines[family]
        for v in values:
            records = [engine.read(HERE/'runs'/v['run_id']/f'block{k}'/'result.json') for k in range(6)]
            for record in records:
                directory = HERE/'runs'/v['run_id']/f"block{record['fold']}"
                assert engine.sha256(directory/'native_parameters.json') == record['native_sha256']
                assert record['training_seconds'] > 0 and record['inference_seconds'] >= 0
                assert record['fold_wall_seconds'] >= sum(record[key] for key in ['training_seconds', 'inference_seconds', 'preparation_seconds'])
                timing_rows.append(dict(family=family, run_id=v['run_id'], fold=record['fold'],
                    **{key:record[key] for key in ['training_seconds', 'inference_seconds', 'preparation_seconds', 'fold_wall_seconds', 'started_utc', 'ended_utc']}))
            times = [r['training_seconds'] for r in records]
            mean = float(np.mean(times)); old_mean = base['timing']['training_mean_seconds']
            v['timing'] = dict(training_sum_seconds=sum(times), training_mean_seconds=mean,
                training_min_seconds=min(times), training_max_seconds=max(times),
                inference_sum_seconds=sum(r['inference_seconds'] for r in records),
                sixfold_wall_span_seconds=(max(pd.Timestamp(r['ended_utc']) for r in records)-min(pd.Timestamp(r['started_utc']) for r in records)).total_seconds(),
                observed_speedup=old_mean/mean, observed_time_reduction_pct=(1-mean/old_mean)*100)
            v['score_floor_met'] = v['metrics']['utility'] >= base['metrics']['utility']
            v['observed_faster'] = mean < old_mean
            v['eligible_no_score_loss_and_faster'] = v['score_floor_met'] and v['observed_faster']
        eligible = [v for v in values if v['eligible_no_score_loss_and_faster']]
        selected[family] = min(eligible, key=lambda v:(v['timing']['training_mean_seconds'], -v['metrics']['utility'], complexity(v))) if eligible else base
        leaders[family] = min([base]+values, key=lambda v:(-v['metrics']['utility'], complexity(v)))
        for v in values:
            v['score_time_pareto'] = not any(other['metrics']['utility'] >= v['metrics']['utility'] and
                other['timing']['training_mean_seconds'] <= v['timing']['training_mean_seconds'] and
                (other['metrics']['utility'] > v['metrics']['utility'] or other['timing']['training_mean_seconds'] < v['timing']['training_mean_seconds']) for other in [base]+values)
    engine.write_json(HERE/'results.json', results)
    engine.write_json(HERE/'selected_models.json', dict(models=selected, highest_score_models=leaders, selection=p['selection'], no_new_public_score=True))
    pd.DataFrame(timing_rows).to_csv(HERE/'timings.csv', index=False)
    lines = ['# 轻量化精细搜索结果', '', '主目标：pooled OOF score不下降且平均纯训练时间更短。所有比较均为本地重复选择结果，不代表网站分数保证。', '',
        '|模型|深度|树数|score|相对前轮|训练秒/折|观察耗时降幅|达标且更快|', '|---|---:|---:|---:|---:|---:|---:|---|']
    for family, rows in results.items():
        b = baselines[family]; d,n = complexity(b)
        lines.append(f"|{family}前轮|{d}|{n}|{b['metrics']['utility']}|0|{b['timing']['training_mean_seconds']:.2f}|0|基线|")
        for v in rows:
            d,n = complexity(v); t = v['timing']
            lines.append(f"|{family}|{d}|{n}|{v['metrics']['utility']}|{v['gain']:+}|{t['training_mean_seconds']:.2f}|{t['observed_time_reduction_pct']:.1f}%|{v['eligible_no_score_loss_and_faster']}|")
    lines += ['', '## 按本轮目标选择', '']
    for family, v in selected.items():
        lines.append(f"- {family}: {v['run_id']}，score={v['metrics']['utility']}，平均纯fit={v['timing']['training_mean_seconds']:.2f}秒/折。最高score候选另外保存在selected_models.json。")
    lines += ['', '逐折耗时见timings.csv，逐块score、混淆矩阵、阈值及score/time非劣标记见results.json。前轮基线计时复用，负载变化使观察加速不是严格隔离基准；旧消融继续暂停，不自动恢复。未读取官方test/提交/push。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    engine.check()
    engine.write_json(HERE/'qa/verification.json', dict(all_passed=True, fits_checked=60, prediction_rows_checked=10*1402996,
        timing_fields_verified=60, source_hashes_verified=True, floor_and_speed_eligibility_recomputed=True, no_test_access=True))
    engine.progress('complete; QA passed')
    context = engine.read(HERE/'execution_context.json') if (HERE/'execution_context.json').exists() else {}
    context.update(status='complete; QA passed', completed_fits=60, completed_utc=engine.stamp())
    engine.write_json(HERE/'execution_context.json', context)
    note = '\n\n## Fine lightweight search complete\n\n60/60拟合与QA通过。结果models/block_lightweight_fine/FINDINGS.md；严格以前轮OOF分数不降为门槛，在达标配置中比较平均纯训练时间，最高分候选另存。timings.csv保留逐折计时，旧基线负载差异仍需说明；旧变量消融保持暂停，无官方test/提交/push。\n'
    for file in [ROOT/'AGENTS.md', ROOT/'docs/PROGRESS.md']:
        with file.open('a', encoding='utf-8') as handle:
            handle.write(note)
    print('ALL_COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare-only', action='store_true'); args = parser.parse_args()
    if args.prepare_only:
        prepare(); prepare_directories(); return
    lock = HERE/'pipeline.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        prepare(); prepare_directories(); engine.initialize(); engine.run(); finish()
    except Exception:
        engine.write_json(HERE/'failure.json', dict(time_utc=engine.stamp(), traceback=traceback.format_exc(), successful_folds_preserved=True))
        engine.progress('failed; see failure.json')
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
