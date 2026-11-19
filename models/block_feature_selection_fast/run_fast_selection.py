"""Restart frozen six-block drop/add design using the approved faster models."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import importlib.util
import os
import sys
import traceback
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = HERE.parent/'block_feature_selection'
FINE = HERE.parent/'block_lightweight_fine'
LIGHT = HERE.parent/'block_lightweight'
SPEC = importlib.util.spec_from_file_location('fast_selection_timed_engine', LIGHT/'run_lightweight.py')
timed = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = timed
SPEC.loader.exec_module(timed)
timed.HERE = HERE
engine = timed.engine
engine.HERE = HERE


def initialize():
    timed.initialize()


def check():
    engine.verify_sources()


def replay_baseline(family, stage, source_run, kind):
    source = engine.read(stage/'results.json')[family]
    value = next(v for v in source if v['run_id'] == source_run)
    job = dict(family=family, run_id=f'{family}__{kind}_baseline', kind='baseline', changed=None,
               features=value['features'], config=value['config'])
    score = np.empty(len(engine.META['ID']), dtype='float64')
    for k in range(6):
        folder = stage/'runs'/source_run/f'block{k}'
        record = engine.read(folder/'result.json'); saved = np.load(folder/'scores.npz')
        assert record['score_sha256'] == engine.sha256(folder/'scores.npz')
        assert record['job']['features'] == value['features'] and record['job']['config'] == value['config']
        mask = engine.META['fold'] == k
        np.testing.assert_array_equal(saved['ID'], engine.META['ID'][mask])
        np.testing.assert_array_equal(saved['y'], engine.META['y'][mask])
        score[mask] = saved['score']
    baseline = engine.summarize_scores(score, job)
    assert baseline['metrics'] == value['metrics']
    assert baseline['threshold_choice'] == value['threshold_choice']
    baseline['timing'] = value['timing']
    baseline['source_stage'] = stage.relative_to(ROOT).as_posix()
    baseline['source_run'] = source_run
    return baseline


def prepare():
    if (HERE/'manifest.json').exists():
        check()
        assert engine.read(HERE/'qa/preflight.json')['all_passed']
        return
    HERE.mkdir(exist_ok=True)
    (HERE/'qa').mkdir(exist_ok=True)
    (HERE/'runs').mkdir(exist_ok=True)
    assert engine.read(ORIGINAL/'pause_record.json')['status'] == 'paused_by_user'
    assert engine.read(FINE/'qa/verification.json')['all_passed']
    assert engine.read(LIGHT/'qa/verification.json')['all_passed']
    original = engine.read(ORIGINAL/'protocol.json')
    initialize()
    baselines = {family: replay_baseline(family, FINE, rid, 'fast') for family, rid in
        [('catboost', 'catboost__d7__n600'), ('xgboost', 'xgboost__d5__n1000')]}
    high_baselines = dict(catboost=replay_baseline('catboost', LIGHT, 'catboost__d8__n800', 'high'),
                          xgboost=replay_baseline('xgboost', FINE, 'xgboost__d5__n1200', 'high'))
    assert baselines['catboost']['metrics']['utility'] == 464850
    assert baselines['xgboost']['metrics']['utility'] == 477360
    p = {k: original[k] for k in ['seed', 'categorical_features', 'catboost_fixed', 'xgboost_fixed', 'utility',
        'teammate_candidates', 'exact_duplicate_aliases', 'historical_neutral', 'historical_neutral_audit',
        'primary', 'secondary', 'threshold', 'phase1', 'phase2', 'candidate_policy', 'validation_limit', 'constraints']}
    p['models'] = baselines
    p['high_baselines'] = high_baselines
    p['columns'] = {c: dict(**v, source_path=v['path']) for c,v in original['columns'].items()}
    for c in p['columns']:
        p['columns'][c]['path'] = str((ORIGINAL/original['columns'][c]['path']).resolve())
    p.update(workers=6, threads_per_fit=4, drop_jobs=[], drop_fits=480,
        restart='New experiment; old depth10 six-fold results remain paused and are not reused as fast-model results.',
        timing='Pure fit,predict,preparation,whole-fold wall clocks via audited lightweight runner. Six concurrent folds per configuration; four threads/model.',
        confirmation='After both fast phases QA, refit final actually-tested winner with higher-score family configuration only if feature list differs from original40. At most6fits/family,12total. Compare against its own cached high-score40 baseline; do not overwrite fast selection or merge changes.',
        no_official_test_or_kaggle_or_push=True)
    for family, b in baselines.items():
        assert b['features'] == original['models'][family]['features'] and len(b['features']) == 40
        for c in b['features']:
            p['drop_jobs'].append(dict(family=family, run_id=family+'__drop__'+c, kind='drop', changed=c,
                features=[v for v in b['features'] if v != c], config=b['config']))
    engine.write_json(HERE/'protocol.json', p)
    engine.write_json(HERE/'baselines.json', baselines)
    engine.write_json(HERE/'high_baselines.json', high_baselines)
    paths = [Path(__file__), HERE/'protocol.json', HERE/'baselines.json', HERE/'high_baselines.json',
        ORIGINAL/'run_block_selection.py', ORIGINAL/'protocol.json', ORIGINAL/'manifest.json', ORIGINAL/'qa/preflight.json',
        LIGHT/'run_lightweight.py', LIGHT/'qa/verification.json', LIGHT/'results.json',
        FINE/'qa/verification.json', FINE/'results.json',
        ROOT/'models/capacity_comparison/model_io.py', ROOT/'models/core_baseline/run_core.py']
    paths += [ORIGINAL/'columns'/f'{key}.npy' for key in ['ID','y','fold']]
    paths += [Path(v['path']) for v in p['columns'].values()]
    for value in list(baselines.values())+list(high_baselines.values()):
        for k in range(6):
            folder = ROOT/value['source_stage']/'runs'/value['source_run']/f'block{k}'
            paths += [folder/name for name in ['result.json','scores.npz','schema.json','native_parameters.json']]
    prior_hashes = engine.read(ORIGINAL/'manifest.json')['hashes']
    for path in paths:
        name = path.relative_to(ROOT).as_posix()
        if name in prior_hashes:
            assert engine.sha256(path) == prior_hashes[name]
    engine.write_json(HERE/'manifest.json', dict(created_utc=engine.stamp(), hashes={v.relative_to(ROOT).as_posix():engine.sha256(v) for v in paths}))
    # Estimate without reading any new scores; exact add counts await the drop lock.
    estimates = {}
    for family, b in baselines.items():
        peer_count = sum(not any(c in b['features'] for c in p['exact_duplicate_aliases'][candidate]) for candidate in p['teammate_candidates'])
        neutral_count = sum(c not in b['features'] for c in p['historical_neutral'][family])
        seconds = b['timing']['training_mean_seconds']
        estimates[family] = dict(training_seconds_per_fold=seconds, drop_configs=40,
            estimated_add_configs=peer_count+neutral_count,
            estimated_drop_wall_seconds=40*seconds, estimated_add_wall_seconds=(peer_count+neutral_count)*seconds)
    total = sum(v['estimated_drop_wall_seconds']+v['estimated_add_wall_seconds'] for v in estimates.values())
    engine.write_json(HERE/'runtime_estimate.json', dict(source='Measured previous6concurrent folds/4threads with exact selected fast models.',
        families=estimates, pure_fit_ideal_total_hours=total/3600, practical_total_hours=[8,11],
        practical_drop_hours=[3.5,4.5], practical_add_hours=[4.5,6], confirmation_max_new_fits=12,
        caveats='Adds/schema/probability saving/QA and unequal fold duration add overhead. Candidate count freezes only after drops. Higher-score confirmation may add30-60minutes. Memory pressure/external load can delay further.'))
    engine.write_json(HERE/'qa/preflight.json', dict(all_passed=True, rows=1402996, fraud=10593, blocks=6,
        fast_baseline_scores={f:b['metrics']['utility'] for f,b in baselines.items()},
        drop_configurations=80, drop_fits=480, reused_fast_baseline_fits=12, reused_high_baseline_fits=12,
        candidates_sources_unchanged=True, original_depth10_campaign_remains_paused=True,
        checks='Cached fast/high6fold IDs/labels/threshold/utility exactly reproduced; fixed40 lists; new configuration-only change; original frozen data/candidate hashes.'))
    (HERE/'README.md').write_text('''# 速度优先配置：六块OOF单删与逐项加回

用户授权重启：CatBoost depth7/600树，XGBoost depth5/1000树；其余参数、40项原输入、六块OOF完全沿用。新基线复用已QA概率，CB464850/XGB477360。旧depth10实验保留已成功6折并继续标记暂停，不混用结果，不复制1.29GB列缓存。

阶段1：两模型各40项独立删除，80配置480拟合。最高pooled官方score选原始或实际测过的单删，不能机械合并删除。阶段2：各自锁定候选后，逐项加入队友原50列中缺席且未精确去重的列，以及历史单删近似持平列；全部来源/别名沿用原冻结设计，实际缺席集合只在阶段1QA后冻结。各添加分支独立，不累积。主指标为pooled OOF总score，一组共同tie-safe阈值，逐块指标辅助。

6进程×4线程，每配置同时派发6折；父进程提前顺序创建并写入探测目录。每折保存纯训练/预测/适配/整折计时、schema、参数和紧凑概率，成功折验证后可断点恢复。全部分支完成才读分数，不频繁轮询。估计单删3.5–4.5小时，加回4.5–6小时，两阶段约8–11小时，候选数量与负载变化会影响耗时，见runtime_estimate.json。

两阶段后，仅对特征确有变化的最终最佳已测候选，用CB8/800及XGB5/1200高分配置各最多6折复核，最多12追加拟合；与各自高分40项基线比较，不替代轻量筛选结果，也不机械合并收益。此复核可能额外30–60分钟。无后续盲目扩量或自动调参。

OOF反复用于变量和阈值选择、旧块使用未来标签，所以本地增益不保证public。队友peer__变量保留原同秒行历史语义，本方严格秒排除保持不变。官方test不读取、不生成预测、不上传/查分、不push、不保存原生权重。原实验文件不改。
''', encoding='utf-8')
    engine.update('prepared; preflight passed', planned_drop_fits=480)


def train(jobs, stage):
    # Precreate all folders before workers touch any common parent.
    for job in jobs:
        for k in range(6):
            folder = HERE/'runs'/job['run_id']/f'block{k}'
            assert folder.resolve().is_relative_to(HERE.resolve())
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder/'.write_probe'; probe.write_text('directory QA', encoding='utf-8'); probe.unlink()
    engine.update(stage, phase_total_fits=len(jobs)*6)
    with ProcessPoolExecutor(max_workers=6, initializer=initialize) as pool:
        for job in jobs:
            pending = []
            for k in range(6):
                if (HERE/'runs'/job['run_id']/f'block{k}'/'result.json').exists():
                    engine.validate_fold(job,k)
                else:
                    pending.append(k)
            for future in as_completed([pool.submit(timed.fit,job,k) for k in pending]):
                rid,k,status = future.result()
                print('FOLD_COMPLETE',rid,k,status,flush=True)
                engine.update(stage, phase_total_fits=len(jobs)*6)


def confirmation_jobs():
    p = engine.read(HERE/'protocol.json')
    final = engine.read(HERE/'selected_models.json')['models']
    jobs = []
    for family,value in final.items():
        if value['features'] != p['models'][family]['features']:
            jobs.append(dict(family=family,run_id=family+'__high_confirmation',kind='high_confirmation',
                changed=value['run_id'],features=value['features'],config=p['high_baselines'][family]['config']))
    lock = dict(jobs=jobs,total_fits=6*len(jobs),fast_selection_sha256=engine.sha256(HERE/'selected_models.json'),
        high_baselines_sha256=engine.sha256(HERE/'high_baselines.json'))
    path = HERE/'confirmation_lock.json'
    if path.exists():
        assert engine.read(path)==lock
    else:
        engine.write_json(path,lock)
    return jobs


def finalize_timings(all_jobs):
    records=[]
    for job in all_jobs:
        for k in range(6):
            folder=HERE/'runs'/job['run_id']/f'block{k}'
            r=engine.read(folder/'result.json')
            assert r['native_sha256']==engine.sha256(folder/'native_parameters.json')
            assert r['training_seconds']>0 and r['fold_wall_seconds']>=sum(r[v] for v in ['training_seconds','inference_seconds','preparation_seconds'])
            records.append(dict(family=job['family'],run_id=job['run_id'],phase=job['kind'],fold=k,
                **{v:r[v] for v in ['training_seconds','inference_seconds','preparation_seconds','fold_wall_seconds','started_utc','ended_utc']}))
    pd.DataFrame(records).to_csv(HERE/'timings.csv',index=False)
    engine.write_json(HERE/'qa/timings.json',dict(all_passed=True,folds_checked=len(records),all_native_parameter_hashes_verified=True))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:
        prepare();return
    lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        prepare();initialize();check();p=engine.read(HERE/'protocol.json')
        train(p['drop_jobs'],'fast single-drop training')
        drops=engine.summarize_jobs(p['drop_jobs'],engine.read(HERE/'baselines.json'),'drop')
        check();add=engine.lock_additions(drops)
        print('DROP_QA_COMPLETE; ADDITIONS_LOCKED',len(add['jobs']),add['total_fits'],flush=True)
        train(add['jobs'],'fast individual-add training')
        additions=engine.summarize_jobs(add['jobs'],add['selected'],'add')
        engine.finish(add,additions)
        # engine.finish finalizes the two-phase core; this wrapper owns final status.
        engine.update('fast phases complete; high-score confirmation pending')
        confirm=confirmation_jobs();train(confirm,'higher-score candidate confirmation')
        checked=engine.summarize_jobs(confirm,engine.read(HERE/'high_baselines.json'),'confirmation')
        finalize_timings(p['drop_jobs']+add['jobs']+confirm)
        with (HERE/'FINDINGS.md').open('a',encoding='utf-8') as handle:
            handle.write('\n\n## 高分参数复核\n\n轻量筛选与高分复核使用各自基线，不混用差值。\n')
            for family,rows in checked.items():
                if not rows:
                    handle.write(f'\n- {family}: 特征未变，无需新增复核。\n')
                for value in rows:
                    handle.write(f"\n- {family}: 高分参数score={value['metrics']['utility']}，相对原40项高分基线{value['gain']:+}；{value['positive_blocks']}/6块提高。\n")
        check();engine.write_json(HERE/'qa/completion.json',dict(all_passed=True,drop_fits=480,add_fits=add['total_fits'],
            confirmation_fits=len(confirm)*6,total_new_fits=480+add['total_fits']+6*len(confirm),no_test_access=True,
            timings_sha256=engine.sha256(HERE/'timings.csv'),source_manifest_sha256=engine.sha256(HERE/'manifest.json')))
        engine.update('complete; all phases and timing QA passed',total_new_fits=480+add['total_fits']+6*len(confirm))
        context=engine.read(HERE/'execution_context.json') if (HERE/'execution_context.json').exists() else {}
        context.update(status='complete; all QA passed',completed_utc=engine.stamp())
        engine.write_json(HERE/'execution_context.json',context)
        note='\n\n## Fast six-block feature campaign complete\n\n速度优先配置单删/逐项加回及条件高分复核完成，QA见models/block_feature_selection_fast/qa/completion.json；结果FINDINGS.md/selected_models.json/confirmation_results.json，逐折耗时timings.csv。原depth10实验仍保留暂停记录，无test/上传/push。\n'
        for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
            with path.open('a',encoding='utf-8') as handle:handle.write(note)
        print('CAMPAIGN_ALL_COMPLETE',flush=True)
    except Exception:
        engine.write_json(HERE/'failure.json',dict(time_utc=engine.stamp(),traceback=traceback.format_exc(),successful_folds_preserved=True))
        engine.update('failed; successful folds preserved; see failure.json')
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=='__main__':
    main()
