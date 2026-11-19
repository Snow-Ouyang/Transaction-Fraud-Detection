"""One jointly pruned feature set per submitted model, no single-drop search."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import importlib.util
import os
import sys
import traceback
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];AUDIT=HERE.parent/'current_feature_audit'
SPEC=importlib.util.spec_from_file_location('correlation_joint_timed_engine',HERE.parent/'block_lightweight/run_lightweight.py')
timed=importlib.util.module_from_spec(SPEC);sys.modules[SPEC.name]=timed;SPEC.loader.exec_module(timed)
timed.HERE=HERE;engine=timed.engine;engine.HERE=HERE


def initialize():timed.initialize()


def prepare():
    if (HERE/'manifest.json').exists():engine.verify_sources();assert engine.read(HERE/'qa/preflight.json')['all_passed'];return
    HERE.mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True)
    assert engine.read(AUDIT/'pause_record.json')['status']=='paused_by_user'
    old=engine.read(AUDIT/'protocol.json');eda=engine.read(AUDIT/'eda/results.json')
    p={k:old[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns','models']}
    removals=dict(catboost=['distinct_merchants_1h','personal_nmerch_24h','seconds_same_category','amount_excess_category','amount_to_shrunk_category_mean','has_customer_history'],
        xgboost=['peer__rel_state_1d','personal_nmerch_24h','seconds_same_category','amount_excess_personal','amount_excess_category','amount_to_shrunk_category_mean','has_customer_history'])
    rationale=dict(distinct_merchants_1h='Keep count_1h as direct activity measure; correlation~.998.',
        personal_nmerch_24h='Keep count_24h, correlation~.989; diversity information may still matter and this experiment tests that tradeoff.',
        seconds_same_category='Keep gap_seconds; rank correlation~.987 but Pearson~.063, so this is a rank-based aggressive pruning choice, not exact duplication.',
        amount_excess_personal='Keep raw amt and amount_excess_recent7d; prune highly correlated absolute personal deviation.',
        amount_excess_category='Keep raw amt and amount_excess_recent7d; remove category absolute deviation covering connected high-correlation pairs.',
        amount_to_shrunk_category_mean='Keep amount_to_past_mean as simpler relative amount; Pearson~.971/Spearman~.978.',
        peer__rel_state_1d='Keep global_state_share_1d strict-past version; near-identical state frequency, different same-second handling/precision.',
        has_customer_history='Only current column with most-common value>=99.9%; remove near-constant indicator, retain underlying history/missingness.')
    p.update(workers=6,threads_per_fit=4,jobs=[],removed=removals,removal_rationale=rationale,
        correlation_rule='Abs(Pearson)>=.97 OR abs(Spearman)>=.98 from frozen200k EDA; ensure every qualifying edge loses at least one endpoint.',
        near_constant_rule='Dominant value share>=.999 on all1402996 training rows; only has_customer_history qualifies.',
        design='One frozen joint-prune per family, not singles/unions search. Preserve raw amt/activity and simpler ratio representatives. Other feature values,params,6block OOF unchanged.',
        primary='Actual pooled official OOF score at independently selected per-configuration tie-safe threshold, compared to original submitted baseline.',
        limitations='Correlation is not proof of redundant predictive information; rank-only pairs and missingness can carry fraud information. Repeated OOF selection is not independent performance.',
        no_test_or_kaggle_or_push=True)
    graph={}
    for f,b in p['models'].items():
        assert set(removals[f])<=set(b['features'])
        near=[v['feature'] for v in eda[f]['stats'] if v['dominant_share']>=.999]
        assert near==['has_customer_history'] and set(near)<=set(removals[f])
        edges=[v for v in eda[f]['high_correlation_pairs'] if abs(v['pearson'] or 0)>=.97 or abs(v['spearman'] or 0)>=.98]
        assert all(v['a'] in removals[f] or v['b'] in removals[f] for v in edges)
        graph[f]=dict(covered_edges=edges,near_constants=near)
        features=[c for c in b['features'] if c not in removals[f]];assert len(features)==34
        p['jobs'].append(dict(family=f,run_id=f+'__joint_prune',kind='joint_prune',changed=', '.join(removals[f]),features=features,config=b['config'],removed_features=removals[f]))
    p['total_fits']=12
    engine.write_json(HERE/'protocol.json',p);engine.write_json(HERE/'baselines.json',engine.read(AUDIT/'baselines.json'));engine.write_json(HERE/'qa/graph_coverage.json',dict(all_passed=True,models=graph))
    paths=[Path(__file__),HERE/'protocol.json',HERE/'baselines.json',AUDIT/'protocol.json',AUDIT/'manifest.json',AUDIT/'eda/results.json',AUDIT/'qa/preflight.json',
        HERE.parent/'block_lightweight/run_lightweight.py',HERE.parent/'block_feature_selection/run_block_selection.py',ROOT/'models/capacity_comparison/model_io.py',ROOT/'models/core_baseline/run_core.py']
    paths += [HERE.parent/'block_feature_selection/columns'/f'{k}.npy' for k in ['ID','y','fold']]
    paths += [Path(p['columns'][c]['path']) for c in {c for b in p['models'].values() for c in b['features']}]
    prior_hashes=engine.read(AUDIT/'manifest.json')['hashes']
    for path in paths:
        name=path.relative_to(ROOT).as_posix()
        if name in prior_hashes:assert engine.sha256(path)==prior_hashes[name]
    engine.write_json(HERE/'manifest.json',dict(created_utc=engine.stamp(),hashes={x.relative_to(ROOT).as_posix():engine.sha256(x) for x in paths}))
    engine.write_json(HERE/'qa/preflight.json',dict(all_passed=True,current_baselines={f:b['metrics']['utility'] for f,b in p['models'].items()},
        old_single_drop_paused=True,joint_configurations=2,new_fits=12,features_after={j['family']:len(j['features']) for j in p['jobs']},
        all_high_correlation_edges_covered=True,only_one_near_constant_column=True,frozen_hashes_verified=True))
    (HERE/'README.md').write_text('''# 高相关与近常数变量联合精简

用户要求中断全部单删，直接删除每个高相关pair一端及近常数列观察整体效果。current_feature_audit单删已暂停，成功折不删除，不自动恢复。

依据冻结EDA，以|Pearson|>=.97或|Spearman|>=.98定义高相关边；主导值>=99.9%定义近常数（实际只有has_customer_history）。保留raw amt、直接交易频次、amount_to_past_mean、近期金额差额，去除替代列。所有高相关边都至少去除一端，覆盖QA通过，具体理由见protocol。

- CB40→34：删distinct_merchants_1h、personal_nmerch_24h、seconds_same_category、amount_excess_category、amount_to_shrunk_category_mean、has_customer_history。
- XGB41→34：删peer__rel_state_1d、personal_nmerch_24h、seconds_same_category、amount_excess_personal、amount_excess_category、amount_to_shrunk_category_mean、has_customer_history。

gap_seconds与seconds_same_category仅秩相关很高、Pearson很低，语义不完全重复；金额派生和冷启动指示可能有预测价值。这是有意的联合精简实验，不预设能提分，不把VIF当树模型的线性假设。

只测试两套联合配置，共12新拟合，原CB40/7/600和XGB41/5/1200同参数基线复用，六块OOF/tie-safe阈值规则保持，4线程每模型/6进程。单个变量的影响不在本实验隔离；若下降不能立即归因某一列。全部完成后结果/逐块增益/混淆矩阵/计时统一汇总。无自动继续单删、额外组合、变量、权重、调参、test预测/上传查分/push/封存。
''',encoding='utf-8')
    engine.update('prepared; joint-prune preflight passed',planned_new_fits=12)


def train():
    p=engine.read(HERE/'protocol.json')
    for j in p['jobs']:
        for k in range(6):
            folder=HERE/'runs'/j['run_id']/f'block{k}';folder.mkdir(parents=True,exist_ok=True)
            probe=folder/'.write_probe';probe.write_text('directory QA',encoding='utf-8');probe.unlink()
    with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
        for j in p['jobs']:
            engine.update('joint-prune training',current_run=j['run_id'],planned_new_fits=12)
            pending=[]
            for k in range(6):
                if (HERE/'runs'/j['run_id']/f'block{k}'/'result.json').exists():engine.validate_fold(j,k)
                else:pending.append(k)
            for future in as_completed([pool.submit(timed.fit,j,k) for k in pending]):
                print('FOLD_COMPLETE',*future.result(),flush=True);engine.update('joint-prune training',current_run=j['run_id'],planned_new_fits=12)


def finish():
    engine.verify_sources();p=engine.read(HERE/'protocol.json');baselines=engine.read(HERE/'baselines.json')
    results=engine.summarize_jobs(p['jobs'],baselines,'joint');rows=[];selected={}
    lines=['# 联合精简：结果','','固定当前已提交模型参数和六块OOF，每模型仅一套联合删除。score为本地选择分数，不是网站结果。','',
        '|模型|原输入|新输入|原score|新score|增益|提分块数|纯训练秒/折|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for f,values in results.items():
        v=values[0];records=[]
        for k in range(6):
            folder=HERE/'runs'/v['run_id']/f'block{k}';r=engine.read(folder/'result.json')
            assert r['native_sha256']==engine.sha256(folder/'native_parameters.json')
            records.append(r);rows.append(dict(family=f,fold=k,**{q:r[q] for q in ['training_seconds','inference_seconds','preparation_seconds','fold_wall_seconds','started_utc','ended_utc']}))
        v['mean_training_seconds']=float(np.mean([r['training_seconds'] for r in records]))
        b=baselines[f];selected[f]=v if v['metrics']['utility']>=b['metrics']['utility'] else b
        lines.append(f"|{f}|{len(b['features'])}|{len(v['features'])}|{b['metrics']['utility']}|{v['metrics']['utility']}|{v['gain']:+}|{v['positive_blocks']}/6|{v['mean_training_seconds']:.2f}|")
    lines+=['','全部逐块指标、阈值和混淆矩阵见results.json，逐折计时timings.csv。联合改变多列，没有隔离各列贡献；不把相关性当作无用的证据。原基线记录保留，不自动覆盖公开最佳或生成提交。']
    engine.write_json(HERE/'results.json',results);engine.write_json(HERE/'selected_models.json',dict(models=selected,basis='One tested joint-prune vs original; no extra search.',no_public_score=True))
    pd.DataFrame(rows).to_csv(HERE/'timings.csv',index=False);(HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    engine.verify_sources();engine.write_json(HERE/'qa/completion.json',dict(all_passed=True,new_fits=12,prediction_rows_checked=2*1402996,source_hashes_verified=True,no_test_access=True))
    engine.update('complete; all QA passed',total_new_fits=12)
    ctx=engine.read(HERE/'execution_context.json') if (HERE/'execution_context.json').exists() else {};ctx.update(status='complete; QA passed',completed_utc=engine.stamp());engine.write_json(HERE/'execution_context.json',ctx)
    note='\n\n## Correlation joint-prune complete\n\nmodels/correlation_joint_prune/12折联合精简与QA完成，CB40→34、XGB41→34。结果FINDINGS.md/results.json和timings.csv；未自动恢复单删或扩展组合，无official test/提交/push。\n'
    for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
        with path.open('a',encoding='utf-8') as handle:handle.write(note)
    print('CAMPAIGN_ALL_COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:prepare();initialize();train();finish()
    except Exception:
        engine.write_json(HERE/'failure.json',dict(time_utc=engine.stamp(),traceback=traceback.format_exc(),successful_folds_preserved=True));engine.update('failed; see failure.json');raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
