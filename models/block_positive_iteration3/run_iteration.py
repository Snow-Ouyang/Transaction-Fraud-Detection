"""Third conditional step: XGB prior-positive drops and both-model positive adds."""
from pathlib import Path
import argparse
import importlib.util
import os
import sys
import traceback
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PRIOR=HERE.parent/'block_positive_followup'
SPEC=importlib.util.spec_from_file_location('iteration3_positive_engine',PRIOR/'run_positive_followup.py')
previous=importlib.util.module_from_spec(SPEC);sys.modules[SPEC.name]=previous;SPEC.loader.exec_module(previous)
previous.HERE=HERE;previous.PRIOR=PRIOR
campaign=previous.campaign;campaign.HERE=HERE;campaign.timed.HERE=HERE
engine=previous.engine;engine.HERE=HERE


def prepare():
    if (HERE/'manifest.json').exists():
        engine.verify_sources();assert engine.read(HERE/'qa/preflight.json')['all_passed'];return
    HERE.mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True)
    assert engine.read(PRIOR/'qa/completion.json')['all_passed']
    source=engine.read(PRIOR/'protocol.json');selected=engine.read(PRIOR/'selected_models.json')['models']
    drop=engine.read(PRIOR/'drop_results.json');add=engine.read(PRIOR/'add_results.json');high=engine.read(PRIOR/'confirmation_results.json')
    campaign.initialize()
    baselines={f:previous.baseline_from(v) for f,v in selected.items()}
    high_baselines={f:previous.baseline_from(high[f][0],high=True) for f in selected}
    assert baselines['catboost']['metrics']['utility']==483335 and baselines['xgboost']['metrics']['utility']==494070
    p={k:source[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns']}
    p.update(models=baselines,high_baselines=high_baselines,workers=6,threads_per_fit=4,drop_jobs=[],addition_candidates={},candidate_audit=[],
        primary='Pooled actual6block OOF official score. Strict prior positive gain>0 restricts candidates before results.',
        deletion='Only XGB still-present positive nonwinner deletions from immediate prior stage. Independently test each, include current best baseline. No CB deletion or merged removal.',
        addition='After XGB drop QA, lock best actually tested XGB. CB remains current baseline. Individually test absent immediate-prior positive additions, no cumulative merge or new/negative candidates.',
        confirmation='If final features change, one6fold check per family with its higher-score parameters versus previous same-feature higher-score baseline.<=12fits.',
        limitations='Repeated OOF feature/threshold selection and future labels for past blocks; no independent generalization/public guarantee.',
        no_test_or_kaggle_or_push=True)
    for f,b in baselines.items():
        for v in drop[f]:
            eligible=f=='xgboost' and v['gain']>0 and v['changed'] in b['features']
            p['candidate_audit'].append(dict(family=f,kind='drop',feature=v['changed'],previous_gain=v['gain'],eligible=eligible))
            if eligible:
                c=v['changed'];p['drop_jobs'].append(dict(family=f,run_id=f+'__drop__'+c,kind='drop',changed=c,
                    features=[x for x in b['features'] if x!=c],config=b['config'],previous_run=v['run_id'],previous_gain=v['gain']))
        p['addition_candidates'][f]=[]
        for v in add[f]:
            c=v['changed'];eligible=v['gain']>0 and c not in b['features']
            p['candidate_audit'].append(dict(family=f,kind='add',feature=c,previous_gain=v['gain'],eligible=eligible))
            if eligible:p['addition_candidates'][f].append(dict(feature=c,previous_gain=v['gain'],previous_run=v['run_id'],candidate_sources=v.get('candidate_sources',[])))
    assert [j['changed'] for j in p['drop_jobs']]==['past_count','amount_to_past_mean']
    assert len(p['addition_candidates']['catboost'])==29 and len(p['addition_candidates']['xgboost'])==2
    p.update(drop_fits=12,planned_add_fits=186,planned_core_fits=198)
    engine.write_json(HERE/'protocol.json',p);engine.write_json(HERE/'baselines.json',baselines);engine.write_json(HERE/'high_baselines.json',high_baselines)
    paths=[Path(__file__),HERE/'protocol.json',HERE/'baselines.json',HERE/'high_baselines.json',PRIOR/'run_positive_followup.py',
        PRIOR/'protocol.json',PRIOR/'manifest.json',PRIOR/'qa/completion.json',PRIOR/'selected_models.json',PRIOR/'drop_results.json',
        PRIOR/'add_results.json',PRIOR/'confirmation_results.json',PRIOR/'timings.csv',
        HERE.parent/'block_feature_selection_fast/run_fast_selection.py',HERE.parent/'block_lightweight/run_lightweight.py',
        HERE.parent/'block_feature_selection/run_block_selection.py',ROOT/'models/capacity_comparison/model_io.py',ROOT/'models/core_baseline/run_core.py']
    paths += [HERE.parent/'block_feature_selection/columns'/f'{k}.npy' for k in ['ID','y','fold']]
    paths += [Path(v['path']) for v in p['columns'].values()]
    for v in list(baselines.values())+list(high_baselines.values()):
        for k in range(6):
            folder=PRIOR/'runs'/v['source_run']/f'block{k}'
            paths += [folder/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    hashes=engine.read(PRIOR/'manifest.json')['hashes']
    for path in paths:
        key=path.relative_to(ROOT).as_posix()
        if key in hashes:assert engine.sha256(path)==hashes[key]
    engine.write_json(HERE/'manifest.json',dict(created_utc=engine.stamp(),hashes={x.relative_to(ROOT).as_posix():engine.sha256(x) for x in paths}))
    # Check all possible stage2 reference lists against previously tested ordered sets.
    old={f:{tuple(b['features'])} for f,b in baselines.items()}
    for f in old:old[f].update(tuple(v['features']) for v in drop[f]+add[f])
    assert not any(tuple(j['features']) in old[j['family']] for j in p['drop_jobs'])
    for f,b in baselines.items():
        for ref in [b]+[j for j in p['drop_jobs'] if j['family']==f]:
            for c in p['addition_candidates'][f]:assert tuple(ref['features']+[c['feature']]) not in old[f]
    engine.write_json(HERE/'qa/preflight.json',dict(all_passed=True,rows=1402996,blocks=6,
        baseline_scores={f:v['metrics']['utility'] for f,v in baselines.items()},
        high_baseline_scores={f:v['metrics']['utility'] for f,v in high_baselines.items()},
        deletion_candidates=2,catboost_additions=29,xgboost_additions=2,planned_core_fits=198,reused_baseline_fits=24,
        all_possible_prior_duplicate_sets_excluded=True,unchanged_models_and_source_hashes_verified=True))
    times=pd.read_csv(PRIOR/'timings.csv');times=times.loc[times.phase!='high_confirmation']
    summary=times.groupby('family').training_seconds.agg(['mean','median','max']).to_dict('index')
    engine.write_json(HERE/'runtime_estimate.json',dict(previous_perfold_seconds=summary,practical_core_hours=[2.5,4],
        confirmation_extra_minutes=[15,30],caveat='Previous CB timings contain a long outlier, likely host load/pause; source unproven. Same6process4thread layout; sleep/pressure can extend duration.'))
    (HERE/'README.md').write_text('''# 条件迭代第三步：只复测上轮正增益候选

当前最佳基线CB483335、XGB494070，均40项。保持速度配置CB7/600、XGB5/1000及六块OOF/其他参数，复用24个轻量与高分参考折。所有缓存原地复用，源码/旧协议不改。

阶段1仅XGBoost分别删除past_count、amount_to_past_mean，共2配置12折；CatBoost不新增删除。锁定当前或最佳实际单删。阶段2分别对CB29、XGB2个上轮单加正增益且未入选变量独立添加，共31配置186折。不遍历负/零项、不合并单删单加收益、不做笛卡尔积或新变量。完整候选来源在protocol.json冻结，上一轮增益不是本轮的保证。

主排序为pooled六块OOF官方实际score，阈值tie-safe、同效用少标记；逐块辅助。不把旧阶段基线混用，新增后输入数可能41，取决于本轮删除是否获益。6进程每模型4线程，父进程顺序预建输出目录/写探测，每成功折记录纯fit/predict/适配/整折时间、schema/native/概率hash，恢复不重训。全量完成后统一读分数，不频繁查看中间score。

如最终特征改变，按高分配置每模型最多6折复核（共<=12），高分参考是同当前40项CB481340/XGB494070。核心198拟合预计2.5–4小时，复核另15–30分钟，负载/机器休眠可能延长。最终完成标志qa/completion.json，结果FINDINGS/selected_models/confirmation_results/timings。

OOF重复选择与未来标签训练早期块的局限保留，不能保证独立或网站分数。无official test/生成提交/上传查分/push/封存/新HPO或工程，旧depth10记录仍保留暂停。
''',encoding='utf-8')
    engine.update('prepared; third-step preflight passed',planned_drop_fits=12,planned_add_fits=186)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        prepare();campaign.initialize();engine.verify_sources();p=engine.read(HERE/'protocol.json')
        campaign.train(p['drop_jobs'],'iteration3 XGB positive conditional drops')
        drops=engine.summarize_jobs(p['drop_jobs'],engine.read(HERE/'baselines.json'),'drop');engine.verify_sources()
        add=previous.lock_additions(drops)
        print('XGB_DROP_QA_COMPLETE; ADDITIONS_LOCKED',len(add['jobs']),add['total_fits'],flush=True)
        campaign.train(add['jobs'],'iteration3 positive conditional additions')
        additions=engine.summarize_jobs(add['jobs'],add['selected'],'add');previous.finish_core(add,additions)
        confirm=campaign.confirmation_jobs();campaign.train(confirm,'iteration3 higher-score confirmation')
        checked=engine.summarize_jobs(confirm,engine.read(HERE/'high_baselines.json'),'confirmation')
        campaign.finalize_timings(p['drop_jobs']+add['jobs']+confirm)
        with (HERE/'FINDINGS.md').open('a',encoding='utf-8') as handle:
            handle.write('\n\n## 高分参数相对本轮起点同输入复核\n')
            for f,values in checked.items():
                if not values:handle.write(f'\n- {f}: 特征不变，未新增复核。\n')
                for v in values:handle.write(f"\n- {f}: score={v['metrics']['utility']}，相对同参数本轮起点{v['gain']:+}，{v['positive_blocks']}/6块提高。\n")
        engine.verify_sources();total=len(p['drop_jobs'])*6+add['total_fits']+len(confirm)*6
        engine.write_json(HERE/'qa/completion.json',dict(all_passed=True,drop_fits=len(p['drop_jobs'])*6,add_fits=add['total_fits'],
            confirmation_fits=len(confirm)*6,total_new_fits=total,no_test_access=True,source_manifest_sha256=engine.sha256(HERE/'manifest.json'),timings_sha256=engine.sha256(HERE/'timings.csv')))
        engine.update('complete; all stages and timing QA passed',total_new_fits=total)
        context=engine.read(HERE/'execution_context.json') if (HERE/'execution_context.json').exists() else {}
        context.update(status='complete; all QA passed',completed_utc=engine.stamp(),total_new_fits=total);engine.write_json(HERE/'execution_context.json',context)
        note='\n\n## Conditional iteration3 complete\n\nmodels/block_positive_iteration3/完成仅XGB两项条件单删、CB/XGB正增益条件添加及条件高分复核。最终qa/completion.json、FINDINGS.md/selected_models.json/confirmation_results.json/timings.csv记录结果；无新test/提交/push或自动扩量。\n'
        for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
            with path.open('a',encoding='utf-8') as handle:handle.write(note)
        print('CAMPAIGN_ALL_COMPLETE',flush=True)
    except Exception:
        engine.write_json(HERE/'failure.json',dict(time_utc=engine.stamp(),traceback=traceback.format_exc(),successful_folds_preserved=True))
        engine.update('failed; successful folds preserved; see failure.json');raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
