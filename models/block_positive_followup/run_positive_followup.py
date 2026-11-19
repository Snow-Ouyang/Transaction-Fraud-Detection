"""Conditional second-step drop/add restricted to prior positive nonwinners."""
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
PRIOR = HERE.parent/'block_feature_selection_fast'
SPEC = importlib.util.spec_from_file_location('positive_followup_frozen_engine', PRIOR/'run_fast_selection.py')
campaign = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = campaign
SPEC.loader.exec_module(campaign)
campaign.HERE = HERE
campaign.timed.HERE = HERE
engine = campaign.engine
engine.HERE = HERE


def baseline_from(source_value, high=False):
    family=source_value['family']
    job=dict(family=family,run_id=family+('__high_baseline' if high else '__baseline'),kind='baseline',changed=None,
        features=source_value['features'],config=source_value['config'])
    scores=np.empty(len(engine.META['ID']),dtype='float64')
    for k in range(6):
        folder=PRIOR/'runs'/source_value['run_id']/f'block{k}'
        r=engine.read(folder/'result.json');a=np.load(folder/'scores.npz');mask=engine.META['fold']==k
        assert r['job']['features']==job['features'] and r['job']['config']==job['config']
        assert r['score_sha256']==engine.sha256(folder/'scores.npz')
        np.testing.assert_array_equal(a['ID'],engine.META['ID'][mask]);np.testing.assert_array_equal(a['y'],engine.META['y'][mask])
        scores[mask]=a['score']
    value=engine.summarize_scores(scores,job)
    assert value['metrics']==source_value['metrics'] and value['threshold_choice']==source_value['threshold_choice']
    value['source_run']=source_value['run_id']
    return value


def prepare():
    if (HERE/'manifest.json').exists():
        engine.verify_sources();assert engine.read(HERE/'qa/preflight.json')['all_passed'];return
    HERE.mkdir(exist_ok=True);(HERE/'runs').mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True)
    assert engine.read(PRIOR/'qa/completion.json')['all_passed']
    previous=engine.read(PRIOR/'protocol.json')
    selected=engine.read(PRIOR/'selected_models.json')['models']
    drop=engine.read(PRIOR/'drop_results.json');add=engine.read(PRIOR/'add_results.json')
    confirmations=engine.read(PRIOR/'confirmation_results.json')
    campaign.initialize()
    baselines={f:baseline_from(v) for f,v in selected.items()}
    high={f:baseline_from(confirmations[f][0],high=True) for f in selected}
    assert baselines['catboost']['metrics']['utility']==477600
    assert baselines['xgboost']['metrics']['utility']==492855
    p={k:previous[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility','columns']}
    p.update(models=baselines,high_baselines=high,workers=6,threads_per_fit=4,drop_jobs=[],addition_candidates={},candidate_audit=[],
        primary='Pooled actual six-block OOF official score. Frozen strict positive prior gain>0 determines eligibility, not current results.',
        phase1='Current best40 each family; retest only still-present prior positive single-drop nonwinners. Select best actually tested one or current40; no merged deletions.',
        phase2='Lock phase1 winner; independently add absent previous positive single-add nonwinners. No negative/zero candidates, cumulative additions, Cartesian pairs or new features.',
        near_zero='No invented tolerance: positive means prior pooled integer score gain>0, even10/25points. All small effects shown; not statistical significance.',
        verification='Only changed final winner per family receives one6fold high-config check against prior high-config current-best40 baseline;<=12extra fits.',
        no_test_or_kaggle_or_push=True,old_depth10_campaign_remains_paused=True)
    for family,b in baselines.items():
        seen=set()
        for value in drop[family]:
            c=value['changed'];eligible=value['gain']>0 and c in b['features']
            p['candidate_audit'].append(dict(family=family,kind='drop',feature=c,previous_gain=value['gain'],eligible=eligible,
                reason='prior positive and currently present' if eligible else 'nonpositive or already removed'))
            if eligible:
                features=[x for x in b['features'] if x!=c]
                key=tuple(features)
                if key in seen:continue
                seen.add(key)
                p['drop_jobs'].append(dict(family=family,run_id=family+'__drop__'+c,kind='drop',changed=c,features=features,
                    config=b['config'],previous_run=value['run_id'],previous_gain=value['gain']))
        p['addition_candidates'][family]=[]
        for value in add[family]:
            c=value['changed'];eligible=value['gain']>0 and c not in b['features']
            p['candidate_audit'].append(dict(family=family,kind='add',feature=c,previous_gain=value['gain'],eligible=eligible,
                reason='prior positive and not current winner' if eligible else 'nonpositive or already present'))
            if eligible:
                p['addition_candidates'][family].append(dict(feature=c,previous_gain=value['gain'],previous_run=value['run_id'],
                    candidate_sources=value.get('candidate_sources',[])))
    p['drop_fits']=len(p['drop_jobs'])*6
    p['planned_add_fits']=sum(len(v) for v in p['addition_candidates'].values())*6
    assert p['drop_fits']==90 and p['planned_add_fits']==384
    engine.write_json(HERE/'protocol.json',p);engine.write_json(HERE/'baselines.json',baselines);engine.write_json(HERE/'high_baselines.json',high)
    paths=[Path(__file__),HERE/'protocol.json',HERE/'baselines.json',HERE/'high_baselines.json',
        PRIOR/'run_fast_selection.py',PRIOR/'protocol.json',PRIOR/'manifest.json',PRIOR/'qa/completion.json',
        PRIOR/'drop_results.json',PRIOR/'add_results.json',PRIOR/'selected_models.json',PRIOR/'confirmation_results.json',PRIOR/'timings.csv',
        HERE.parent/'block_lightweight/run_lightweight.py',HERE.parent/'block_feature_selection/run_block_selection.py',
        ROOT/'models/capacity_comparison/model_io.py',ROOT/'models/core_baseline/run_core.py']
    paths += [HERE.parent/'block_feature_selection/columns'/f'{k}.npy' for k in ['ID','y','fold']]
    paths += [Path(v['path']) for v in p['columns'].values()]
    for value in list(baselines.values())+list(high.values()):
        for k in range(6):
            folder=PRIOR/'runs'/value['source_run']/f'block{k}'
            paths += [folder/n for n in ['result.json','scores.npz','schema.json','native_parameters.json']]
    prior_hashes=engine.read(PRIOR/'manifest.json')['hashes']
    for path in paths:
        key=path.relative_to(ROOT).as_posix()
        if key in prior_hashes:assert engine.sha256(path)==prior_hashes[key]
    engine.write_json(HERE/'manifest.json',dict(created_utc=engine.stamp(),hashes={x.relative_to(ROOT).as_posix():engine.sha256(x) for x in paths}))
    counts={f:dict(drop=sum(j['family']==f for j in p['drop_jobs']),add=len(p['addition_candidates'][f])) for f in baselines}
    engine.write_json(HERE/'qa/preflight.json',dict(all_passed=True,rows=1402996,blocks=6,baseline_scores={f:b['metrics']['utility'] for f,b in baselines.items()},
        counts=counts,planned_core_configurations=79,planned_core_fits=474,reused_fast_and_high_baseline_fits=24,
        checks='Exact prior selected40/high-confirmation OOF ID,label,threshold,utility reconstruction; unchanged params/frozen candidate provenance; strict positive previous integer gain; present/absent filtering.'))
    times=pd.read_csv(PRIOR/'timings.csv');times=times.loc[times.phase!='high_confirmation']
    mean=times.groupby('family').training_seconds.mean().to_dict()
    ideal=sum((v['drop']+v['add'])*mean[f] for f,v in counts.items())/3600
    engine.write_json(HERE/'runtime_estimate.json',dict(previous_campaign_mean_fit_seconds=mean,ideal_purefit_hours=ideal,
        practical_core_hours=[4.5,6],confirmation_extra_minutes=[15,30],counts=counts,
        caveat='Mean from previous full campaign6fold concurrency; different current feature mixtures/load may change duration.'))
    (HERE/'README.md').write_text('''# 仅上一轮正增益非赢家：条件第二步筛选

当前最佳40项作为新基线：CB477600（depth7/600），XGB492855（depth5/1000），六块OOF/参数/缓存不变。只根据上一轮已完成的pooled整数score增益>0筛候选，不偷加显著性或topK门槛，不回测负/零增益项。删除候选还必须目前在模型中，添加候选必须尚未保留。

冻结候选：CB1删+39加；XGB14删+25加；79配置474折，比前轮185配置1110核心拟合减少约57%。其中添加正增益较多，所以并非只剩几个变量。先独立测试15单删（90折），锁定原始或最佳实际单删；再对锁定模型测试64独立单加（384折）。本轮若都入选，最终可累计至两次删除+两次添加，但不机械合并多个单项结果，不做笛卡尔积或额外联合测试。

6进程×4线程，逐配置6折，父进程顺序预建输出目录/写入探测。复用24个现有轻量与高分基线折，原缓存不复制；每成功折保存概率/schema/native参数hash/纯fit和predict等计时，可恢复不重训。分数/时长按两阶段完成后汇总，不频繁查看中间score。

最终特征确有变化的候选各最多再6折高分参数复核，最多12追加拟合；参考的是上一轮相同高分配置的最佳40项（CB477280/XGB493025），不能拿原更旧40项混比。估核心4.5–6小时、复核另15–30分钟，详见runtime_estimate.json。

OOF同时用于变量/阈值选择、旧块用未来标签；本地增益不是独立未来或网站提分。无official test/新预测/提交查分/push/封存/额外HPO。更旧depth10实验继续保留暂停记录。全部阶段完成以qa/completion.json为准。
''',encoding='utf-8')
    engine.update('prepared; positive-candidate preflight passed',planned_drop_fits=90,planned_add_fits=384)


def lock_additions(drops):
    p=engine.read(HERE/'protocol.json');baselines=engine.read(HERE/'baselines.json')
    selected={};jobs=[];audit=[]
    for family,b in baselines.items():
        selected[family]=sorted([b]+drops[family],key=lambda r:(-r['metrics']['utility'],len(r['features']),r['run_id']))[0]
        seen=set()
        for candidate in p['addition_candidates'][family]:
            c=candidate['feature'];features=selected[family]['features']+[c]
            if c in selected[family]['features']:
                audit.append(dict(family=family,feature=c,reason='already present'));continue
            if tuple(features) in seen:continue
            seen.add(tuple(features))
            jobs.append(dict(family=family,run_id=family+'__add__'+c,kind='add',changed=c,features=features,
                config=p['models'][family]['config'],candidate_sources=candidate['candidate_sources'],
                previous_run=candidate['previous_run'],previous_gain=candidate['previous_gain']))
    lock=dict(selected=selected,jobs=jobs,candidate_audit=audit,total_fits=len(jobs)*6,
        drop_results_sha256=engine.sha256(HERE/'drop_results.json'),drop_qa_sha256=engine.sha256(HERE/'qa/drop.json'),protocol_sha256=engine.sha256(HERE/'protocol.json'))
    path=HERE/'addition_lock.json'
    if path.exists():assert engine.read(path)==lock
    else:engine.write_json(path,lock)
    return lock


def finish_core(lock,additions):
    baselines=engine.read(HERE/'baselines.json');winners={}
    lines=['# 上一轮正增益变量：条件第二步结果','','主指标为pooled六块OOF score，各阶段独立基线比较；不机械合并收益，不宣称独立验证或网站分数。','',
        '|模型|阶段|输入数|score|相对阶段基线|变化|','|---|---|---:|---:|---:|---|']
    for f,b in baselines.items():
        d=lock['selected'][f]
        w=sorted([d]+additions[f],key=lambda r:(-r['metrics']['utility'],len(r['features']),r['run_id']))[0];winners[f]=w
        for stage,value,gain in [('本轮原基线',b,0),('条件单删',d,d['metrics']['utility']-b['metrics']['utility']),('条件单加',w,w['metrics']['utility']-d['metrics']['utility'])]:
            lines.append(f"|{f}|{stage}|{len(value['features'])}|{value['metrics']['utility']}|{gain:+}|{value['changed']}|")
    engine.write_json(HERE/'selected_models.json',dict(models=winners,selection='Best actually tested conditional drop then add, original baseline included; no merged single effects.',no_public_score=True))
    for phase in ['drop','add']:
        lines += ['',f'## {phase}全部分支','','|模型|变量|score增益|提分块数|六块增益/万笔|','|---|---|---:|---:|---|']
        for f,values in engine.read(HERE/f'{phase}_results.json').items():
            for v in values:
                gains=', '.join(f'{x:+.2f}' for x in v['block_gains_per_10000'])
                lines.append(f"|{f}|{v['changed']}|{v['gain']:+}|{v['positive_blocks']}/6|{gains}|")
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    lock=HERE/'pipeline.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        prepare();campaign.initialize();engine.verify_sources();p=engine.read(HERE/'protocol.json')
        campaign.train(p['drop_jobs'],'previous-positive conditional drop training')
        drops=engine.summarize_jobs(p['drop_jobs'],engine.read(HERE/'baselines.json'),'drop')
        engine.verify_sources();add=lock_additions(drops)
        print('DROP_QA_COMPLETE; POSITIVE_ADDITIONS_LOCKED',len(add['jobs']),add['total_fits'],flush=True)
        campaign.train(add['jobs'],'previous-positive conditional add training')
        additions=engine.summarize_jobs(add['jobs'],add['selected'],'add');finish_core(add,additions)
        confirm=campaign.confirmation_jobs();campaign.train(confirm,'higher-score positive-followup confirmation')
        checked=engine.summarize_jobs(confirm,engine.read(HERE/'high_baselines.json'),'confirmation')
        campaign.finalize_timings(p['drop_jobs']+add['jobs']+confirm)
        with (HERE/'FINDINGS.md').open('a',encoding='utf-8') as handle:
            handle.write('\n\n## 高分参数相对上一轮最佳40项复核\n')
            for f,values in checked.items():
                if not values:handle.write(f'\n- {f}: 输入未变化，无新增复核。\n')
                for v in values:handle.write(f"\n- {f}: score={v['metrics']['utility']}，相对同参数上一轮最佳40项{v['gain']:+}，{v['positive_blocks']}/6块提高。\n")
        engine.verify_sources()
        total=len(p['drop_jobs'])*6+add['total_fits']+len(confirm)*6
        engine.write_json(HERE/'qa/completion.json',dict(all_passed=True,drop_fits=len(p['drop_jobs'])*6,add_fits=add['total_fits'],
            confirmation_fits=len(confirm)*6,total_new_fits=total,no_test_access=True,source_manifest_sha256=engine.sha256(HERE/'manifest.json'),
            timings_sha256=engine.sha256(HERE/'timings.csv')))
        engine.update('complete; all stages and timing QA passed',total_new_fits=total)
        context=engine.read(HERE/'execution_context.json') if (HERE/'execution_context.json').exists() else {}
        context.update(status='complete; QA passed',completed_utc=engine.stamp(),total_new_fits=total);engine.write_json(HERE/'execution_context.json',context)
        note='\n\n## Previous-positive conditional followup complete\n\nmodels/block_positive_followup/完成条件第二步单删/单加及条件高分复核，最终QA见qa/completion.json。FINDINGS.md/selected_models.json/confirmation_results.json与timings.csv记录结果；只测上一轮正增益非赢家，无负/零候选、机械合并或新test/提交/push。\n'
        for path in [ROOT/'AGENTS.md',ROOT/'docs/PROGRESS.md']:
            with path.open('a',encoding='utf-8') as handle:handle.write(note)
        print('CAMPAIGN_ALL_COMPLETE',flush=True)
    except Exception:
        engine.write_json(HERE/'failure.json',dict(time_utc=engine.stamp(),traceback=traceback.format_exc(),successful_folds_preserved=True))
        engine.update('failed; successful folds preserved; see failure.json');raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
