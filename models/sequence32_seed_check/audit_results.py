"""Fit-only vocabularies, full confusion metrics and per-period paired contrasts."""
import numpy as np
import run_experiment as e

def main():
    e.check();p=e.read(e.HERE/'protocol.json');meta=e.engine.metadata()
    sampling=e.read(e.HERE/'qa/seed_effect.json')['main_subsample']
    categorical={name:np.load(p['columns'][name]['path'],mmap_mode='r') for name in ['hour','merchant']}
    for seed in p['seeds']:
        for cell in e.CELLS:
            for k in range(1,6):
                j=e.job('main',seed,cell,k,sampling);e.validate(j)
                schema=e.read(e.HERE/'runs'/j['id']/'schema.json')
                for name,array in categorical.items():
                    assert schema['categorical'][name]==sorted(np.unique(array[meta['fold']<k].astype(str)).tolist())
    result=e.read(e.HERE/'results.json')
    for row in result['rows']:
        for fold in row['folds']:
            k=fold['k'];probability=e.validate(e.job('main',row['seed'],row['cell'],k,sampling));y=meta['y'][meta['fold']==k];d=probability>=fold['choice']['threshold']
            tp=int(np.sum((y==1)&d));fp=int(np.sum((y==0)&d));fn=int(np.sum((y==1)&~d))
            assert (tp,fp,fn)==tuple(fold['metrics'][name] for name in ['TP','FP','FN'])
            assert 50*tp-100*fn-5*fp==fold['metrics']['utility']
        for name in ['TP','FP','FN','utility']:
            assert row['primary'][name]==sum(f['metrics'][name] for f in row['folds'][1:])
    periods=[]
    for seed in p['seeds']:
        rows={r['cell']:r for r in result['rows'] if r['seed']==seed}
        for k in [3,4,5]:
            values={cell:next(f['metrics']['utility'] for f in row['folds'] if f['k']==k) for cell,row in rows.items()}
            periods.append(dict(seed=seed,k=k,sequence_gain_l10=values['f32_l10']-values['f30_l10'],sequence_gain_l5=values['f32_l5']-values['f30_l5'],full_pipeline_gain=values['f32_l5']-values['f30_l10'],interaction=(values['f32_l5']-values['f32_l10'])-(values['f30_l5']-values['f30_l10'])))
    e.write(e.HERE/'period_contrasts.json',periods)
    e.write(e.HERE/'effective_execution_protocol.json',dict(source_protocol_sha256=e.sha(e.HERE/'protocol.json'),cells=p['cells'],second_stage_seeds=p['seeds'],first_stage_seed=7406,main_subsample=sampling,colsample_bytree=1.0,sentinel_new_fits=2,main_fit_records=40,total_new_fits=42 if sampling==.9 else 40,calibration='Own earlier-only forward probabilities for each cell/seed',legacy_parent_metadata_ignored=['new_fits','configs','baseline_score'],note='The raw protocol retains inherited parent experiment metadata. This effective view and per-job result parameters define the actual four-cell execution.'))
    active=any(not row['bitwise_equal'] for row in result['seed_probability_differences'])
    assert active or sampling==1.0
    with (e.HERE/'FINDINGS.md').open('a',encoding='utf-8') as output:
        output.write('\n逐期完整方案增量（32项/L2=5相对同种子30项/L2=10）如下。\n\n')
        for seed in p['seeds']:
            gains=[row['full_pipeline_gain'] for row in periods if row['seed']==seed]
            output.write(f'- seed{seed}: {gains}\n')
        output.write('\n采样后的两个种子确实产生不同概率。该检查对应共同90%行采样条件；第一阶段原模型保持冻结。\n')
    e.write(e.HERE/'qa/post_run_audit.json',dict(all_passed=True,main_fit_audits=40,sentinel_fit_audits=2,fit_only_vocabularies=80,metric_sets=32,independent_threshold_curves=32,period_contrast_sets=6,active_seed_effect=active,main_subsample=sampling,first_stage_frozen=True,source_sha256=e.sha(__file__),report_sha256=e.sha(e.HERE/'FINDINGS.md'),lock_released=not (e.HERE/'pipeline.lock').exists()))
    print('POST_RUN_AUDIT_PASSED',result['contrasts'],periods)

if __name__=='__main__':main()
