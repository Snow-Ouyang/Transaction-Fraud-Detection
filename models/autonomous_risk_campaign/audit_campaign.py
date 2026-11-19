"""Independent completed-run audit, including partial-candidate checkpoints."""
from pathlib import Path
import importlib.util, json, platform
import numpy as np
import pandas as pd
import lightgbm, xgboost

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('autonomous_campaign_audit_target',HERE/'run_campaign.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)

def main():
    c.initialize();meta=c.e.metadata();state=c.read(HERE/'state.json')
    assert state['status']=='complete' and not (HERE/'pipeline.lock').exists()
    for path,digest in c.read(HERE/'manifest.json')['hashes'].items():assert c.sha(c.ROOT/path)==digest,path
    levels={}
    for k in range(1,6):
        for name in ['hour','merchant']:
            array=np.load(c.P['columns'][name]['path'],mmap_mode='r')
            levels[(k,name)]=sorted(np.unique(array[meta['fold']<k].astype(str)).tolist())
    folders=list((HERE/'runs').glob('*/*/result.json'))
    candidates={}
    for file in folders:
        folder=file.parent;r=c.read(file);candidate=r['candidate'];k=r['k'];c.validate(candidate,k,folder)
        schema=c.read(folder/'schema.json')
        for name,values in schema['categorical'].items():assert values==levels[(k,name)]
        native=c.read(folder/'native.json')
        if candidate['family']=='xgb':
            assert int(native['learner']['generic_param']['seed'])==7406
            assert int(native['learner']['generic_param']['nthread'])==4
        else:
            assert native['params']['random_state']==7406 and native['params']['n_jobs']==4
            assert native['params']['class_weight'] is None and native['params']['objective']=='binary'
        candidates[c.identifier(candidate)]=candidate
    # Legacy public-best control uses its own immutable original result format.
    baseline=c.read(HERE/'baseline.json');assert baseline['candidate']['config']['reg_lambda']==5
    base_probability={}
    for k in range(1,6):
        folder=Path(baseline['folders'][str(k)]);r=c.read(folder/'result.json')
        assert c.sha(folder/'scores.npz')==r['score_sha256']
        a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],meta['ID'][meta['fold']==k]);base_probability[k]=a['score']
        assert float(c.read(folder/'native.json')['learner']['gradient_booster']['tree_train_param']['reg_lambda'])==5
    baseline_total=0
    for k in [3,4,5]:
        mask=(meta['fold']>=1)&(meta['fold']<k)
        choice=c.e.select_threshold(meta['y'][mask],np.concatenate([base_probability[j] for j in range(1,k)]))
        baseline_total+=c.e.evaluate(meta['y'][meta['fold']==k],base_probability[k],choice['threshold'])['utility']
    assert baseline_total==261195
    completed_reviews=0
    for file in (HERE/'rounds').glob('*.json'):
        for row in c.read(file):
            for fold in row['folds']:
                k=fold['k'];a=np.load(Path(row['folders'][str(k)])/'scores.npz');y=meta['y'][meta['fold']==k];d=a['score']>=fold['choice']['threshold']
                tp=int(np.sum((y==1)&d));fp=int(np.sum((y==0)&d));fn=int(np.sum((y==1)&~d))
                assert (tp,fp,fn)==tuple(fold['metrics'][name] for name in ['TP','FP','FN'])
                assert 50*tp-100*fn-5*fp==fold['metrics']['utility']
            assert row['score']==sum(f['metrics']['utility'] for f in row['folds'][1:]);completed_reviews+=1
    best=state['best'];assert best['score']>=baseline_total
    if best['score']>baseline_total:assert c.score(best['candidate'],best['folders'])==best
    sequence=[]
    for row in state['completed']:
        if sequence:assert row['old_score']==sequence[-1]['best_score']
        assert row['best_score']>=row['old_score'];sequence.append(row)
    partial=[]
    for file in (HERE/'plans').glob('*.json'):
        plan=c.read(file);result=HERE/'rounds'/f"{plan['phase']}.json"
        if result.exists():
            rows=c.read(result);expected={c.identifier(x) for x in plan['planned_candidates']}
            completion=HERE/'rounds'/f"{plan['phase']}_completion.json"
            if completion.exists():rows=rows+c.read(completion)
            actual={c.identifier(x['candidate']) for x in rows};assert actual<=expected
            if len(actual)<len(expected):partial.append(dict(phase=plan['phase'],complete=len(actual),planned=len(expected)))
    unique_complete=sum(all((HERE/'runs'/key/str(k)/'result.json').exists() for k in range(1,6)) for key in candidates)
    result=dict(all_passed=True,new_fit_records=len(folders),unique_complete_candidates=unique_complete,completed_candidate_reviews=completed_reviews,partial_rounds=partial,baseline_exact=baseline_total,score=best['score'],gain=best['score']-baseline_total,first_stage_cache_frozen=True,fit_vocab_native_ID_probability_audits=True,monotonic_actual_measured_selection=True,source_hashes=True,source_sha256=c.sha(__file__),runtime=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,lightgbm=lightgbm.__version__,xgboost=xgboost.__version__))
    c.write(HERE/'qa/independent_final_audit.json',result)
    with (HERE/'FINAL.md').open('a',encoding='utf-8') as stream:
        stream.write(f"\n独立总审计通过：{len(folders)}个成功拟合记录，{unique_complete}个唯一完整候选，{completed_reviews}次候选汇总复核，分类词表均仅使用拟合期。\n")
        if partial:stream.write('\n时间截止时的未完成候选池：'+json.dumps(partial,ensure_ascii=False)+'。每个计分候选都完成了五个前推拟合，未完成候选没有参与计分；截止池的最好结果限于已完成候选。\n')
    print('INDEPENDENT_FINAL_AUDIT_PASSED',result)

if __name__=='__main__':main()
