"""Post-training QA repair only: preserve frozen runner and completed fits.
The original uses u/n*10000, while QA used u*10000/n.
Absolute tolerance1e-9 score/10000 handles float operation order only.
Integer utility, confusion counts, thresholds and parameters remain exact.
"""
from run_search import *

def verify_and_finalize():
    p=read(HERE/'protocol.json');results=read(HERE/'development_results.json');lock=read(HERE/'selection_lock.json')['selections']
    data=pd.read_pickle(engine.BASE);folds_checked=0;rows_checked=0
    for j in p['jobs']:
        family=j['family'];b=p['baseline_models'][family];folder=HERE/'runs'/j['run_id'];r=read(folder/'result.json')
        assert r['features']==b['features'] and r['config']==j['config']
        before=read(ROOT/b['source_folder']/'result.json')
        for f,record,base in zip(p['folds'],r['folds'],before['folds']):
            assert record['parameters']==parameters(p,family,j['config']) and record['fit_n']==base['fit_n']
            a=np.load(folder/(f['name']+'_scores.npz'))
            cal=data.loc[data.timestamp.ge(f['fit_end'])&data.timestamp.lt(f['threshold_end'])]
            dev=data.loc[data.timestamp.ge(f['dev_start'])&data.timestamp.lt(f['dev_end'])]
            assert np.array_equal(cal.ID,a['cal_id']) and np.array_equal(dev.ID,a['dev_id'])
            assert np.isfinite(a['cal']).all() and np.isfinite(a['dev']).all()
            dec=select_threshold(cal.is_fraud,a['cal']);assert dec==record['threshold_decision']
            y=dev.is_fraud.to_numpy();pred=a['dev']>=dec['threshold'];m=record['development_metrics']
            tp=int(((y==1)&pred).sum());fp=int(((y==0)&pred).sum());fn=int(((y==1)&~pred).sum())
            assert (tp,fp,fn)==(m['TP'],m['FP'],m['FN']) and m['utility']==50*tp-100*fn-5*fp
            assert np.isclose(m['utility_per_10000'],m['utility']*10000/len(dev),rtol=0,atol=1e-9)
            folds_checked+=1;rows_checked+=len(cal)+len(dev)
    assert folds_checked==120
    june=data.loc[data.timestamp.ge('2025-06-01')&data.timestamp.lt('2025-07-01')]
    registry={k:p[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    registry.update(models={},native_weights_saved=False,selection_basis=p['primary'],limitations=p['limitations'])
    text='# 固定40/40输入的容量搜索\n\n42组网格配置（2组复用基线），新增120次拟合；6进程，每模型4线程。等窗口平均score/万笔为主，汇总总分为辅。未启用类别加权。\n'
    flat=[]
    for family,out in results.items():
        text+=f'\n## {family}\n\n|配置|参数|平均/万笔|增量/万笔|总分增量|提分窗|\n|---|---|---:|---:|---:|---:|\n'
        for r in out['ranked']:
            if r['run_id'] in {'baseline',lock[family]['mean_winner'],lock[family]['pooled_winner']}:
                folder=ROOT/r['source_folder'];native=read(folder/'result.json');a=np.load(folder/'June_scores.npz')
                assert np.array_equal(june.ID,a['ID'])
                r['june_diagnostic']=evaluate(june.is_fraud,a['score'],native['folds'][-1]['threshold_decision']['threshold'])
            text+=f'|{r["run_id"]}|{json.dumps(r["config"])}|{r["mean"]:.2f}|{r["mean_gain"]:+.2f}|{r["total_gain"]:+}|{r["wins"]}/3|\n'
            flat.append(dict(family=family,run_id=r['run_id'],**{k:r[k] for k in ['mean','mean_gain','total','total_gain','wins']},**{f'D{i+1}_gain':v for i,v in enumerate(r['window_gains'])}))
        best=out['ranked'][0];registry['models'][family]={k:best[k] for k in ['features','config','source_folder','run_id','mean','mean_gain']}
        text+=f'\n均值候选：{lock[family]["mean_winner"]}；总分候选：{lock[family]["pooled_winner"]}。逐窗增量及六月复用诊断见results.json，不据六月重选。\n'
    text+='\n这些是反复使用的本地开发窗口，不是独立验证。未读取官方test、未生成或提交预测、未保存原生权重、未push。固定源码/参数/schema/紧凑概率保留用于审计；不能仅因输入增加就断言需要更复杂模型。\n'
    write_json(HERE/'qa/verification.json',dict(all_passed=True,folds_checked=folds_checked,prediction_rows_checked=rows_checked,checks='Frozen hashes, fixed ordered features, exact declared hyperparameters, fit row counts, score IDs, calibration thresholds, confusion counts and utility.'))
    write_json(HERE/'results.json',results);write_json(HERE/'selected_models.json',registry)
    pd.DataFrame(flat).to_csv(HERE/'search_scores.csv',index=False,encoding='utf-8-sig')
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8')
    progress('complete; QA passed')
    write_json(HERE/'execution_context.json',dict(status='complete; QA passed',workers=6,total_fits=120))

if __name__=='__main__':
    check()
    p=read(HERE/'protocol.json');deltas=[]
    for job in p['jobs']:
        for record in read(HERE/'runs'/job['run_id']/'result.json')['folds']:
            m=record['development_metrics']
            deltas.append(abs(m['utility_per_10000']-m['utility']*10000/m['n']))
    assert len(deltas)==120 and max(deltas)<=1e-9
    write_json(HERE/'qa/float_precision_audit.json',dict(all_passed=True,folds=120,maximum_absolute_difference=max(deltas),absolute_tolerance=1e-9,nonexact_folds=sum(d!=0 for d in deltas),reason='Equivalent float operation order u/n*10000 versus u*10000/n',original_runner_preserved=True,original_runner_sha256=sha256(HERE/'run_search.py'),finalizer_sha256=sha256(HERE/'finalize_results.py'),new_fits=0))
    verify_and_finalize();check();print('ALL_COMPLETE_QA_REPAIRED_NO_RETRAIN',flush=True)
