"""Literal teammate replay, reciprocal validation comparison, detailed metrics.
22 new fits:7 literal +3 teammate forward +12 our models on teammate blocks.
No tuning, no uploads; reuse six existing own forward fits and full-label scores.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,copy,hashlib,json,os,platform,shutil,subprocess,sys,time
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'core_baseline'))
sys.path.insert(0,str(HERE.parent/'capacity_comparison'))
from run_core import write_json,sha256,select_threshold,evaluate,check_cost_logic
from model_io import make_model,schema_for,transform,predict,parameters
DATA=None

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def prepare():
    for n in ['source','runs','qa']:(HERE/n).mkdir(parents=True,exist_ok=True)
    if (HERE/'protocol.json').exists():return
    src=HERE/'source/fraud_detection_final.ipynb'
    raw=src.read_bytes();blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    assert blob=='dfa5b7e27e637c13fbdb6404ffba0d0f5499795e'
    old=read(ROOT/'reviews/ziang_b7861562/source/fraud_detection_final.ipynb')
    assert [c['source'] for c in read(src)['cells']]==[c['source'] for c in old['cells']]
    current=read(HERE.parent/'context_retuning/selected_models.json')
    p={k:current[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    p.update(models=current['models'],workers=6,teammate=dict(branch='ziang',reviewed_commit='b7861562d167e752a25d7728740ce6c1a4bdbc7a',notebook_git_blob=blob,live_branch_notebook_blob_verified_equal=True,
        original=dict(seed=42,iterations=800,learning_rate=.05,depth=8,thread_count=-1,allow_writing_files=False,verbose=0),features=50),
        scope='Literal all-code-cell notebook replay7fits; teammate original feature/model pipeline under our forward fit/cal/dev3fits; our fixedCB40/XGB40 under teammate identical6blockCV12fits.22 new fits. Existing six own forward models/probabilities reused.',
        no_algorithm_change='Original notebook cells/data/features/model/histories/OOF/threshold/final fit preserved. Hardlink path adaptation and post-cell recording only. Separate reciprocal variants explicitly labeled.',
        block_comparison='Same full labeled rows, same six3month blocks, same original pooled threshold selection algorithm for all three models. Also audit tied-score actual utility. Native hyperparameters/features/encoding retained per model.',
        forward_comparison='Same fit/cal/dev row IDs and exact tie-aware prior-calibration threshold for all three. Teammate50 feature semantics remain original, not silently corrected.',
        metrics='Official score,score/10000,TP/FP/FN/TN,precision,recall,F1,FPR,AP(PR-AUC),ROC-AUC,logloss,Brier and flag rate; threshold-dependent and probability metrics distinguished.',
        test='Exact original replay authorized to read official test for original feature/inference only; never test labels or prediction-rate tuning. New public scores require explicit upload-and-read authorization; no upload/push.',
        constraints='No HPO,feature selection,sealing,overwriting historical sources or automatically updating current models. Native thread_count=-1 kept; literal and teammate-forward sequential; our block fits6 processes x4 threads.',
        validity='BlockCV trains future labels for earlier blocks. Pooled OOF threshold selection is not independent assessment. Forward development windows repeatedly inspected. Public/private not inferred from local metrics.',
        planned_fits=dict(literal=7,teammate_forward=3,own_block=12,total=22),jobs=[])
    for family,b in p['models'].items():
        for k in range(6):p['jobs'].append(dict(family=family,run_id=family+'__block'+str(k),fold=k,features=b['features'],config=b['config']))
    paths=[HERE/'run_comparison.py',HERE/'replay_notebook.py',HERE/'source/fraud_detection_final.ipynb',HERE.parent/'context_retuning/selected_models.json',ROOT/'fraudTrain.csv',ROOT/'fraudTest.csv',
        HERE.parent/'selected_feature_engineering/feature_cache.pkl',HERE.parent/'new_context/new_features.pkl',HERE.parent/'capacity_comparison/model_io.py',HERE.parent/'core_baseline/run_core.py']
    for b in p['models'].values():
        folder=ROOT/b['source_folder'];paths += [folder/'result.json']+list(folder.glob('D*_scores.npz'))
    write_json(HERE/'protocol.json',p);paths.append(HERE/'protocol.json')
    write_json(HERE/'manifest.json',dict(started_utc=pd.Timestamp.now(tz='UTC').isoformat(),hashes={str(x):sha256(x) for x in paths},runtime_python=platform.python_version()))

def check():
    for path,h in read(HERE/'manifest.json')['hashes'].items():assert sha256(Path(path))==h,path
    check_cost_logic()

def progress(stage):
    write_json(HERE/'progress.json',dict(stage=stage,native_complete=(HERE/'native/qa.json').exists(),
        teammate_forward_complete=len(list((HERE/'runs').glob('teammate_forward*/result.json'))),own_block_complete=len(list((HERE/'runs').glob('*__block*/result.json'))),planned_new_fits=22,updated_utc=pd.Timestamp.now(tz='UTC').isoformat()))
    print(stage,flush=True)

def teammate_forward():
    from catboost import CatBoostClassifier,Pool
    p=read(HERE/'protocol.json');contract=read(HERE/'native/feature_contract.json');d=pd.read_pickle(HERE/'native/labeled_features.pkl')
    assert sha256(HERE/'native/labeled_features.pkl')==contract['features_sha256']
    features=contract['features'];records=[]
    for f in p['folds']:
        folder=HERE/'runs'/('teammate_forward_'+f['name']);folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():records.append(read(folder/'result.json'));continue
        fit=d.loc[d.ts.lt(f['fit_end'])];cal=d.loc[d.ts.ge(f['fit_end'])&d.ts.lt(f['threshold_end'])];dev=d.loc[d.ts.ge(f['dev_start'])&d.ts.lt(f['dev_end'])]
        model=CatBoostClassifier(random_seed=42,verbose=0,thread_count=-1,allow_writing_files=False,iterations=800,learning_rate=.05,depth=8)
        tick=time.time();model.fit(Pool(fit[features],fit.is_fraud.astype(int),cat_features=contract['categorical']))
        cs=model.predict_proba(Pool(cal[features],cat_features=contract['categorical']))[:,1];ds=model.predict_proba(Pool(dev[features],cat_features=contract['categorical']))[:,1]
        choice=select_threshold(cal.is_fraud,cs);m=evaluate(dev.is_fraud,ds,choice['threshold'])
        np.savez_compressed(folder/'scores.npz',cal_ID=cal.ID.to_numpy(),cal=cs,dev_ID=dev.ID.to_numpy(),dev=ds)
        r=dict(fold=f['name'],fit_n=len(fit),calibration_n=len(cal),development_n=len(dev),features=features,parameters=model.get_params(),native_parameters=model.get_all_params(),fit_seconds=time.time()-tick,threshold_decision=choice,development_metrics=m)
        write_json(folder/'result.json',r);records.append(r);progress('teammate forward fitted '+f['name'])
        del model
    write_json(HERE/'teammate_forward.json',dict(folds=records))

def initialize():
    global DATA
    p=read(HERE/'protocol.json');base=pd.read_pickle(HERE.parent/'selected_feature_engineering/feature_cache.pkl');new=pd.read_pickle(HERE.parent/'new_context/new_features.pkl')
    assert np.array_equal(base.ID,new.ID)
    needed=list(dict.fromkeys(['ID','timestamp','is_fraud']+[c for b in p['models'].values() for c in b['features']]))
    DATA=base[[c for c in needed if c in base.columns]].copy()
    for c in needed:
        if c not in DATA.columns:DATA[c]=new[c].to_numpy()

def own_fold(j):
    p=read(HERE/'protocol.json');folder=HERE/'runs'/j['run_id'];folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists():return j['run_id']
    block=(((DATA.timestamp.dt.year-2024)*12+DATA.timestamp.dt.month-1)//3).to_numpy();va=block==j['fold'];fit=DATA.loc[~va];dev=DATA.loc[va]
    schema=schema_for(fit,j['features'],p['categorical_features']);model=make_model(p,j['family'],j['config'],j['features'])
    if j['family']=='catboost':model.set_params(verbose=False)
    tick=time.time();model.fit(transform(fit,schema,j['family']),fit.is_fraud);score=predict(model,dev,schema,j['family'])
    assert np.isfinite(score).all();np.savez_compressed(folder/'scores.npz',ID=dev.ID.to_numpy(),y=dev.is_fraud.to_numpy(),score=score)
    write_json(folder/'schema.json',schema);write_json(folder/'result.json',dict(**j,fit_n=len(fit),validation_n=len(dev),fit_seconds=time.time()-tick,parameters=parameters(p,j['family'],j['config']),score_sha256=sha256(folder/'scores.npz')))
    return j['run_id']

def our_blocks():
    p=read(HERE/'protocol.json');jobs=[j for j in p['jobs'] if not (HERE/'runs'/j['run_id']/'result.json').exists()]
    with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
        for f in as_completed([pool.submit(own_fold,j) for j in jobs]):print('COMPLETE '+f.result(),flush=True);progress('own block comparison training')

def original_threshold(y,score):
    # Execute the exact original threshold function code cell, not a rewritten approximation.
    nb=read(HERE/'source/fraud_detection_final.ipynb');ns={'np':np};exec(compile(''.join(nb['cells'][3]['source']),'original_threshold_cell','exec'),ns)
    return ns['best_threshold'](y,score)

def summarize():
    p=read(HERE/'protocol.json');d=pd.read_pickle(HERE.parent/'selected_feature_engineering/feature_cache.pkl').set_index('ID',drop=False)
    native=read(HERE/'native/qa.json');a=np.load(HERE/'native/oof_scores.npz');ids=a['ID'];y=a['y'];fold=a['fold']
    assert len(ids)==1402996 and len(np.unique(ids))==len(ids) and np.array_equal(d.loc[ids,'is_fraud'],y)
    comparisons=dict(block={},forward={},runtime_notes=native['runtime'],public_scores=dict(teammate=149210,our_catboost40=135310,our_xgboost40=133025,source='User-reported existing scores, not newly queried; teammate CSV binding unverified.'))
    own_fits_checked=0;forward_folds_checked=0
    for family in ['teammate','catboost','xgboost']:
        if family=='teammate':score=a['score']
        else:
            s=pd.Series(index=ids,dtype=float)
            for k in range(6):
                folder=HERE/'runs'/(family+'__block'+str(k));b=np.load(folder/'scores.npz');r=read(folder/'result.json');expected=ids[fold==k]
                assert np.array_equal(b['ID'],expected) and np.array_equal(b['y'],y[fold==k])
                assert r['parameters']==parameters(p,family,p['models'][family]['config'])
                assert r['fit_n']==int((fold!=k).sum()) and r['validation_n']==int((fold==k).sum()) and r['score_sha256']==sha256(folder/'scores.npz')
                s.loc[b['ID']]=b['score'];own_fits_checked+=1
            score=s.loc[ids].to_numpy();assert np.isfinite(score).all();np.savez_compressed(HERE/(family+'_block_oof.npz'),ID=ids,y=y,fold=fold,score=score)
        t,claimed=original_threshold(y,score);m=evaluate(y,score,t);safe=select_threshold(y,score)
        comparisons['block'][family]=dict(threshold=t,original_scan_claimed_utility=claimed,actual_metrics=m,tie_safe_choice=safe,
            threshold_tie_mismatch=m['utility']!=claimed,folds=[dict(fold=k,metrics=evaluate(y[fold==k],score[fold==k],t)) for k in range(6)])
        if family=='teammate':records=read(HERE/'teammate_forward.json')['folds']
        else:records=read(ROOT/p['models'][family]['source_folder']/'result.json')['folds']
        actual=[];all_y=[];all_p=[];all_decisions=[]
        for f,r in zip(p['folds'],records):
            if family=='teammate':b=np.load(HERE/'runs'/('teammate_forward_'+f['name'])/'scores.npz');cal_id,cs,dev_id,ds=b['cal_ID'],b['cal'],b['dev_ID'],b['dev']
            else:b=np.load(ROOT/p['models'][family]['source_folder']/(f['name']+'_scores.npz'));cal_id,cs,dev_id,ds=b['cal_id'],b['cal'],b['dev_id'],b['dev']
            expected_cal=d.index[d.timestamp.ge(f['fit_end'])&d.timestamp.lt(f['threshold_end'])].to_numpy();expected_dev=d.index[d.timestamp.ge(f['dev_start'])&d.timestamp.lt(f['dev_end'])].to_numpy()
            assert np.array_equal(cal_id,expected_cal) and np.array_equal(dev_id,expected_dev)
            choice=select_threshold(d.loc[cal_id,'is_fraud'],cs);assert choice==r['threshold_decision']
            yy=d.loc[dev_id,'is_fraud'].to_numpy();mm=evaluate(yy,ds,choice['threshold']);assert mm['utility']==r['development_metrics']['utility']
            actual.append(dict(fold=f['name'],fit_n=r['fit_n'],threshold_decision=choice,metrics=mm));all_y.append(yy);all_p.append(ds);all_decisions.append(ds>=choice['threshold']);forward_folds_checked+=1
        yy=np.concatenate(all_y);ss=np.concatenate(all_p);decision=np.concatenate(all_decisions)
        # Aggregate confusion metrics use each fold's own prior-calibrated threshold.
        pooled=evaluate(yy,decision.astype(float),.5)
        proba=evaluate(yy,ss,.5)
        for key in ['average_precision','roc_auc','logloss','brier_score']:pooled[key]=proba[key]
        pooled['threshold']=None
        pooled['probability_metric_note']='Probability metrics use concatenated fold probabilities; confusion/utility use each own calibration threshold.'
        comparisons['forward'][family]=dict(folds=actual,mean_score_per_10000=float(np.mean([x['metrics']['utility_per_10000'] for x in actual])),pooled=pooled)
    assert own_fits_checked==12 and forward_folds_checked==9
    qa=dict(all_passed=True,original_code_cells_unchanged=True,own_block_fits_checked=12,forward_folds_checked=9,original_replay_fits=7,new_teammate_forward_fits=3,all_new_fits=22,shared_row_ids_verified=True,no_new_public_score=True,no_upload_or_push=True)
    write_json(HERE/'comparison_results.json',comparisons);write_json(HERE/'qa/verification.json',qa)
    # Rank public and local evidence separately; never mix OOF with forward or public totals.
    text='# 当前模型与队友：实际运行对比\n\n原样执行队友Notebook全部代码单元，参数/特征/同秒语义/六折CV/阈值/全标签最终拟合未改。仅工作目录原始CSV硬链接适配及执行后记录。22次新增拟合完成QA；我们的原向前模型6折结果复用，未重训。\n\n'
    text+=f'本地环境：{json.dumps(native["runtime"])}。队友Notebook记录Python3.10.19，依赖未锁定，不能保证跨环境逐位复现。原Notebook保存OOF492410，本次原阈值实际score{native["actual_threshold_utility"]}，差值{native["utility_difference_from_saved"]:+}；原扫描声称{native["original_scan_claimed_utility"]}。\n\n'
    for name,label in [('block','同一六块OOF：全部1402996行'),('forward','同一向前验证：三组共同开发窗口')]:
        text+='## '+label+'\n\n|模型|score总分|score/万笔|precision|recall|F1|FPR|PR-AUC(AP)|ROC-AUC|logloss|TP|FP|FN|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
        for family,result in comparisons[name].items():
            m=result['actual_metrics'] if name=='block' else result['pooled']
            text+=f'|{family}|{m["utility"]}|{m["utility_per_10000"]:.2f}|{m["precision"]:.6f}|{m["recall"]:.6f}|{m["f1"]:.6f}|{m["false_positive_rate"]:.6f}|{m["average_precision"]:.6f}|{m["roc_auc"]:.6f}|{m["logloss"]:.6f}|{m["TP"]}|{m["FP"]}|{m["FN"]}|\n'
        if name=='forward':text+='\n主口径等窗口平均score/万笔：'+', '.join(f'{family}={r["mean_score_per_10000"]:.2f}' for family,r in comparisons[name].items())+'。上表score/万笔是pooled归一化，不能混用。\n'
        text+='\n'
    text+='## 解释边界\n\n六块CV较早验证块模型会见到未来月份标签，且pooled OOF阈值选取/计分使用同一组标签；该成绩不等于未来泛化。向前对照采用相同fit/cal/dev行、此前校准规则，队友特征仍保留其原始同秒/身份匹配/数值定义。它隔离验证口径差异但未把特征、参数和历史语义拆为因果贡献。我们的开发窗口反复用于选择，不是独立盲测。\n\n已知public：队友149210、CB40=135310、XGB40=133025，均来自用户；本次没有上传，不能为复现CSV赋予149210或计算官方test的FPR/recall。原生模型不封存，保留必要概率/缓存/来源/QA。详细每折阈值、Brier和metrics见comparison_results.json。\n'
    (HERE/'REPORT.md').write_text(text,encoding='utf-8')
    contract=read(HERE/'native/feature_contract.json');our=read(HERE.parent/'context_retuning/selected_models.json')
    featuretext='# 输入和训练配置\n\n队友50项：'+', '.join(contract['features'])+'。\n\n'
    for family,b in our['models'].items():featuretext+=f'我们{family}40项：'+', '.join(b['features'])+'。\n\n参数：'+json.dumps(parameters(p,family,b['config']))+'\n\n'
    featuretext+='队友原生参数见native/final_parameters.json；重要差异包括seed42/7406、depth8/10、默认boosting/bootstrap与我们Plain/has_time/SkipTest、分类category与hour/merchant、row-based同秒历史与严格排除、身份匹配是否含zip、标准差冷启动/速度最小60秒/半径常数/精度等。不能把最终差异仅归因于变量数量。\n'
    (HERE/'FEATURE_COMPARISON.md').write_text(featuretext,encoding='utf-8')
    check();progress('complete; all comparisons QA passed')
    write_json(HERE/'execution_context.json',dict(status='complete; QA passed',new_fits=22,report='models/teammate_comparison/REPORT.md'))
    print('ALL_COMPLETE',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    prepare();check()
    if args.prepare_only:print('PREPARED',flush=True);return
    progress('literal original notebook replay')
    subprocess.run([sys.executable,'-u',str(HERE/'replay_notebook.py')],check=True)
    progress('teammate original model under forward validation');teammate_forward()
    progress('our models under teammate6blockCV');our_blocks();summarize()

if __name__=='__main__':main()
