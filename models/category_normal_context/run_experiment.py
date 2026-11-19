"""Fixed-parameter causal category-risk / normal-amount experiment."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys, json, hashlib, time, os, importlib.util
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'models/capacity_comparison'))
sys.path.insert(0, str(ROOT/'models/core_baseline'))
from model_io import schema_for, transform, make_model, parameters
from run_core import select_threshold, evaluate

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()

def metadata():
    source = ROOT/'models/block_feature_selection/columns'
    return {name: np.load(source/f'{name}.npy', mmap_mode='r') for name in ['ID','y','fold']}

def context(reference, target):
    """Only reference labels are consumed. Target contains category/hour/amount."""
    output = np.full((len(target), 4), np.nan, dtype='float32')
    output[:, [1,3]] = 0
    if reference.empty:
        return output
    global_rate = float(reference.is_fraud.mean())
    risk = reference.groupby('category').is_fraud.agg(['sum','count'])
    rate = (risk['sum'] + 100*global_rate)/(risk['count'] + 100)
    output[:,0] = target.category.map(rate).fillna(global_rate)
    output[:,1] = np.log1p(target.category.map(risk['count']).fillna(0))
    normal = reference[reference.is_fraud.eq(0)]
    all_amounts = np.sort(normal.amt.to_numpy())
    if len(all_amounts) == 0:
        return output
    # Midrank empirical CDF, smoothed with 100 global-normal observations.
    def cdf(sorted_values, values):
        return (np.searchsorted(sorted_values, values, 'left') + np.searchsorted(sorted_values, values, 'right'))/(2*len(sorted_values))
    fallback = cdf(all_amounts, target.amt.to_numpy())
    output[:,2] = fallback
    groups = normal.groupby(['category','band']).amt
    lookups = {key: np.sort(values.to_numpy()) for key,values in groups}
    for key, indices in target.groupby(['category','band']).indices.items():
        values = lookups.get(key)
        if values is None:
            continue
        local = cdf(values, target.iloc[indices].amt.to_numpy())
        output[indices,2] = (len(values)*local + 100*fallback[indices])/(len(values)+100)
        output[indices,3] = np.log1p(len(values))
    return output

def prepare():
    HERE.mkdir(exist_ok=True)
    for name in ['runs','qa','contexts']:
        (HERE/name).mkdir(exist_ok=True)
    if (HERE/'manifest.json').exists():
        check()
        return
    meta = metadata()
    raw = pd.read_csv(ROOT/'fraudTrain.csv', usecols=['ID','unix_time','category','amt','is_fraud'])
    raw = raw.set_index('ID').loc[meta['ID']].reset_index()
    np.testing.assert_array_equal(raw.is_fraud, meta['y'])
    dates = pd.to_datetime(raw.unix_time, unit='s')
    raw['month'] = (dates.dt.year-2024)*12 + dates.dt.month-1
    raw['band'] = dates.dt.hour//6
    np.testing.assert_array_equal(raw.month.to_numpy()//3, meta['fold'])
    own = read(ROOT/'models/xgb30_small_retune/selected_model.json')['model']
    source = read(ROOT/'models/xgb30_small_retune/protocol.json')
    protocol = {key:source[key] for key in ['seed','categorical_features','xgboost_fixed','catboost_fixed','columns']}
    protocol.update(features=own['features'], config=own['config'], baseline=own,
        branches={'risk':[0,1], 'normal':[2,3], 'joint':[0,1,2,3]}, prefixes=[1,2,3,4,5],
        primary_outer=[3,4,5], earlier_outer=[2], smoothing=100, workers=5, threads=4,
        formulas=['category fraud rate shrunk to prior global rate','log1p category support','category x 6-hour-band normal amount midrank CDF shrunk to global normal CDF','log1p normal group support'],
        fit_encoding='Each training calendar month uses labels from strictly earlier months only; first month has missing rate/CDF and zero support',
        score_encoding='All target-quarter rows use reference labels strictly before the target quarter; target labels never passed to context',
        threshold='Pool earlier forward-prefix predictions for each branch independently; tie-safe official score',
        selection='Primary common-late pooled score; earlier Q3 2024 stress reported separately; no automatic extension',
        scope='15 new fits + 5 original prefix reuse; sequence-case diagnostic follows; local development only')
    write(HERE/'protocol.json', protocol)
    # Generate monthly prefix encodings once, then fixed-cutoff target encodings.
    training = np.full((len(raw),4), np.nan, dtype='float32')
    audit = []
    target_columns = ['category','band','amt']
    for month in range(18):
        mask = raw.month.eq(month).to_numpy()
        reference = raw[raw.month.lt(month)]
        target = raw.loc[mask,target_columns]
        training[mask] = context(reference, target)
        assert reference.empty or reference.unix_time.max() < raw.loc[mask,'unix_time'].min()
        audit.append(dict(month=month,reference_n=len(reference),target_n=len(target)))
    np.save(HERE/'contexts/training.npy', training)
    for k in range(1,6):
        mask = meta['fold']==k
        target = raw.loc[mask,target_columns]
        reference = raw[raw.month.lt(3*k)]
        values = context(reference, target)
        np.save(HERE/'contexts'/f'prefix{k}.npy', values)
        # Label and future-row invariance, using a deterministic target subset.
        probe = target.iloc[:100]
        np.testing.assert_array_equal(context(reference,probe), values[:100])
        assert reference.unix_time.max() < raw.loc[mask,'unix_time'].min()
    paths = [Path(__file__),HERE/'protocol.json',ROOT/'fraudTrain.csv',ROOT/'models/xgb30_small_retune/selected_model.json',ROOT/'models/xgb30_small_retune/protocol.json']
    paths += [Path(protocol['columns'][name]['path']) for name in own['features']]
    paths += list((HERE/'contexts').glob('*.npy'))
    for job in own['jobs']:
        folder = ROOT/'models/xgb29_behavior_campaign/runs'/job['run_id']
        result = read(folder/'result.json')
        assert sha(folder/'scores.npz') == result['score_sha256']
        a = np.load(folder/'scores.npz')
        np.testing.assert_array_equal(a['ID'],meta['ID'][meta['fold']==job['spec']['k']])
        paths += [folder/name for name in ['result.json','scores.npz','schema.json','native_parameters.json']]
    for branch in protocol['branches']:
        for k in range(1,6):
            (HERE/'runs'/f'{branch}_{k}').mkdir(exist_ok=True)
    raw[['ID','month','category','is_fraud']].to_pickle(HERE/'contexts/report_metadata.pkl')
    paths.append(HERE/'contexts/report_metadata.pkl')
    write(HERE/'manifest.json', {'hashes':{str(path.relative_to(ROOT)):sha(path) for path in paths}})
    write(HERE/'qa/preflight.json',dict(all_passed=True,monthly_causal_references=audit,target_labels_excluded_by_API=True,new_fits=15,reused_fits=5,prefix_and_score_time_separation=True))

def check():
    for path,digest in read(HERE/'manifest.json')['hashes'].items():
        assert sha(ROOT/path)==digest,path

def validate(branch,k):
    folder = HERE/'runs'/f'{branch}_{k}'
    result = read(folder/'result.json')
    meta = metadata()
    a = np.load(folder/'scores.npz')
    np.testing.assert_array_equal(a['ID'],meta['ID'][meta['fold']==k])
    assert result['fit_n']==int((meta['fold']<k).sum())
    for filename,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:
        assert sha(folder/filename)==result[key]
    p = read(HERE/'protocol.json')
    assert result['parameters']==parameters(p,'xgboost',p['config'])
    native = read(folder/'native.json')['learner']
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800
    tree = native['gradient_booster']['tree_train_param']
    for name in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:
        assert np.isclose(float(tree[name]),float(result['parameters'][name]),rtol=1e-6)
    assert np.isfinite(a['score']).all() and np.all((a['score']>=0)&(a['score']<=1))
    return a['score']

def fit(branch,k):
    folder = HERE/'runs'/f'{branch}_{k}'
    if (folder/'result.json').exists():
        validate(branch,k)
        return branch,k,'reused'
    p = read(HERE/'protocol.json')
    meta = metadata()
    mask = meta['fold']<k
    target_mask = meta['fold']==k
    frame = pd.DataFrame({name:np.load(p['columns'][name]['path'],mmap_mode='r') for name in p['features']},copy=False)
    train = frame.loc[mask].copy()
    target = frame.loc[target_mask].copy()
    encoded = np.load(HERE/'contexts/training.npy',mmap_mode='r')
    score_context = np.load(HERE/'contexts'/f'prefix{k}.npy')
    features = list(p['features'])
    for index in p['branches'][branch]:
        name = f'supervised_context_{index}'
        features.append(name)
        train[name] = encoded[mask,index]
        target[name] = score_context[:,index]
    schema = schema_for(train,features,p['categorical_features'])
    model = make_model(p,'xgboost',p['config'],features)
    start = time.perf_counter()
    model.fit(transform(train,schema,'xgboost'),meta['y'][mask])
    fit_seconds = time.perf_counter()-start
    probabilities = model.predict_proba(transform(target,schema,'xgboost'))[:,1].astype('float64')
    np.savez_compressed(folder/'scores.npz',ID=meta['ID'][target_mask],score=probabilities)
    write(folder/'schema.json',schema)
    write(folder/'native.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(branch=branch,k=k,fit_n=int(mask.sum()),parameters=parameters(p,'xgboost',p['config']),fit_seconds=fit_seconds,score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native.json')))
    validate(branch,k)
    return branch,k,'trained'

def summarize():
    check()
    p = read(HERE/'protocol.json')
    meta = metadata()
    report_meta = pd.read_pickle(HERE/'contexts/report_metadata.pkl')
    results = []
    monthly = []
    for branch in ['baseline',*p['branches']]:
        probabilities = {}
        for k in range(1,6):
            if branch=='baseline':
                job = next(j for j in p['baseline']['jobs'] if j['spec']['k']==k)
                probabilities[k] = np.load(ROOT/'models/xgb29_behavior_campaign/runs'/job['run_id']/'scores.npz')['score']
            else:
                probabilities[k] = validate(branch,k)
        folds = []
        for k in [2,3,4,5]:
            cal_mask = (meta['fold']>=1)&(meta['fold']<k)
            choice = select_threshold(meta['y'][cal_mask],np.concatenate([probabilities[j] for j in range(1,k)]))
            target_mask = meta['fold']==k
            metrics = evaluate(meta['y'][target_mask],probabilities[k],choice['threshold'])
            folds.append(dict(k=k,choice=choice,metrics=metrics))
            data = report_meta.loc[target_mask].copy()
            data['flag'] = probabilities[k]>=choice['threshold']
            for (month,category),group in data.groupby(['month','category']):
                y = group.is_fraud.to_numpy()
                d = group.flag.to_numpy()
                tp=int(((y==1)&d).sum());fp=int(((y==0)&d).sum());fn=int(((y==1)&~d).sum())
                monthly.append(dict(branch=branch,month=int(month),category=category,n=len(y),normal=int((y==0).sum()),fraud=int(y.sum()),TP=tp,FP=fp,FN=fn,score=50*tp-100*fn-5*fp))
        primary = {key:sum(f['metrics'][key] for f in folds if f['k']>=3) for key in ['TP','FP','FN','utility']}
        results.append(dict(branch=branch,folds=folds,primary=primary))
    assert results[0]['primary']['utility']==260755
    for row in results:
        row['gain']=row['primary']['utility']-260755
    write(HERE/'results.json',results)
    pd.DataFrame(monthly).to_csv(HERE/'monthly_category_metrics.csv',index=False)
    lines=['# 类别基准率与历史正常金额位置实验','', '|方案|共同后期score|增量|FP|FN|2024Q3压力score|','|---|---:|---:|---:|---:|---:|']
    for row in results:
        v=row['primary']
        lines.append(f"|{row['branch']}|{v['utility']}|{row['gain']:+d}|{v['FP']}|{v['FN']}|{row['folds'][0]['metrics']['utility']}|")
    lines += ['', '后期主比较为2024Q4至2025Q2。2024Q3只有2024Q2前推概率用于阈值，训练历史较短，单独报告。逐月类别分母与错误计数见monthly_category_metrics.csv。', '', '训练行编码每月更新，只用此前月份标签。目标季度编码使用季度起点以前的全部标签。收缩强度固定100，类别×6小时时段正常金额经验CDF向全局正常CDF收缩。首月风险和金额位置缺失、支持度为零。', '', '历史月份已反复用于研究，本轮结果属于开发证据。']
    (HERE/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(HERE/'qa/completion.json',dict(all_passed=True,new_fits=15,reused_fits=5,baseline_reproduced=True,source_hashes=True,native_parameters=True,ID_alignment=True))
    print('EXPERIMENT_COMPLETE',json.dumps([{k:r[k] for k in ['branch','primary','gain']} for r in results]),flush=True)

def main():
    prepare()
    lock = HERE/'pipeline.lock'
    fd = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        jobs=[(branch,k) for branch in ['risk','normal','joint'] for k in range(1,6)]
        with ProcessPoolExecutor(max_workers=5) as pool:
            for future in as_completed([pool.submit(fit,*job) for job in jobs]):
                print('FIT_COMPLETE',*future.result(),flush=True)
        summarize()
    finally:
        lock.unlink(missing_ok=True)

if __name__=='__main__':
    main()
