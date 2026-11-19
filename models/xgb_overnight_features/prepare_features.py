"""Construct/audit147 declared numeric candidates, once; no official test reads."""
from pathlib import Path
import gc,hashlib,importlib.util,json,warnings
import numpy as np
import pandas as pd
from features import FIELDS,catalog,build,literal

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def canonical(values):
    a=np.asarray(values,dtype='float32').copy();a[np.isnan(a)]=np.nan;a[a==0]=0
    return hashlib.sha256(a.tobytes()).hexdigest()

def run():
    (HERE/'qa').mkdir(exist_ok=True);(HERE/'columns').mkdir(exist_ok=True)
    if (HERE/'feature_manifest.json').exists():
        m=read(HERE/'feature_manifest.json')
        for p,h in m['hashes'].items():assert sha(ROOT/p)==h,p
        assert read(HERE/'qa/features.json')['all_passed'];return
    source=ROOT/'models/selected_feature_engineering/feature_cache.pkl'
    d=pd.read_pickle(source);raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','lat','long','merch_lat','merch_long']).set_index('ID')
    for c in raw.columns:d[c]=raw.loc[d.ID,c].to_numpy()
    d=d[FIELDS].reset_index(drop=True);del raw;gc.collect()
    ids=np.load(ROOT/'models/block_feature_selection/columns/ID.npy');np.testing.assert_array_equal(d.ID,ids)
    print('FEATURE_BUILD_START',len(d),len(catalog()),flush=True)
    # Tiny synthetic audit is checked before expensive full feature construction.
    rng=np.random.default_rng(7406);n=24
    toy=pd.DataFrame(dict(ID=np.arange(n),unix_time=np.array([0,0,1,1800,3600,10800,21600,86400,259200,604800,2592000,2592001]*2),
        customer_key=np.repeat([1,2],12),amt=rng.uniform(1,100,n),merchant=np.array(['a','b','a']*8),category=np.array(['x','x','y']*8),
        hour=np.tile(np.arange(12)%24,2),weekday=np.arange(n)%7,lat=35.,long=-85.,merch_lat=35+rng.normal(0,.2,n),merch_long=-85+rng.normal(0,.2,n)))
    toy=toy.sort_values(['unix_time','ID'],kind='stable').reset_index(drop=True);toyout=build(toy)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i in range(n):
            expected=literal(toy,i)
            for c,value in expected.items():np.testing.assert_allclose(toyout.loc[i,c],value,rtol=1e-7,atol=1e-6,equal_nan=True,err_msg=f'synthetic {i} {c}')
    rejected=False
    try:build(toy.assign(is_fraud=0))
    except AssertionError:rejected=True
    assert rejected
    out=build(d);assert len(out)==1402996 and not np.isinf(out.to_numpy()).any()
    print('FEATURE_BUILD_DONE; INDEPENDENT_QA_START',flush=True)
    tied=np.flatnonzero(d.duplicated(['customer_key','unix_time'],keep=False).to_numpy())
    spots=np.unique(np.r_[0,1,len(d)-1,rng.choice(len(d),20,replace=False),tied[:6]])
    errors={c:0. for c in out}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i in spots:
            ref=literal(d,int(i))
            for c,value in ref.items():
                observed=out.loc[i,c]
                np.testing.assert_allclose(observed,value,rtol=1e-6,atol=1e-5,equal_nan=True,err_msg=f'literal ID {int(d.ID.iloc[i])} {c}')
                if np.isfinite(value):errors[c]=max(errors[c],float(abs(observed-value)))
    # Entire current second is excluded; both synthetic and real tie points audited.
    prefix=build(d.iloc[:5000]);np.testing.assert_allclose(prefix.to_numpy(),out.iloc[:5000].to_numpy(),rtol=0,atol=0,equal_nan=True)
    print('FEATURE_QA_PASSED; EXACT_ALIAS_AUDIT_START',flush=True)
    registry=read(ROOT/'models/xgb33_conditional_drop/protocol.json')['columns'];known={}
    for c,spec in registry.items():
        if not spec.get('categorical',False):known.setdefault(canonical(np.load(spec['path'],mmap_mode='r')),c)
    kept=[];excluded=[];hashes={};specmap={s['name']:s for s in catalog()}
    for c in out:
        values=out[c].to_numpy(dtype='float32');key=canonical(values);finite=values[np.isfinite(values)]
        if len(np.unique(finite))<=1:excluded.append(dict(feature=c,reason='constant or no observed variation'));continue
        if key in known:excluded.append(dict(feature=c,reason='exact float32 alias',alias=known[key]));continue
        path=HERE/'columns'/f'{c}.npy';np.save(path,values,allow_pickle=False);known[key]=c
        kept.append(dict(**specmap[c],path=str(path),dtype='float32',categorical=False,missing_fraction=float(np.isnan(values).mean())))
        hashes[path.relative_to(ROOT).as_posix()]=sha(path)
    for path in [Path(__file__),HERE/'features.py',source,ROOT/'fraudTrain.csv',ROOT/'models/block_feature_selection/columns/ID.npy']:
        hashes[path.relative_to(ROOT).as_posix()]=sha(path)
    write(HERE/'feature_catalog.json',dict(declared=catalog(),retained=kept,excluded=excluded))
    hashes[(HERE/'feature_catalog.json').relative_to(ROOT).as_posix()]=sha(HERE/'feature_catalog.json')
    write(HERE/'qa/features.json',dict(all_passed=True,rows=len(d),declared=len(catalog()),retained=len(kept),excluded=excluded,
        independent_real_points=len(spots),real_same_second_points=len(np.intersect1d(spots,tied)),synthetic_rows=n,
        exact_future_prefix_rows=5000,label_input_rejected=rejected,float64_reference=True,max_abs_errors=errors,no_official_test=True,
        same_second='All current-second rows excluded. Previous-second summaries include whole earlier block; lastK histories use stable earlier-row order only within strictly earlier seconds.'))
    write(HERE/'feature_manifest.json',dict(hashes=hashes))
    lines=['# 特征覆盖与公式审计','','现有32项与历史所有列的公式来源：models/catboost_progression/features.py、models/behavior_context/features.py、models/selected_feature_engineering/feature_definitions.py、models/new_context/features.py；历史人口交叉见models/unused_cross。新列不恢复原始category或identity作为模型输入。','',
        '新方向为个人场景条件金额与频次、近期N笔序列、多尺度异常、商户场景金额、地理习惯。它们与旧均值/频次共享原始信息，但条件分组、参考窗口或相邻事件不同；不声称每个数值变换都带来独立信息。完全相等的float32列与旧数值列/新列去重，常数排除，高相关不直接排除。','',
        '所有历史只看严格早于当前秒的无标签事件；fit分类词表仅拟合期建立。个人hour分6小时段、weekday为0..6、weekend为weekday>=5、地理cell为0.5度网格。条件均值以5笔个人全历史一二阶矩收缩。z均为(当前金额-均值)/(标准差+1)。logratio为log1p当前金额减log1p参考均值。窗口[当前时刻-window,当前时刻)，标准差为总体标准差。','',
        '个人窗口额外公式：sum_daily_relative=窗口金额/(个人累计金额/max(历史跨度天数,1)+1)；count_rate_relative=(窗口次数+.5)/(历史日均次数*窗口天数+.5)；mean_regime=log1p窗口均值-log1p个人均值。lastK的gap_relative=当前交易间隔/(此前K笔跨度/max(K实际笔数-1,1)+1)。global rate7_vs23=log((7日次数+.5)/(前23日次数*7/23+.5))。序列前一秒金额使用该秒全笔均值/标准差。个人地理centroid为历史商户经纬度均值，dispersion=111.2*sqrt(lat_std²+(long_std*cos(mean_lat))²)。','',
        '|特征|家族|参数|','|---|---|---|']
    for s in kept:lines.append(f"|{s['name']}|{s['family']}|{json.dumps({k:v for k,v in s.items() if k not in ['name','path','dtype','categorical','missing_fraction','family']},ensure_ascii=False)}|")
    lines+=['',f'声明{len(catalog())}项，保留{len(kept)}项，排除{len(excluded)}项；逐项定义由冻结features.py及独立literal实现共同确定。字段支持稀疏/缺失是自然冷启动，不用未来补值。']
    (HERE/'FEATURE_AUDIT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('FEATURES_READY',len(kept),flush=True)

if __name__=='__main__':run()
