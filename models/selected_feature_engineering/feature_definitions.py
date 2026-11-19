"""Row-wise transformations of predictors already selected in BOTH models."""
import numpy as np
import pandas as pd

INPUTS=['amt','hour','past_mean_amt','amount_to_past_mean','amount_to_mean_7d',
        'amount_to_shrunk_category_mean','past_count','category_past_share',
        'count_1h','count_24h','gap_seconds']
GROUPS=[
    dict(id='absolute_amount_deviation',add=['amount_excess_personal','amount_excess_recent7d','amount_excess_category']),
    dict(id='activity_regime',add=['hour_activity_acceleration','gap_recent_activity_scale']),
    dict(id='category_budget',add=['category_mean_to_personal_mean','category_mean_to_recent_mean']),
    dict(id='category_support',add=['category_history_count','supported_category_amount_deviation']),
    dict(id='circular_hour',add=['hour_sin','hour_cos'])]
NEW=[name for g in GROUPS for name in g['add']]
DEFINITIONS={
    'amount_excess_personal':'amt - past_mean_amt, dollars.',
    'amount_excess_recent7d':'amt - amt/amount_to_mean_7d, dollars above past 7-day mean.',
    'amount_excess_category':'amt - amt/amount_to_shrunk_category_mean, dollars above shrunk category mean.',
    'hour_activity_acceleration':'log((count_1h+0.5)/((count_24h-count_1h)/23+0.5)); last-hour rate versus preceding 23-hour mean rate.',
    'gap_recent_activity_scale':'log1p(gap_seconds*(count_24h+0.5)/86400); gap relative to recent activity scale, not an estimated all-history cadence.',
    'category_mean_to_personal_mean':'amount_to_past_mean/amount_to_shrunk_category_mean; shrunk category mean/personal all-history mean.',
    'category_mean_to_recent_mean':'amount_to_mean_7d/amount_to_shrunk_category_mean; shrunk category mean/recent 7-day mean.',
    'category_history_count':'round(past_count*category_past_share), zero on no history.',
    'supported_category_amount_deviation':'(amount_to_shrunk_category_mean-1)*category_history_count/(category_history_count+5); support-weighted relative deviation, NaN on cold start.',
    'hour_sin':'sin(2*pi*hour/24).',
    'hour_cos':'cos(2*pi*hour/24).'}


def build(inputs):
    if set(inputs.columns)!=set(INPUTS):raise ValueError('Only the eleven declared, already-selected predictors are accepted')
    x=inputs
    h=pd.to_numeric(x.hour,errors='raise').to_numpy(float)
    if not ((h>=0)&(h<24)&(h==np.floor(h))).all():raise ValueError('Hour must be integer 0..23')
    if not ((x.count_24h>=x.count_1h)&(x.count_1h>=0)).all():raise ValueError('Invalid existing history counts')
    support=np.where(x.past_count.eq(0),0.,np.rint(x.past_count*x.category_past_share))
    result=pd.DataFrame(index=x.index)
    result['amount_excess_personal']=x.amt-x.past_mean_amt
    result['amount_excess_recent7d']=x.amt-x.amt/x.amount_to_mean_7d
    result['amount_excess_category']=x.amt-x.amt/x.amount_to_shrunk_category_mean
    result['hour_activity_acceleration']=np.log((x.count_1h+.5)/((x.count_24h-x.count_1h)/23+.5))
    result['gap_recent_activity_scale']=np.log1p(x.gap_seconds*(x.count_24h+.5)/86400)
    result['category_mean_to_personal_mean']=x.amount_to_past_mean/x.amount_to_shrunk_category_mean
    result['category_mean_to_recent_mean']=x.amount_to_mean_7d/x.amount_to_shrunk_category_mean
    result['category_history_count']=support
    result['supported_category_amount_deviation']=(x.amount_to_shrunk_category_mean-1)*support/(support+5)
    result['hour_sin']=np.sin(2*np.pi*h/24)
    result['hour_cos']=np.cos(2*np.pi*h/24)
    return result[NEW]


def audit(source,out,folder):
    """Literal past-event references, independent of the vectorized input formulas."""
    folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(7406)
    indices=set(rng.choice(len(source),size=40,replace=False).tolist())
    indices.update([0,len(source)-1])
    indices.update(np.flatnonzero(source.past_count.eq(0).to_numpy())[:4].tolist())
    indices.update(np.flatnonzero(source.duplicated(['customer_key','unix_time'],keep=False).to_numpy())[:4].tolist())
    records=[]
    for i in sorted(indices):
        r=source.iloc[i]
        past=source.loc[source.customer_key.eq(r.customer_key)&source.unix_time.lt(r.unix_time)]
        recent=past.loc[past.unix_time.ge(r.unix_time-7*86400)]
        same=past.loc[past.category.eq(r.category)]
        mu=past.amt.mean() if len(past) else np.nan
        mu7=recent.amt.mean() if len(recent) else np.nan
        muc=(same.amt.sum()+5*mu)/(len(same)+5) if len(past) else np.nan
        n1=int(past.unix_time.ge(r.unix_time-3600).sum());n24=int(past.unix_time.ge(r.unix_time-86400).sum())
        gap=r.unix_time-past.unix_time.max() if len(past) else np.nan
        hour=int((r.unix_time//3600)%24)
        expected=[r.amt-mu,r.amt-mu7,r.amt-muc,np.log((n1+.5)/((n24-n1)/23+.5)),np.log1p(gap*(n24+.5)/86400),
                  muc/mu,muc/mu7,len(same),(r.amt/muc-1)*len(same)/(len(same)+5),np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24)]
        records.append(dict(ID=int(r.ID),**{name:bool(np.isclose(out.iloc[i][name],v,rtol=1e-8,atol=1e-8,equal_nan=True)) for name,v in zip(NEW,expected)}))
    spots=pd.DataFrame(records);spots.to_csv(folder/'literal_history_spots.csv',index=False)
    mask=source.timestamp.lt('2024-10-01');prefix=build(source.loc[mask,INPUTS])
    prefix_checks={name:bool(np.allclose(prefix[name],out.loc[mask,name],rtol=0,atol=0,equal_nan=True)) for name in NEW}
    label_rejected=False
    try:build(source[INPUTS].iloc[:2].assign(is_fraud=0))
    except ValueError:label_rejected=True
    support=source.past_count*source.category_past_share
    checks=dict(exact_whitelist_and_label_rejection=label_rejected,
        independent_literal_history=bool(spots[NEW].all().all()),
        prefix_invariance=all(prefix_checks.values()),
        no_infinities=not bool(np.isinf(out.to_numpy()).any()),
        category_support_reconstructs_integer=bool(np.allclose(support.dropna(),np.rint(support.dropna()),rtol=0,atol=1e-8)),
        cold_support_zero=bool(out.loc[source.past_count.eq(0),'category_history_count'].eq(0).all()),
        cold_deviations_missing=bool(out.loc[source.past_count.eq(0),['amount_excess_personal','amount_excess_recent7d','amount_excess_category','supported_category_amount_deviation']].isna().all().all()),
        circular_unit_norm=bool(np.allclose(out.hour_sin**2+out.hour_cos**2,1.,rtol=0,atol=1e-12)))
    assert all(checks.values()),checks
    return dict(checks=checks,independent_spots=len(spots),prefix_rows=int(mask.sum()),prefix_checks=prefix_checks,
                inputs=INPUTS,new_features=NEW,fit_statistics_used=False,smoothing=dict(activity_half_count=.5,category_support_weight=5))
