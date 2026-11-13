"""End-to-end pipeline for the structural fraud model (public LB 158,465).

Usage (from repo root):
    python structural_model/pipeline.py --train fraudTrain.csv --test fraudTest.csv --out structural_model/submission.csv [--cv]

Steps
1. Load train+test, build a person key (first,last,dob,street) because test cc_num is Excel-truncated.
2. Category-window density: for each row, count same-category transactions within +-1/6/24/72h
   over train+test combined (label-free, bidirectional).
3. off = 1 if cd24 < 50 (row lies outside its category's "normal window" -> almost surely fraud).
4. Person episode features: clusters of the person's off-window rows (72h gap), distance to the nearest
   cluster, its size/duration/night share, plus person rhythm and amount-deviation features.
5. sklearn HistGradientBoostingClassifier (800 iters, lr .04, 63 leaves, min_leaf 30), threshold 0.01.
   --cv additionally runs the 6 quarterly-block leave-one-out validation (OOF score ~528,010).
Only pandas/numpy/scikit-learn are required. Runtime ~5 min (fit) / ~15 min (with --cv) on 2 cores.
"""
import argparse, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB

FEATURES = ['cd1','cd6','cd24','cd72','cdpast24','cdfut24','cdratio','pn12','pn48','pn168',
            'amt','logamt','hour','age','dist','city_pop','cat','gender_m','amt_cat_z','amt_pc_dev','amt_p_z',
            'dt_prev','dt_next','pn1h','pn24h_all','night48',
            'ep_n','ep_dur','ep_before','ep_after','ep_in','ep_amtmax','win_amt_rank','win_night_cnt','pn2h','ep_offnight']
PARAMS = dict(max_iter=800, learning_rate=0.04, max_leaf_nodes=63, min_samples_leaf=30, l2_regularization=1.0)
THRESHOLD = 0.01

def load(train_path, test_path):
    tr = pd.read_csv(train_path, dtype={'cc_num': str}); te = pd.read_csv(test_path, dtype={'cc_num': str})
    tr['src'] = 'tr'; te['src'] = 'te'; te['is_fraud'] = -1
    a = pd.concat([tr, te], ignore_index=True)
    a['ts'] = a.unix_time.astype(np.int64)   # unix_time is consistent with trans_date in train; test dates are Excel-mangled
    return a

def category_density(a):
    for c, g in a.groupby('category'):
        ts = np.sort(g.ts.values); idx = g.index.values; v = g.ts.values
        for h in [1, 6, 24, 72]:
            H = h * 3600
            a.loc[idx, f'cd{h}'] = np.searchsorted(ts, v + H, 'right') - np.searchsorted(ts, v - H, 'left') - 1
        a.loc[idx, 'cdpast24'] = np.searchsorted(ts, v, 'left') - np.searchsorted(ts, v - 86400, 'left')
        a.loc[idx, 'cdfut24'] = np.searchsorted(ts, v + 86400, 'right') - np.searchsorted(ts, v, 'right')
    return a

def person_counts(a):
    a['pid'] = a.groupby(['first', 'last', 'dob', 'street']).ngroup()
    a['off'] = (a.cd24 < 50).astype(np.int8)
    a = a.sort_values(['pid', 'ts']).reset_index(drop=True)
    for h in [12, 48, 168]:
        H = h * 3600; res = np.zeros(len(a), np.int32)
        for p, g in a.groupby('pid', sort=False):
            ts = g.ts.values
            res[g.index] = np.searchsorted(ts, ts + H, 'right') - np.searchsorted(ts, ts - H, 'left') - 1
        a[f'pn{h}'] = res
    return a

def basic_features(a):
    a['hour'] = pd.to_datetime(a.ts, unit='s').dt.hour
    a['logamt'] = np.log1p(a.amt)
    a['age'] = (pd.to_datetime(a.ts, unit='s') - pd.to_datetime(a.dob, format='mixed')).dt.days / 365.25
    a['dist'] = np.hypot(a.lat - a.merch_lat, (a.long - a.merch_long) * np.cos(np.radians(a.lat))) * 111
    a['cat'] = a.category.astype('category').cat.codes
    a['gender_m'] = (a.gender == 'M').astype(int)
    a['cdratio'] = (a.cdpast24 + 1) / (a.cdfut24 + 1)
    inw = a[a.off == 0]                     # label-free "in-window" reference rows
    cm = inw.groupby('category').logamt.agg(['median', 'std'])
    a['amt_cat_z'] = (a.logamt - a.category.map(cm['median'])) / a.category.map(cm['std'])
    a = a.join(inw.groupby(['pid', 'category']).logamt.median().rename('pc_med'), on=['pid', 'category'])
    a['amt_pc_dev'] = a.logamt - a.pc_med
    pall = inw.groupby('pid').logamt.agg(['median', 'std'])
    a['amt_p_z'] = (a.logamt - a.pid.map(pall['median'])) / a.pid.map(pall['std'])
    return a

def person_rhythm(a):
    N = len(a); cols = {k: np.full(N, np.nan) for k in ['dt_prev', 'dt_next', 'pn1h', 'pn24h_all', 'night48']}
    for p, g in a.groupby('pid', sort=False):
        idx = g.index.values; ts = g.ts.values.astype(np.int64); hr = g.hour.values
        d = np.diff(ts)
        cols['dt_prev'][idx] = np.concatenate([[1e4], d / 3600]); cols['dt_next'][idx] = np.concatenate([d / 3600, [1e4]])
        for h, key in [(1, 'pn1h'), (24, 'pn24h_all')]:
            cols[key][idx] = np.searchsorted(ts, ts + h * 3600, 'right') - np.searchsorted(ts, ts - h * 3600, 'left') - 1
        lo = np.searchsorted(ts, ts - 48 * 3600, 'left'); hi = np.searchsorted(ts, ts + 48 * 3600, 'right')
        nt = ((hr >= 22) | (hr <= 3)).astype(int); cn = np.concatenate([[0], np.cumsum(nt)])
        cols['night48'][idx] = (cn[hi] - cn[lo] - nt) / np.maximum(hi - lo - 1, 1)
    for k, v in cols.items(): a[k] = v
    return a

def episode_features(a):
    N = len(a); K = ['ep_n', 'ep_dur', 'ep_before', 'ep_after', 'ep_in', 'ep_amtmax', 'win_amt_rank', 'win_night_cnt', 'pn2h', 'ep_offnight']
    cols = {k: np.full(N, np.nan) for k in K}
    for p, g in a.groupby('pid', sort=False):
        idx = g.index.values; ts = g.ts.values.astype(np.int64); off = g.off.values == 1; la = g.logamt.values; hr = g.hour.values
        night = (hr >= 22) | (hr <= 3)
        ot = ts[off]; oa = la[off]; on = night[off]
        if len(ot) == 0: continue                      # persons with no off-window rows keep NaN episode features
        lo = np.searchsorted(ts, ts - 48 * 3600, 'left'); hi = np.searchsorted(ts, ts + 48 * 3600, 'right')
        r = np.empty(len(ts))
        for i in range(len(ts)): r[i] = (la[lo[i]:hi[i]] < la[i]).mean() if hi[i] > lo[i] else .5
        cols['win_amt_rank'][idx] = r
        cn = np.concatenate([[0], np.cumsum(night & ~off)]); cols['win_night_cnt'][idx] = cn[hi] - cn[lo]
        cols['pn2h'][idx] = np.searchsorted(ts, ts + 2 * 3600, 'right') - np.searchsorted(ts, ts - 2 * 3600, 'left') - 1
        eid = np.cumsum(np.concatenate([[True], np.diff(ot) > 72 * 3600])) - 1     # episodes: off-window clusters, 72h gap
        st = pd.Series(ot).groupby(eid).min().values; en = pd.Series(ot).groupby(eid).max().values
        nn = np.bincount(eid); am = pd.Series(oa).groupby(eid).max().values; ngt = np.bincount(eid, weights=on) / nn
        d = np.where(ts[:, None] < st[None, :], st[None, :] - ts[:, None], np.where(ts[:, None] > en[None, :], ts[:, None] - en[None, :], 0))
        k = d.argmin(1)
        cols['ep_n'][idx] = nn[k]; cols['ep_dur'][idx] = (en[k] - st[k]) / 3600
        cols['ep_before'][idx] = (st[k] - ts) / 3600; cols['ep_after'][idx] = (ts - en[k]) / 3600
        cols['ep_in'][idx] = d[np.arange(len(ts)), k] / 3600
        cols['ep_amtmax'][idx] = am[k]; cols['ep_offnight'][idx] = ngt[k]
    for k, v in cols.items(): a[k] = v
    return a

def score(y, flag):
    return 50 * (flag & (y == 1)).sum() - 100 * ((~flag) & (y == 1)).sum() - 5 * (flag & (y == 0)).sum()

def model(F):
    return HGB(**PARAMS, categorical_features=[F.index('cat')], random_state=0, early_stopping=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='fraudTrain.csv'); ap.add_argument('--test', default='fraudTest.csv')
    ap.add_argument('--out', default='structural_model/submission.csv'); ap.add_argument('--cv', action='store_true')
    args = ap.parse_args()
    a = load(args.train, args.test)
    a = category_density(a); a = person_counts(a); a = basic_features(a); a = person_rhythm(a); a = episode_features(a)
    t = a[a.src == 'tr']; te = a[a.src == 'te']
    X = t[FEATURES].values.astype(np.float32); y = t.is_fraud.values
    if args.cv:
        m = pd.to_datetime(t.ts, unit='s'); blk = (((m.dt.year - 2024) * 12 + m.dt.month - 1) // 3).values
        oof = np.zeros(len(t))
        for b in np.unique(blk):
            trm = blk != b; oof[~trm] = model(FEATURES).fit(X[trm], y[trm]).predict_proba(X[~trm])[:, 1]
        print('OOF score at threshold', THRESHOLD, '=', score(y, oof >= THRESHOLD), '| perfect =', 50 * y.sum())
    md = model(FEATURES).fit(X, y)
    p = md.predict_proba(te[FEATURES].values.astype(np.float32))[:, 1]
    sub = pd.DataFrame({'ID': te.ID.values, 'is_fraud': (p >= THRESHOLD).astype(int)}).sort_values('ID')
    sub.to_csv(args.out, index=False)
    print('wrote', args.out, 'rows', len(sub), 'flagged', sub.is_fraud.sum())

if __name__ == '__main__':
    main()
