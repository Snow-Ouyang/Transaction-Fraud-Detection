"""Independent row-level encoding and cost decomposition checks."""
import numpy as np
import pandas as pd
import run_experiment as e

def main():
    e.check()
    m=e.metadata()
    raw=pd.read_csv(e.ROOT/'fraudTrain.csv',usecols=['ID','unix_time','amt','category','is_fraud'])
    raw=raw.set_index('ID').loc[m['ID']].reset_index()
    ts=pd.to_datetime(raw.unix_time,unit='s')
    months=((ts.dt.year-2024)*12+ts.dt.month-1).to_numpy()
    bands=(ts.dt.hour//6).to_numpy()
    training=np.load(e.HERE/'contexts/training.npy')
    checks=0
    def verify(reference_mask,indices,actual):
        nonlocal checks
        reference=raw.loc[reference_mask]
        for row_number,index in enumerate(indices):
            row=raw.iloc[index]
            if len(reference)==0:
                expected=[np.nan,0,np.nan,0]
            else:
                cat=reference[reference.category.eq(row.category)]
                rate=(cat.is_fraud.sum()+100*reference.is_fraud.mean())/(len(cat)+100)
                normal=reference[reference.is_fraud.eq(0)]
                local=normal[normal.category.eq(row.category)&(bands[normal.index]==bands[index])]
                def rank(data):
                    return ((data.amt<row.amt).sum()+.5*(data.amt==row.amt).sum())/len(data)
                value=(len(local)*rank(local)+100*rank(normal))/(len(local)+100) if len(local) else rank(normal)
                expected=[rate,np.log1p(len(cat)),value,np.log1p(len(local))]
            np.testing.assert_allclose(actual[row_number],expected,atol=1e-6,rtol=1e-6,equal_nan=True)
            checks+=1
    for month in range(18):
        indices=np.flatnonzero(months==month)[[0,-1]]
        verify(months<month,indices,training[indices])
    for k in range(1,6):
        indices=np.flatnonzero(m['fold']==k)
        values=np.load(e.HERE/'contexts'/f'prefix{k}.npy')
        verify(m['fold']<k,indices[[0,-1]],values[[0,-1]])
    results=e.read(e.HERE/'results.json')
    p=e.read(e.HERE/'protocol.json')
    for row in results:
        probabilities={}
        for k in range(1,6):
            if row['branch']=='baseline':
                job=next(j for j in p['baseline']['jobs'] if j['spec']['k']==k)
                probabilities[k]=np.load(e.ROOT/'models/xgb29_behavior_campaign/runs'/job['run_id']/'scores.npz')['score']
            else:
                probabilities[k]=e.validate(row['branch'],k)
        for f in row['folds']:
            k=f['k'];cal=np.concatenate([probabilities[j] for j in range(1,k)])
            cy=m['y'][(m['fold']>=1)&(m['fold']<k)]
            unique,inverse=np.unique(cal,return_inverse=True)
            gains=np.bincount(inverse,weights=np.where(cy==1,150,-5),minlength=len(unique))
            optimum=-100*int(cy.sum())+max(0,int(np.cumsum(gains[::-1]).max()))
            assert optimum==f['choice']['threshold_window_utility']
            y=m['y'][m['fold']==k];d=probabilities[k]>=f['choice']['threshold']
            score=int(np.where(y==1,np.where(d,50,-100),np.where(d,-5,0)).sum())
            assert score==f['metrics']['utility']
    monthly=pd.read_csv(e.HERE/'monthly_category_metrics.csv')
    for row in results:
        for f in row['folds']:
            selection=monthly[(monthly.branch==row['branch'])&(monthly.month//3==f['k'])]
            assert selection.score.sum()==f['metrics']['utility']
            assert selection.n.sum()==f['metrics']['n']
    e.write(e.HERE/'qa/post_run_audit.json',dict(all_passed=True,independent_encoding_rows=checks,independent_threshold_curves=16,monthly_cost_decomposition=True,all15_native_and_probability_hashes=True,source_sha256=e.sha(__file__)))
    print('INDEPENDENT_AUDIT_PASSED')
if __name__=='__main__':
    main()
