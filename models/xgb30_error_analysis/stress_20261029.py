"""Post-hoc monthly/category support diagnostics using audited XGB30 OOF only."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent; ROOT=P.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load_data():
 model=json.loads((ROOT/'models/xgb30_small_retune/selected_model.json').read_text(encoding='utf8'))['model']; meta=ROOT/'models/block_feature_selection/columns'; ids=np.load(meta/'ID.npy'); y=np.load(meta/'y.npy'); fold=np.load(meta/'fold.npy')
 raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','unix_time','category','is_fraud']).set_index('ID');assert raw.index.is_unique and set(ids)==set(raw.index);raw=raw.loc[ids];np.testing.assert_array_equal(raw.is_fraud.to_numpy(),y)
 selected=fold>=3; d=raw.loc[selected].copy();d['y']=y[selected];d['month']=pd.to_datetime(d.unix_time,unit='s').dt.strftime('%Y-%m');d['group']=''
 for f in model['folds']:
  k=f['outer_block'];job=next(j for j in model['jobs'] if j['spec']==dict(kind='prefix',k=k)); folder=ROOT/'models/xgb29_behavior_campaign/runs'/job['run_id']; result=json.loads((folder/'result.json').read_text(encoding='utf8')); path=folder/'scores.npz';assert sha(path)==result['score_sha256']; scores=np.load(path);np.testing.assert_array_equal(scores['ID'],ids[fold==k]); label=y[fold==k]; pred=scores['score']>=f['threshold_choice']['threshold']; d.loc[fold[selected]==k,'group']=np.select([(label==1)&pred,(label==0)&(~pred),(label==0)&pred],['TP','TN','FP'],default='FN')
 return d
def stats(g):
 c=g.group.value_counts();tp=int(c.get('TP',0));tn=int(c.get('TN',0));fp=int(c.get('FP',0));fn=int(c.get('FN',0))
 return dict(n=len(g),normal=tn+fp,fraud=tp+fn,TP=tp,TN=tn,FP=fp,FN=fn,score=50*tp-100*fn-5*fp)
def main():
 d=load_data(); rows=[]
 for (month,cat),g in d.groupby(['month','category'],observed=True,sort=True):
  rows.append(dict(month=month,category=cat,**stats(g)))
 table=pd.DataFrame(rows); table.to_csv(P/'stress_month_category_20261029.csv',index=False)
 # Descriptive only: status is determined by labels across the entire outer sample.
 counts=d.groupby('category',observed=True).y.agg(['count','sum']); pure=set(counts.index[(counts['sum']==counts['count'])]); d['support_group']=d.category.map(lambda x:'fraud_only_outer_sample' if x in pure else 'mixed_or_normal_only_outer_sample')
 groups=[dict(month=m,support_group=s,**stats(g)) for (m,s),g in d.groupby(['month','support_group'],observed=True,sort=True)]
 totals=[dict(support_group=s,**stats(g)) for s,g in d.groupby('support_group',observed=True,sort=True)]
 assert sum(x['score'] for x in totals)==260755 and sum(x['n'] for x in totals)==720005
 out=dict(all_passed=True,scope='retrospective descriptive grouping using observed outer labels; not a pre-available model feature or independent validation',fraud_only_categories=sorted(pure),groups=groups,totals=totals,monthly_category_csv='stress_month_category_20261029.csv')
 (P/'stress_20261029.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps(totals,ensure_ascii=False))
if __name__=='__main__':main()
