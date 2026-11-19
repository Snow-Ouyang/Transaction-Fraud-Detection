from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;ROOT=P.parents[1];OLD=ROOT/'models/teammate_exact_lofo';read=lambda x:json.loads(Path(x).read_text(encoding='utf-8'))
plan=read(OLD/'plan.json');fm=read(OLD/'feature_manifest.json');partial=read(OLD/'partial_ranking_user_pause.json');done={x['drop'] for x in partial['ranking']};features=plan['features'];numeric=[c for c in features if c not in plan['categorical']];columns={c:Path(fm['columns'][c]['path']) for c in features};expected={r['feature']:r['sha256'] for r in fm['records']}
for c,q in columns.items():assert hashlib.sha256(q.read_bytes()).hexdigest()==expected[c]
df=pd.DataFrame({c:np.load(columns[c],mmap_mode='r') for c in numeric},copy=False);corr=df.corr(method='pearson',min_periods=2);pairs=[]
for i,a in enumerate(numeric):
 for b in numeric[i+1:]:
  v=corr.loc[a,b]
  if np.isfinite(v) and abs(v)>.95:pairs.append(dict(a=a,b=b,correlation=float(v),n=int((df[a].notna()&df[b].notna()).sum()),method='pairwise Pearson'))
# eta measures association with nominal category without arbitrary integer coding.
cat=pd.Series(np.load(columns['category'],mmap_mode='r'),dtype='category');etas=[]
for c in numeric:
 tmp=pd.DataFrame({'category':cat,'value':df[c]});tmp=tmp.dropna();mean=tmp.value.mean();overall=((tmp.value-mean)**2).sum();g=tmp.groupby('category',observed=True).value.agg(['count','mean']);between=(g['count']*(g['mean']-mean)**2).sum();eta=float(np.sqrt(max(0,between/overall))) if overall>0 else np.nan
 if np.isfinite(eta) and eta>.95:etas.append(dict(a='category',b=c,eta=eta,n=len(tmp),method='categorical correlation ratio'))
repeated=[]
for c in features:
 v=np.load(columns[c],mmap_mode='r');counts=pd.Series(v).value_counts(dropna=False);n=int(counts.iloc[0]);share=n/len(v)
 if share>=.99:repeated.append(dict(feature=c,dominant_share=float(share),count=n,dominant_value=str(counts.index[0]),includes_missing=True))
flag={x for d in pairs+etas for x in [d['a'],d['b']]}|{x['feature'] for x in repeated};selected=[c for c in features if c in flag and c not in done];skipped=[c for c in features if c in flag and c in done];out=dict(all_passed=True,training_rows=len(df),correlation_rule='abs(pairwise Pearson)>0.95; categorical eta>0.95',repetition_rule='dominant value >=99 percent including missing as one value',pairs=pairs,categorical_eta=etas,repeat_candidates=repeated,flagged_in_source_order=[c for c in features if c in flag],already_tested=skipped,untested_priority=selected,completed_baseline_score=partial['baseline'],old_completed_candidates=len(done),partial_folds_preserved=partial['partially_completed'],original_features_sha256=hashlib.sha256((OLD/'feature_manifest.json').read_bytes()).hexdigest(),no_test=True);(P/'screen.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(dict(pairs=len(pairs),eta=len(etas),repeated=len(repeated),flagged=len(flag),already=len(skipped),untested=selected)),flush=True)
