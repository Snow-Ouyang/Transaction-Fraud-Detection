"""Audit new folds and inherited audited summaries, then write final report."""
from pathlib import Path
import importlib.util,json
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;R=P.parents[1]
s=importlib.util.spec_from_file_location('audit_single_depth8',P/'run_experiment.py');x=importlib.util.module_from_spec(s);s.loader.exec_module(x)
def main():
 assert not (P/'pipeline.lock').exists();x.initialize();x.check();p=x.m.P;res=x.read(P/'results.json');rows=res['rows'];assert len(rows)==44 and {r['added'] for r in rows}==set(p['all_candidates']);order={c:i for i,c in enumerate(p['all_candidates'])};assert rows==sorted(rows,key=lambda r:(-r['gain'],order[r['added']]))
 old=x.e.validate;x.e.validate=x.m.validate
 try:
  base=x.e.policy_result(p['config'],'forward_oof',p['baseline']['jobs'],p['baseline']['aliases']);assert base['pooled']==p['baseline']['pooled'] and base['folds']==p['baseline']['folds']
  for c in p['groups']:
   assert c['features']==p['features']+[c['added']];got=x.e.policy_result(p['config'],'forward_oof',c['jobs'],c['aliases']);saved=next(v for v in rows if v['added']==c['added']);assert got['pooled']==saved['pooled'] and got['folds']==saved['folds'] and saved['gain']==got['pooled']['utility']-base['pooled']['utility']
   for j in c['jobs']:
    x.m.validate(j);fit,_=x.e.masks(j['spec']);schema=x.read(P/'runs'/j['run_id']/'schema.json');assert schema['features']==c['features']
    for col,levels in schema['categorical'].items():assert levels==sorted(pd.Series(np.load(p['columns'][col]['path'],mmap_mode='r')[fit]).astype(str).unique().tolist())
  for c,h in p['historical'].items():
   saved=next(v for v in rows if v['added']==c);assert saved['pooled']==h['pooled'] and saved['folds']==h['folds'] and saved['gain']==h['gain_vs_d8'] and saved['provenance']=='prior_audited_summary'
 finally:x.e.validate=old
 x.write(P/'qa/post_run_audit.json',dict(all_passed=True,new_fits=195,historical_audited_candidates=5,historical_cleaned_nonwinner_probabilities_not_recomputed=True,retained_depth8_baseline_fits=5,threshold_metric_sets_recomputed=40,coverage_44=True,fit_only_vocab=True,native_parameters_ID_probability_hashes=True,source_hashes=True,no_test=True));
 lines=['# XGBoost30 depth8：44项独立单加结果','','共同depth8基线260140；共39项195个新拟合，另外5项复用前次已审计结果。各候选独立比较，未自动叠加。历史4项非赢家概率先前清理，本次复用审计过的汇总，未重新从这4项概率计算。','','|排名|变量|score|增量|FP|FN|三期得分|来源|','|---:|---|---:|---:|---:|---:|---|---|']
 for i,r in enumerate(rows,1):lines.append(f"|{i}|{r['added']}|{r['pooled']['utility']}|{r['gain']:+}|{r['pooled']['FP']}|{r['pooled']['FN']}|"+' / '.join(str(f['metrics']['utility']) for f in r['folds'])+f"|{r['provenance']}|")
 lines += ['',f"深度5公开冠军30项本地基线为260755；本轮首名相对该基线为{rows[0]['pooled']['utility']-260755:+}。公开150945是用户报告，尚未对本轮方案生成或提交预测。所有结果均为反复选择的本地开发证据，非独立盲测或网站分；原队友同秒早行语义与本方严格排除同秒不同。",'', '清理前审计见 `qa/post_run_audit.json`；重新完整审计需要保留或重建已清理概率。']
 (P/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf8');pd.DataFrame([dict(rank=i+1,feature=r['added'],score=r['pooled']['utility'],gain=r['gain'],FP=r['pooled']['FP'],FN=r['pooled']['FN'],provenance=r['provenance']) for i,r in enumerate(rows)]).to_csv(P/'ranking.csv',index=False);x.write(P/'selected_model.json',dict(best_single=rows[0],baseline=p['baseline'],automatic_adoption=False,local_only=True));print('POST_RUN_AUDIT_PASSED',flush=True)
if __name__=='__main__':main()
