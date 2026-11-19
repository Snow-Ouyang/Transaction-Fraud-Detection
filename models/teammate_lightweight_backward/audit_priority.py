from pathlib import Path
import json,hashlib,importlib.util,sys
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;ROOT=P.parents[1];S=ROOT/'models/teammate_lofo_priority';OLD=ROOT/'models/teammate_exact_lofo';read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
sys.path.insert(0,str(S));import run_priority as m
m.initialize();out=read(S/'results.json');screen=read(S/'screen.json');partial=read(OLD/'partial_ranking_user_pause.json');assert not (S/'pipeline.lock').exists() and read(S/'qa_completion.json')['all_passed'];assert read(S/'thread_compatibility.json')['bitwise_equal'];assert len(out['combined_tested_ranking'])==len(partial['ranking'])+len(screen['untested_priority']) and set(x['drop'] for x in out['new_priority'])==set(screen['untested_priority']);nb=read(ROOT/m.D['plan']['source_notebook']);ns={'np':np};exec(''.join(nb['cells'][3]['source']),ns)
for row in out['new_priority']:
 prob=np.empty(len(m.D['ids']))
 for k in range(6):prob[m.D['fold']==k]=m.validate(row['drop'],k,m.folder_for(row['drop'],k))
 threshold,scan=ns['best_threshold'](m.D['y'],prob);pred=prob>=threshold;score=ns['utility'](m.D['y'],pred);assert threshold==row['threshold'] and score==row['score'] and scan==row['scan_score']
for row in partial['ranking']:
 prob=np.empty(len(m.D['ids']));index=m.D['plan']['features'].index(row['drop'])+1
 for k in range(6):prob[m.D['fold']==k]=m.validate(row['drop'],k,OLD/'runs'/f'candidate{index:02d}_fold{k}')
 threshold,scan=ns['best_threshold'](m.D['y'],prob);score=ns['utility'](m.D['y'],prob>=threshold);assert threshold==row['threshold'] and score==row['score'] and scan==row['scan_score']
for pair in screen['pairs']:
 a=np.load(m.D['fm']['columns'][pair['a']]['path'],mmap_mode='r');b=np.load(m.D['fm']['columns'][pair['b']]['path'],mmap_mode='r');good=np.isfinite(a)&np.isfinite(b);corr=np.corrcoef(a[good],b[good])[0,1];assert np.isclose(corr,pair['correlation'],rtol=0,atol=1e-12) and abs(corr)>.95
flag={x for v in screen['pairs']+screen['categorical_eta'] for x in [v['a'],v['b']]}|{x['feature'] for x in screen['repeat_candidates']};done={x['drop'] for x in partial['ranking']};assert screen['untested_priority']==[x for x in m.D['plan']['features'] if x in flag and x not in done]
(S/'qa').mkdir(exist_ok=True);(S/'qa/post_run_audit.json').write_text(json.dumps(dict(all_passed=True,priority_candidates=len(out['new_priority']),combined_candidates=len(out['combined_tested_ranking']),original_baseline=out['baseline'],new_fold_hash_ID_native_threshold_metrics_recomputed=True,pearson_pairs_recomputed=True,thread_compatibility_exact=True,unfinished_original_experiment_not_completed=True,no_test=True),indent=2),encoding='utf-8');lines=['# 优先单删与此前单删合并排名','','原模型50项基线score '+str(out['baseline'])+'；已测试 '+str(len(out['combined_tested_ranking']))+' 项，各自独立删除。','', '|排名|变量|score变化|','|---:|---|---:|']
for i,r in enumerate(out['combined_tested_ranking'],1):lines.append(f"|{i}|{r['drop']}|{r['gain']:+}|")
lines+=['','仅筛中且此前未测的4项补测；未测变量不能判定无效。六块OOF反复用于阈值和变量选择，不是独立盲测或网站分数。'];(S/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('PRIORITY_AUDIT_PASSED',flush=True)
