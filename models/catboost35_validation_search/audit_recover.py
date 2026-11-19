from pathlib import Path
import json,hashlib
import numpy as np
import run_search as m
P=Path(__file__).resolve().parent
m.initialize();m.check();p=m.read(P/'protocol.json');lock=m.read(P/'parameter_lock.json');assert not (P/'pipeline.lock').exists();pol=m.read(P/'policy_results.json');par=m.read(P/'parameter_results.json');selected=m.read(P/'selected_model.json');assert len(pol)==5 and len(par)==6 and lock['policy']==pol[0]['policy'];n=0
for row in pol:
 r=m.policy_result(p['base_config'],row['policy'],p['policy_jobs'],p['policy_aliases']);assert r['pooled']==row['pooled'] and r['folds']==row['folds'];n+=1
for row in par:
 jobs=[j for j in lock['jobs'] if j['config']['id']==row['config']['id']];r=m.policy_result(row['config'],lock['policy'],jobs,lock['aliases'][row['config']['id']]);assert r['pooled']==row['pooled'] and r['folds']==row['folds'];assert row['gain_vs_selected_policy_baseline']==row['pooled']['utility']-lock['reference']['pooled']['utility'];n+=1
assert selected['model']['pooled']['utility']==max([x['pooled']['utility'] for x in pol[:1]+par]);assert pol[0]['policy']=='forward_oof' and pol[0]['pooled']['utility']==259850
alljobs=p['policy_jobs']+lock['jobs'];unique={j['run_id']:j for j in alljobs}
for j in unique.values():
 fit,score=m.masks(j['spec']);assert not (fit&score).any();assert m.split_key(j['spec'])==j['split_sha256'];_,r=m.validate(j);assert r['parameters'].get('class_weights') in [None,[],[1,1]]
assert len(unique)==65 and len(list((P/'runs').glob('*/result.json')))==59
out=dict(all_passed=True,source_manifest_unchanged=True,policy_count=5,parameter_count=6,unique_job_count=len(unique),new_fits=59,reused_fits=6,all_score_threshold_fold_recomputed=n,all_jobs_split_ID_probability_schema_native_parameters_verified=True,no_new_training=True,no_official_test=True,limitations='Local adaptive development, not independent holdout; inner blocked/random can use later inner history but all precede outer block.')
m.write_json(P/'qa/post_run_audit.json',out)
lines=['# CatBoost35 验证方式与参数对照','', '固定35项输入，五种校准方式在三个共同未来时期比较，再对最高流程测试6组参数。全部为重复筛选的本地开发结果。','', '|验证/校准|score|FP|FN|','|---|---:|---:|---:|']
for x in pol:
 z=x['pooled'];lines.append(f"|{x['policy']}|{z['utility']}|{z['FP']}|{z['FN']}|")
lines+=['','|参数|score|相对选中流程|逐期增益|','|---|---:|---:|---|']
for x in par:lines.append(f"|{x['config']['id']}|{x['pooled']['utility']}|{x['gain_vs_selected_policy_baseline']:+}|{x['outer_score_gains']}|")
lines+=['',f"最高已测：{selected['model']['config']['id']}，{selected['model']['policy']}，score {selected['model']['pooled']['utility']}。",'', '59个新拟合和6个复用折，经逐折数据/参数/词表/哈希及阈值指标复核。历史分块与分层随机的内层可使用相对于内层验证样本更晚的数据，但均位于对应外层之前。该结果不是新盲测或网站分数。']
(P/'FINDINGS_AUDITED.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');m.write_json(P/'qa/completion_recovered.json',dict(all_passed=True,recovery_reason='Original finish expected absent timestamps/inference in 6 externally reused records; no fits retrained.',actual_new_fits=59,actual_reused_fits=6,source_failure_preserved=True));print('INDEPENDENT_AUDIT_PASSED',flush=True)
