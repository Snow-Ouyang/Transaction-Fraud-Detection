"""Resume-safe fixed-parameter sequential single additions after feature QA."""
from pathlib import Path
import importlib.util,json,os,traceback,hashlib
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;R=P.parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,v):
 q=Path(str(p)+'.tmp');q.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8');os.replace(q,p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
s=importlib.util.spec_from_file_location('target_fit',R/'models/xgb30_teammate_single_add/run_experiment.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.HERE=P;e=m.engine
def main():
 (P/'runs').mkdir(exist_ok=True);(P/'rounds').mkdir(exist_ok=True);qa=read(P/'qa/features.json');assert qa['all_passed'] and qa['builder_sha256']==sha(P/'prepare_features.py') and qa['source_sha256']==sha(R/'fraudTrain.csv')
 for x in qa['columns'].values():assert x['sha256']==sha(x['path'])
 src=R/'models/xgb29_behavior_campaign';baseline=read(src/'selected_model.json')['model'];orig=read(src/'protocol.json');current=read(R/'configs/current30_inputs.json');assert baseline['features']==current['features'] and baseline['pooled']['utility']==260755
 statepath=P/'state.json'; state=read(statepath) if statepath.exists() else dict(status='running',round=0,current=baseline,remaining=list(qa['columns']),accepted=[])
 fd=os.open(P/'pipeline.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  e.initialize()
  while state['status']=='running':
   n=state['round'];base=state['current']; features=base['features']; candidates=[];jobs=[]
   for i,c in enumerate(state['remaining']):
    fs=features+[c]; group=[];aliases={}
    for k in range(1,6):
     sp=dict(kind='prefix',k=k);j=dict(run_id=f'r{n:03d}_add{i:02d}__prefix{k}',candidate_id=f'add{i:02d}',removed=None,added=c,features=fs,config=baseline['config'],spec=sp,split_sha256=e.split_key(sp));group.append(j);jobs.append(j);aliases[json.dumps(sp,sort_keys=True)]=j['run_id'];(P/'runs'/j['run_id']).mkdir(exist_ok=True)
    candidates.append(dict(added=c,features=fs,jobs=group,aliases=aliases))
   reused={j['run_id']:str((src/'runs'/j['run_id']) if n==0 else (P/'runs'/j['run_id'])) for j in base['jobs']}
   protocol={k:orig[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','utility']};protocol.update(config=baseline['config'],columns={c:current['columns'][c]['source'] for c in current['features']},reused=reused);protocol['columns'].update(qa['columns']);m.P=protocol
   plan=dict(round=n,baseline_score=base['pooled']['utility'],baseline_jobs=base['jobs'],candidates=candidates,source_feature_sha256={c:qa['columns'][c]['sha256'] for c in qa['columns']});path=P/'rounds'/f'round{n:03d}_plan.json'
   if path.exists():assert read(path)==plan
   else:write(path,plan)
   old=e.validate;e.validate=m.validate
   try:
    check=e.policy_result(baseline['config'],'forward_oof',base['jobs'],base['aliases']);assert check['pooled']==base['pooled'] and check['folds']==base['folds']
    for j in jobs:
     m.fit_job(j);done=sum((P/'runs'/x['run_id']/'result.json').exists() for x in jobs);write(P/'progress.json',dict(stage=f'round {n}',completed_fits=done,total_fits=len(jobs),workers=1,threads=4));print('FIT_COMPLETE',j['run_id'],flush=True)
    rows=[]
    for c in candidates:
     out=e.policy_result(baseline['config'],'forward_oof',c['jobs'],c['aliases']);out.update(added=c['added'],features=c['features'],jobs=c['jobs'],aliases=c['aliases'],gain=out['pooled']['utility']-base['pooled']['utility']);rows.append(out)
   finally:e.validate=old
   order={c:i for i,c in enumerate(state['remaining'])};rows.sort(key=lambda x:(-x['gain'],order[x['added']]));write(P/'rounds'/f'round{n:03d}_results.json',rows);win=rows[0]
   if win['gain']>0:
    state['current']=win;state['remaining'].remove(win['added']);state['accepted'].append(dict(feature=win['added'],gain=win['gain'],score=win['pooled']['utility']));state['round']+=1
    if not state['remaining']:state['status']='complete';state['reason']='candidate_exhausted'
   else:state['status']='complete';state['reason']='no_positive_gain'
   write(statepath,state)
  write(P/'selected_model.json',dict(model=state['current'],accepted=state['accepted'],reason=state['reason'],local_development_only=True));write(P/'progress.json',dict(stage='complete; independent audit pending'));print('TRAINING_COMPLETE_AUDIT_PENDING',flush=True)
 except Exception:write(P/'failure.json',dict(traceback=traceback.format_exc(),successful_fits_preserved=True));raise
 finally:(P/'pipeline.lock').unlink(missing_ok=True)
if __name__=='__main__':main()
