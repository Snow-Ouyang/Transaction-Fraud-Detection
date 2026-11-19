"""Apply previously authorized post-audit probability retention and update index."""
from pathlib import Path
import json,hashlib
P=Path(__file__).resolve().parent;R=P.parents[1]
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def main():
 assert P.is_relative_to(R.resolve()) and read(P/'qa/post_run_audit.json')['all_passed'] and not (P/'pipeline.lock').exists();r=read(P/'results.json');winner=r['rows'][0];keep={j['run_id'] for j in winner['jobs']} if winner['provenance']=='new_fits' and winner['gain']>0 else set();files=sorted((P/'runs').glob('*/scores.npz')); assert len(files)==195;deleted=[];retained=[]
 for path in files:
  f=path.resolve();assert f.is_relative_to((P/'runs').resolve()) and f.name=='scores.npz';item=dict(path=str(f.relative_to(P)),bytes=f.stat().st_size,sha256=sha(f));(retained if f.parent.name in keep else deleted).append(item)
 out=P/'qa/post_cleanup.json';record=dict(status='planned',deleted=deleted,retained=retained,external_baseline_and_prior_untouched=True,note='Replaying full new-fold audit needs regeneration of deleted probabilities; old four nonwinner probabilities also require reconstruction.');out.write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
 for item in deleted:
  f=(P/item['path']).resolve();assert f.is_relative_to((P/'runs').resolve()) and sha(f)==item['sha256'];f.unlink()
 record.update(status='complete',deleted_bytes=sum(x['bytes'] for x in deleted));out.write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
 with (P/'FINDINGS.md').open('a',encoding='utf8') as f:f.write(f"\n清理后删除本目录非赢家概率 {len(deleted)} 个，保留本目录赢家 {len(retained)} 个；记录见 `qa/post_cleanup.json`。外部基线及历史依赖未删除。\n")
 text=f"\n\n## XGB30 depth8 CatBoost46 single additions\n\n44 independent candidates: 195 new folds plus 5 previously audited candidate summaries, depth8 baseline260140. Best {winner['added']} {winner['gain']:+}, score {winner['pooled']['utility']}. See models/xgb30_depth8_catboost_single_add/FINDINGS.md and qa/post_run_audit.json. Local repeated-selection development only; prior 4 nonwinner probabilities already removed, historical summaries reused without claiming recomputation. No production adoption, test, submission, or CatBoost restart.\n"
 with (R/'docs/PROGRESS.md').open('a',encoding='utf8') as f:f.write(text)
 with (R/'models/README.md').open('a',encoding='utf8') as f:f.write('\n- `xgb30_depth8_catboost_single_add/`: 44 independent additions, 195 new folds and 5 reused audited summaries; see FINDINGS.md and cleanup provenance.\n')
 (P/'progress.json').write_text(json.dumps(dict(stage='complete; audit and cleanup passed',completed=195,total=195),indent=2)+'\n',encoding='utf8');print('FINALIZE_COMPLETE',flush=True)
if __name__=='__main__':main()
