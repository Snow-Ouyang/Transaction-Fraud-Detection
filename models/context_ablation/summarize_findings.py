"""Post-run compact handoff; no model fit or prediction."""
from pathlib import Path
import json,copy,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'core_baseline'))
from run_core import write_json,sha256

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    qa=read(HERE/'qa/verification.json');assert qa['all_passed'] and qa['folds_checked']==234
    p=read(HERE/'protocol.json');results=read(HERE/'results.json')
    lock=read(HERE/'selection_lock.json')['selections']
    registry={k:p[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    registry.update(models={},new_feature_groups=p['groups'],native_weights_saved=False,
        selection_basis='Highest equal-window mean development score, ties fewer inputs; baseline retained as candidate; no June reselection. Research selection, not independent performance.',
        removed_input_semantics='Other derived columns remain unchanged; independent deletions cannot be mechanically combined.')
    text='# 新增背景输入消融结论\n\n未启用成本权重。固定原参数/26或25项旧输入，对35项新输入进行单删和四组整体删除，78分支/234次拟合。\n'
    summaries={}
    for family,out in results.items():
        rows=out['ranked'];b=p['baseline_models'][family];s=lock[family]
        winner=next((r for r in rows if r['run_id']==s['winner']),None)
        features=s['features'];path=b['source_folder'] if winner is None else 'models/context_ablation/runs/'+winner['run_id']
        registry['models'][family]=dict(features=features,config=s['config'],run_id=s['winner'],source_folder=path,
            removed_features=[] if winner is None else winner['removed_features'],
            mean=out['baseline']['mean'] if winner is None else winner['mean'],
            mean_gain=0 if winner is None else winner['mean_gain'],
            best_single=s['best_single'],best_group=s['best_group'])
        singles=[r for r in rows if r['kind']=='single'];groups=[r for r in rows if r['kind']=='group']
        stable=[r for r in singles if r['stable_improvement']];neutral=[r for r in singles if r['near_zero']]
        small_positive=[r for r in singles if r['mean_gain']>0 and not r['stable_improvement'] and not r['near_zero']]
        summaries[family]=dict(best=registry['models'][family],stable_single_deletions=[r['removed_name'] for r in stable],
            near_zero_single_deletions=[r['removed_name'] for r in neutral],
            unstable_or_small_positive=[r['removed_name'] for r in small_positive])
        text+=f'\n## {family}\n\n完整baseline平均{out["baseline"]["mean"]:.2f}/万笔。最高平均候选：{s["winner"]}，剩余{len(features)}项，平均{registry["models"][family]["mean"]:.2f}，增量{registry["models"][family]["mean_gain"]:+.2f}/万笔。\n\n'
        text+=f'35项单删中：稳定提分{len(stable)}项，近似持平{len(neutral)}项。稳定提分要求平均>5且至少2/3窗提高；近似持平要求平均±5且每窗±10内，均为预先固定实践标准，不是显著性或等效性检验。\n\n'
        text+='### 单删平均增益前十\n\n|删除变量|平均增量/万笔|总分增量|提分窗|近似持平|\n|---|---:|---:|---:|---|\n'
        for r in singles[:10]:
            text+=f'|{r["removed_name"]}|{r["mean_gain"]:+.2f}|{r["total_gain"]:+}|{r["wins"]}/3|{r["near_zero"]}|\n'
        text+='\n稳定提分删除项：'+('、'.join(r['removed_name'] for r in stable) or '无')+'。\n'
        text+='\n近似持平删除项：'+('、'.join(r['removed_name'] for r in neutral) or '无')+'。\n'
        text+='\n### 组删\n\n|删除组|删除项数|平均增量/万笔|总分增量|提分窗|近似持平|\n|---|---:|---:|---:|---:|---|\n'
        for r in groups:
            text+=f'|{r["removed_name"]}|{len(r["removed_features"])}|{r["mean_gain"]:+.2f}|{r["total_gain"]:+}|{r["wins"]}/3|{r["near_zero"]}|\n'
    text+='\n单删均相对于完整61/60项模型，不能把所有提分/持平删除项直接合并。若多个字段提供相互替代的信息，单删持平不代表一起删仍持平。本轮没有追加条件联合删除或权重/超参数搜索。\n\n六月仅在开发排序锁定后作复用诊断；开发和六月都反复被观察，公开/隐藏榜表现仍未知。未读取官方test、未上传或push、未新增原生模型副本。\n\n'
    text+=f'QA：{qa["folds_checked"]}折，{qa["prediction_rows_checked"]:,}行校准/开发概率，核对ID、阈值、混淆矩阵、score、非特征参数及样本量；源代码/缓存哈希冻结。完整单项排名见RESULTS.md/ablation_scores.csv；精确候选输入/参数见selected_models.json。\n'
    (HERE/'FINDINGS.md').write_text(text,encoding='utf-8')
    write_json(HERE/'selected_models.json',registry)
    write_json(HERE/'findings_summary.json',summaries)
    write_json(HERE/'qa/findings_checks.json',dict(all_passed=True,source_results_sha256=sha256(HERE/'results.json'),
        report_generator_sha256=sha256(HERE/'summarize_findings.py'),selected_models_sha256=sha256(HERE/'selected_models.json')))
    print(json.dumps(summaries,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
