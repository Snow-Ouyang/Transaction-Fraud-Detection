"""Compact post-run registry; never trains or reads official test."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    qa=read(HERE/'qa/verification.json')
    assert qa['all_passed'] and qa['folds_checked']==114
    p=read(HERE/'protocol.json');results=read(HERE/'results.json')
    selections=read(HERE/'selection_lock.json')['selections']
    registry={k:p[k] for k in ['seed','categorical_features','catboost_fixed','xgboost_fixed','folds','utility']}
    registry.update(models={},native_weights_saved=False,selection_basis='Equal-window development mean; June excluded; repeatedly inspected development, not independent validation.')
    text='# Earlier two engineering rounds: conditional ablation\n\n38 configurations /114 fits; six worker processes. Current CB41/XGB40 remain the comparison baselines. All newest15 contextual fields retained. Hyperparameters and validation unchanged.\n'
    for family,s in selections.items():
        b=p['baseline_models'][family];out=results[family]
        winner=next((r for r in out['ranked'] if r['run_id']==s['winner']),None)
        registry['models'][family]=dict(features=s['features'],config=s['config'],run_id=s['winner'],
            source_folder=b['source_folder'] if winner is None else 'models/earlier_engineering_ablation/runs/'+s['winner'],
            mean=out['baseline']['mean'] if winner is None else winner['mean'],mean_gain=0 if winner is None else winner['mean_gain'])
        text+=f'\n## {family}\n\nBaseline {out["baseline"]["mean"]:.2f}/10000; best tested {s["winner"]}, {len(s["features"])} inputs.\n'
        for key,label in [('individually_stable_removals','Stable positive single removals'),('individually_near_zero','Near-zero single removals')]:
            text+='\n'+label+': '+(', '.join(s[key]) or 'none')+'.\n'
    text+='\nSee RESULTS.md for all per-window changes. Near-zero means abs(mean)<=5 and every abs(window)<=10 score/10000, a practical tolerance, not equivalence. Single deletions cannot be mechanically combined. Removal is of input columns, not all derived information. No public score, submission or native weights generated.\n'
    (HERE/'selected_models.json').write_text(json.dumps(registry,ensure_ascii=False,indent=2),encoding='utf-8')
    (HERE/'FINDINGS.md').write_text(text,encoding='utf-8')
    context=read(HERE/'execution_context.json')
    context.update(status='complete; QA passed; findings generated',completed_fits=114)
    (HERE/'execution_context.json').write_text(json.dumps(context,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FINDINGS_COMPLETE',flush=True)
    import subprocess,sys
    next_stage=HERE.parent/'context_addback'
    next_context=dict(status='starting after completed ablation QA',workers=6,instruction='Reuse completed fits; do not launch duplicate training; read results after completion only.')
    (next_stage/'execution_context.json').write_text(json.dumps(next_context,indent=2),encoding='utf-8')
    with (next_stage/'execution.log').open('a',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-u',str(next_stage/'run_addback.py')],stdout=log,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':main()
