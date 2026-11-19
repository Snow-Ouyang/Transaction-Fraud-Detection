"""User-scoped prediction comparison only. No blend or ensemble evaluation."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import run_analysis as base

H=base.HERE;R=base.ROOT
def compare():
    base.check();p,ids,y,fold,xp,cp=base.load()
    fm=base.read(R/'models/teammate_exact_lofo/feature_manifest.json')
    original={r['feature']:r['sha256'] for r in fm['records']}
    for f,c in p['columns'].items():assert base.sha(c['path'])==original[f]
    rows=[];xd=[];cd=[];thresholds=[]
    for k in [3,4,5]:
        cy=y[(fold>=1)&(fold<k)]
        xt=base.threshold(cy,np.concatenate([xp[j] for j in range(1,k)]))
        ct=base.threshold(cy,np.concatenate([cp[j] for j in range(1,k)]))
        a=xp[k]>=xt['threshold'];b=cp[k]>=ct['threshold'];yy=y[fold==k]
        old=next(r for r in p['own']['folds'] if r['outer_block']==k)
        assert xt['threshold']==old['threshold_choice']['threshold']
        xm=base.metrics(yy,a);cm=base.metrics(yy,b);assert xm['score']==old['metrics']['utility']
        rows.append(dict(block=k,xgb_threshold=xt,peer_threshold=ct,xgb=xm,peer=cm))
        xd.append(a);cd.append(b);thresholds.extend([(xt['threshold'],ct['threshold'])]*len(a))
    yy=y[fold>=3];oi=ids[fold>=3];blocks=fold[fold>=3];a=np.concatenate(xd);b=np.concatenate(cd)
    x=np.concatenate([xp[k] for k in [3,4,5]]);c=np.concatenate([cp[k] for k in [3,4,5]])
    def overlap(mask):
        return dict(n=int(mask.sum()),disagree=int(np.sum(mask&(a!=b))),
          both_FN=int(np.sum(mask&(yy==1)&~a&~b)),xgb_FN_only=int(np.sum(mask&(yy==1)&~a&b)),peer_FN_only=int(np.sum(mask&(yy==1)&a&~b)),
          both_FP=int(np.sum(mask&(yy==0)&a&b)),xgb_FP_only=int(np.sum(mask&(yy==0)&a&~b)),peer_FP_only=int(np.sum(mask&(yy==0)&~a&b)))
    ov=overlap(np.ones(len(yy),dtype=bool));own=base.metrics(yy,a);peer=base.metrics(yy,b)
    cells=[]
    for v in [False,True]:
        for w in [False,True]:
            m=(a==v)&(b==w);cells.append(dict(xgb_flag=v,peer_flag=w,n=int(m.sum()),fraud=int(yy[m].sum()),normal=int(np.sum(yy[m]==0))))
    # Paired cost changes: switching from XGB to peer within each direction.
    switch=dict(peer_corrects_xgb=150*ov['xgb_FN_only']+5*ov['xgb_FP_only'],peer_breaks_xgb=150*ov['peer_FN_only']+5*ov['peer_FP_only'])
    assert switch['peer_corrects_xgb']-switch['peer_breaks_xgb']==peer['score']-own['score']
    cors={}
    for name,m in [('all',np.ones(len(yy),dtype=bool)),('fraud',yy==1),('normal',yy==0),('decision_disagreement',a!=b)]:
        cors[name]=dict(n=int(m.sum()),pearson=float(np.corrcoef(x[m],c[m])[0,1]),spearman=float(spearmanr(x[m],c[m]).statistic))
    tt=np.asarray(thresholds);m=a!=b
    cases=pd.DataFrame(dict(ID=oi[m],block=blocks[m],y=yy[m],xgb_probability=x[m],peer_probability=c[m],xgb_threshold=tt[m,0],peer_threshold=tt[m,1],xgb_flag=a[m],peer_flag=b[m]))
    cases['kind']=np.select([(cases.y==1)&~cases.xgb_flag,(cases.y==1)&cases.xgb_flag,(cases.y==0)&cases.xgb_flag],['XGB_FN_peer_TP','XGB_TP_peer_FN','XGB_FP_peer_TN'],default='XGB_TN_peer_FP')
    cases.to_csv(H/'disagreements.csv',index=False)
    # Positive cases jointly missed are valuable even though they are not disagreements.
    both=(yy==1)&~a&~b
    common=[dict(ID=int(i),block=int(k),xgb_probability=float(v),peer_probability=float(w)) for i,k,v,w in zip(oi[both],blocks[both],x[both],c[both])]
    result=dict(status='complete',scope='prediction differences only; no blend evaluated',outer_rows=len(yy),xgb=own,peer46=peer,folds=rows,overlap=ov,overlap_by_block={str(k):overlap(blocks==k) for k in [3,4,5]},decision_cells=cells,paired_score_contributions=switch,correlations=cors,jointly_missed_fraud=common,limitations=p['limitations'],no_new_public_score=True)
    base.write(H/'prediction_differences.json',result)
    # Independent threshold audit: aggregate each unique score in ascending order.
    audits=[]
    for k in [3,4,5]:
        cy=y[(fold>=1)&(fold<k)]
        for label,probs in [('xgb',xp),('peer',cp)]:
            pp=np.concatenate([probs[j] for j in range(1,k)])
            u,inv=np.unique(pp,return_inverse=True)
            pos=np.bincount(inv,weights=(cy==1).astype('int64'),minlength=len(u)).astype('int64')
            neg=np.bincount(inv,weights=(cy==0).astype('int64'),minlength=len(u)).astype('int64')
            gains=150*pos-5*neg;all_scores=np.r_[-100*int(cy.sum()),-100*int(cy.sum())+np.cumsum(gains[::-1])]
            found=base.threshold(cy,pp);assert found['calibration_score']==int(all_scores.max())
            audits.append(dict(block=k,model=label,best_score=int(all_scores.max()),unique_groups=len(u)))
    assert own['score']==260755 and ov['disagree']==len(cases)
    assert ov['both_FN']+ov['xgb_FN_only']==own['FN'] and ov['both_FN']+ov['peer_FN_only']==peer['FN']
    assert ov['both_FP']+ov['xgb_FP_only']==own['FP'] and ov['both_FP']+ov['peer_FP_only']==peer['FP']
    base.write(H/'qa/differences_audit.json',dict(all_passed=True,source_hashes=True,original_peer46_feature_hashes_exact=True,new_peer_fits=5,reused_xgb_fits=5,independent_unique_group_threshold_audit=audits,confusion_decomposition=True,paired_cost_exact=True,no_blend_evaluated=True))
    lines=['# 两个模型的预测差异','', '固定自身XGB30与队友精简46项CatBoost；同五个前推训练节点，2024Q4/2025Q1/2025Q2共'+str(len(yy))+'笔评估。两模型分别使用更早prefix概率选择阈值。本次没有运行融合、比例搜索或组合决策评估。','', '|模型|score|TP|FP|FN|','|---|---:|---:|---:|---:|',f"|XGB30|{own['score']}|{own['TP']}|{own['FP']}|{own['FN']}|",f"|队友CB46|{peer['score']}|{peer['TP']}|{peer['FP']}|{peer['FN']}|",'', '|分歧方向|欺诈笔数|正常笔数|','|---|---:|---:|', f"|XGB未报、队友报|{ov['xgb_FN_only']}|{ov['peer_FP_only']}|", f"|XGB报、队友未报|{ov['peer_FN_only']}|{ov['xgb_FP_only']}|",'', f"共同漏报{ov['both_FN']}笔，共同误报{ov['both_FP']}笔。分歧{ov['disagree']}笔，占{ov['disagree']/len(yy):.4%}。",'', f"从XGB切换为队友：纠正部分价值+{switch['peer_corrects_xgb']}，新引入错误价值-{switch['peer_breaks_xgb']}，净差{peer['score']-own['score']:+d}。这是事后错误分解，不是可用的按样本择优规则。",'', '|时期块|XGB score|队友score|XGB FP/FN|队友FP/FN|','|---|---:|---:|---|---|']
    for f in rows:lines.append(f"|{f['block']}|{f['xgb']['score']}|{f['peer']['score']}|{f['xgb']['FP']}/{f['xgb']['FN']}|{f['peer']['FP']}/{f['peer']['FN']}|")
    lines+=['','完整分歧逐笔记录在disagreements.csv；共同漏报ID、概率、分期重叠及按标签相关性在prediction_differences.json。','','队友在本轮改为同口径严格前推训练/前推阈值，不能把其旧六块双向OOF score直接拿来比较。原始队友同秒先前行特征语义保留。','','这些时期和变量已被反复用于研发；结果是本地诊断，不是新盲测或公开榜结论。错误不同只说明存在差异，尚不能证明存在可泛化、可提前识别的互补。','','新增5次队友模型拟合，复用5次XGB结果；未读取official test、生成提交、上传查分、push或保存原生权重。旧消融保持暂停。']
    (H/'PREDICTION_DIFFERENCES.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    base.write(H/'completion.json',dict(status='complete',scope='prediction differences only',qa_passed=True,new_fits=5))
    print(json.dumps(dict(xgb=own,peer=peer,overlap=ov),ensure_ascii=False),flush=True)
def main():
    base.prepare();base.check()
    base.write(H/'scope_override.json',dict(user_request='先不要探索二者融合，先看预测差异',supersedes='protocol.json fusion and weighting analysis only; fixed 5 forward prediction fits retained',prior_parent=52252,prior_children_confirmed_exited=True,successful_previous_fits=0,no_blend_evaluated=True,source_sha256=base.sha(Path(__file__))))
    lock=H/'pipeline.lock'
    if lock.exists():lock.rename(H/'pipeline.lock.superseded_prediction_only')
    lock.write_text(str(os.getpid()),encoding='ascii')
    try:
        with ProcessPoolExecutor(max_workers=5) as pool:
            for f in as_completed([pool.submit(base.fit,k) for k in range(1,6)]):print('PREDICTION_FIT_COMPLETE',*f.result(),flush=True)
        compare()
    finally:lock.unlink(missing_ok=True)
if __name__=='__main__':main()
