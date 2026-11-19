"""Compare saved binary submission predictions; never read official-test features."""
import numpy as np
import pandas as pd
import run_analysis as b

def main():
    x=b.ROOT/'outputs/submission_xgb30_context_forward_20261026/xgboost/submission_xgboost30_context_forward_ready.csv'
    c=b.ROOT/'outputs/submission_teammate46_20261029/submission_teammate46.csv'
    assert b.sha(x)=='a1b561e11cdcf0567e7b5699c9b4c154fd6ebb722b7a24de4f4c52f4ff359858'
    assert b.sha(c)=='a7688f5813faa706dd1712a1b2b1a2d0cc138964b0cb3d240f35e01b20b89f99'
    a=pd.read_csv(x);d=pd.read_csv(c);np.testing.assert_array_equal(a.ID,d.ID)
    assert len(a)==469843 and a.ID.is_unique
    assert list(a.columns)==list(d.columns)==['ID','is_fraud']
    assert a.is_fraud.isin([0,1]).all() and d.is_fraud.isin([0,1]).all()
    aa=a.is_fraud.to_numpy().astype(bool);dd=d.is_fraud.to_numpy().astype(bool)
    cells=[]
    for v in [False,True]:
        for w in [False,True]:cells.append(dict(xgb_flag=v,peer_flag=w,n=int(np.sum((aa==v)&(dd==w)))))
    r=dict(rows=len(a),xgb_flags=int(aa.sum()),peer_flags=int(dd.sum()),disagreements=int(np.sum(aa!=dd)),disagreement_rate=float(np.mean(aa!=dd)),cells=cells,xgb_path=str(x),peer_path=str(c),xgb_sha256=b.sha(x),peer_sha256=b.sha(c),labels_available=False,limitations='Saved production pipelines have different threshold selection policies: XGB forward vs peer six-block OOF. This compares actual saved decisions; no error/recall/FPR or causal model attribution can be inferred.',no_new_inference_or_blend=True)
    b.write(b.HERE/'saved_submission_differences.json',r)
    pd.DataFrame(dict(ID=a.ID.to_numpy()[aa!=dd],xgb_flag=aa[aa!=dd],peer_flag=dd[aa!=dd])).to_csv(b.HERE/'saved_submission_disagreements.csv',index=False)
    with (b.HERE/'PREDICTION_DIFFERENCES.md').open('a',encoding='utf-8') as f:
        f.write('\n另比较现有两份提交CSV（只读取已生成预测，不读取原始official test）：\n\n|XGB判定|队友判定|笔数|\n|---|---|---:|\n')
        for row in cells:f.write(f"|{int(row['xgb_flag'])}|{int(row['peer_flag'])}|{row['n']}|\n")
        f.write(f"\n共{r['disagreements']}笔不同（{r['disagreement_rate']:.4%}）。未知真实标签，不能判断谁对谁错。两份CSV的阈值训练策略不同（XGB前推、队友六块OOF），故与上方同口径本地诊断分开报告。文件历史SHA256及ID顺序、二元值校验通过，未生成组合预测。\n")
    print(r)
if __name__=='__main__':main()
