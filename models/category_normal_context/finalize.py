"""Finalize sequence audit and report all bounded proposal results."""
import numpy as np
import run_experiment as e

def main():
    p=e.read(e.HERE/'protocol.json');m=e.metadata()
    baseline={}
    for job in p['baseline']['jobs']:
        k=job['spec']['k']
        baseline[k]=np.load(e.ROOT/'models/xgb29_behavior_campaign/runs'/job['run_id']/'scores.npz')['score']
    source_prob=np.full(len(m['ID']),np.nan);source_t=np.full(len(m['ID']),np.nan)
    for k in range(1,6):source_prob[m['fold']==k]=baseline[k]
    for k in range(2,6):
        mask=(m['fold']>=1)&(m['fold']<k)
        source_t[m['fold']==k]=e.select_threshold(m['y'][mask],source_prob[mask])['threshold']
    positions={int(identifier):i for i,identifier in enumerate(m['ID'])}
    diagnostic=e.read(e.HERE/'sequence_diagnostic.json')
    feature=np.load(e.HERE/'sequence/feature.npy')
    for record in diagnostic['records']:
        prior=[positions[r['ID']] for r in record['prior_transactions'] if r['seconds_before']<=86400]
        available=[i for i in prior if np.isfinite(source_prob[i]) and np.isfinite(source_t[i])]
        expected=sum(source_prob[i]>=source_t[i] for i in available) if available else np.nan
        np.testing.assert_equal(feature[positions[record['ID']]],expected)
    sequence=e.read(e.HERE/'sequence/results.json');probabilities={}
    for k in range(1,6):
        folder=e.HERE/'sequence'/f'prefix{k}';r=e.read(folder/'result.json')
        assert r['parameters']==e.parameters(p,'xgboost',p['config'])
        assert r['fit_n']==int((m['fold']<k).sum())
        for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native.json','native_sha256')]:assert e.sha(folder/name)==r[key]
        native=e.read(folder/'native.json')['learner'];tree=native['gradient_booster']['tree_train_param']
        for name in ['max_depth','learning_rate','reg_lambda','min_child_weight','subsample','colsample_bytree']:
            assert np.isclose(float(tree[name]),float(r['parameters'][name]),rtol=1e-6)
        assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==800
        assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
        assert int(native['generic_param']['seed'])==7406
        scores=np.load(folder/'scores.npz');np.testing.assert_array_equal(scores['ID'],m['ID'][m['fold']==k]);probabilities[k]=scores['score']
    for fold in sequence['folds']:
        k=fold['k'];mask=(m['fold']>=1)&(m['fold']<k)
        cal=np.concatenate([probabilities[j] for j in range(1,k)]);cy=m['y'][mask]
        unique,inverse=np.unique(cal,return_inverse=True)
        gains=np.bincount(inverse,weights=np.where(cy==1,150,-5),minlength=len(unique))
        optimum=-100*int(cy.sum())+max(0,int(np.cumsum(gains[::-1]).max()))
        assert optimum==fold['choice']['threshold_window_utility']
        y=m['y'][m['fold']==k];d=probabilities[k]>=fold['choice']['threshold']
        assert int(np.where(y==1,np.where(d,50,-100),np.where(d,-5,0)).sum())==fold['metrics']['utility']
    assert e.read(e.HERE/'qa/post_run_audit.json')['all_passed']
    results=e.read(e.HERE/'results.json')
    lines=['# Proposal执行结果','', '完成20次新增拟合，复用5次原XGB30前推结果。四组类别/正常金额对照15次，条件序列候选5次。', '', '|方案|2024Q4—2025Q2 score|增量|FP|FN|2024Q3 score|','|---|---:|---:|---:|---:|---:|']
    for row in results:
        v=row['primary'];lines.append(f"|{row['branch']}|{v['utility']}|{row['gain']:+d}|{v['FP']}|{v['FN']}|{row['folds'][0]['metrics']['utility']}|")
    v=sequence['primary'];lines.append(f"|此前异常标记序列|{v['utility']}|{sequence['gain']:+d}|{v['FP']}|{v['FN']}|{sequence['folds'][0]['metrics']['utility']}|")
    lines += ['', '本轮保留原XGB30。三个类别/正常金额候选在后期三个季度逐期均下降。正常金额候选在较早2024Q3增加260，联合候选增加115，较早与后期排序不同。2024Q3的训练和阈值历史较短，结果只支持存在时间条件差异。', '', '序列诊断的10笔漏报中8笔此前10笔交易有历史前推异常标记，50笔匹配正常对照为0。条件候选按严格过去24小时/最近10笔汇总前推标记，后期FP减少45、FN增加2，净差−75，各期−140/+15/+50。事后配对的强差异没有转化为本轮score增量。', '', '类别基准率向历史总体欺诈率收缩100笔等效样本。正常金额位置采用类别×6小时时段经验CDF并向历史全局正常CDF收缩100笔。训练行每月使用此前月份统计，评估季度使用训练截止前统计。序列只使用各历史时点可获得的前推概率与阈值，同秒排除。', '', '早期回放使用可用的最早校准前史，2024Q2作为阈值校准，2024Q3作为新增评估。逐月类别分母与错误计数在monthly_category_metrics.csv，全部阈值与各期指标在results.json及sequence/results.json。', '', '这些月份、变量和错误样本经过反复研究，属于本地开发证据。序列假设还由同批错误诊断产生。20次拟合的schema、ID、参数、概率哈希、成本分解和20条校准曲线完成验收，另抽查46行监督编码与60条序列记录。', '', '本轮没有生成官方test预测或提交。']
    (e.HERE/'FINAL.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    e.write(e.HERE/'qa/final_audit.json',dict(all_passed=True,new_fits=20,reused_baseline_fits=5,supervised_encoding_independent_rows=46,sequence_feature_independent_records=60,threshold_curves=20,baseline_retained=True,source_sha256=e.sha(__file__),report_sha256=e.sha(e.HERE/'FINAL.md')))
    print('FINAL_AUDIT_PASSED')
if __name__=='__main__':
    main()
