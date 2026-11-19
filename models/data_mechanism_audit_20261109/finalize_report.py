"""Independent accounting and stage-one report from immutable audit outputs."""
from pathlib import Path
import json, hashlib, ast
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent;R=H.parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def main():
    result=read(H/'RESULTS.json');assert result['all_passed']
    for path,d in read(H/'input_manifest.json').items():assert sha(R/path)==d,path
    for path,d in read(H/'input_profile_sources.json')['hashes'].items():assert sha(R/path)==d,path
    for n in ['run_audit.py','profile_existing_inputs.py']:
        tree=ast.parse((H/n).read_text(encoding='utf-8'))
        assert not any(isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in ['fit','fit_predict','fit_transform','predict','predict_proba','save_model'] for node in ast.walk(tree))
    train=pd.read_csv(H/'tables/train_month_category_label.csv');test=pd.read_csv(H/'tables/test_month_category_unlabeled.csv');panel=pd.read_csv(H/'tables/cached_model_pressure_panels.csv');shift=pd.read_csv(H/'tables/distribution_shift.csv')
    assert train.n.sum()==1402996 and train.fraud.sum()==10593 and test.n.sum()==469843
    assert ((train.normal==0)&(train.fraud>0)).sum()==202
    meta={n:np.load(R/'models/block_feature_selection/columns'/f'{n}.npy',mmap_mode='r') for n in ['ID','y','fold']};sources=read(H/'pressure_sources.json');curves=0
    for name,folders in sources['sources'].items():
        pr={}
        for k,r in folders.items():
            f=R/r['path'];assert sha(f/'scores.npz')==r['sha256'];z=np.load(f/'scores.npz');k=int(k);np.testing.assert_array_equal(z['ID'],meta['ID'][meta['fold']==k]);pr[k]=z['score']
        for k in range(2,6):
            cal=np.concatenate([pr[j] for j in range(1,k)]);y=meta['y'][(meta['fold']>=1)&(meta['fold']<k)];u,ix=np.unique(cal,return_inverse=True);g=np.bincount(ix,weights=np.where(y==1,150,-5),minlength=len(u));best=-100*int(y.sum())+max(0,int(np.cumsum(g[::-1]).max()))
            t=sources['thresholds'][name][str(k)];actual=int(np.where(y==1,np.where(cal>=t,50,-100),np.where(cal>=t,-5,0)).sum());assert actual==best;curves+=1
            y=meta['y'][meta['fold']==k];flag=pr[k]>=t;tp=int(((y==1)&flag).sum());fp=int(((y==0)&flag).sum());fn=int(((y==1)&~flag).sum())
            row=panel[panel.model.eq(name)&panel.scope.eq(f'quarter{k}')&panel.group.eq('all')].iloc[0]
            assert (row.TP,row.FP,row.FN,row.score)==(tp,fp,fn,50*tp-100*fn-5*fp)
            sub=panel[panel.model.eq(name)&panel.scope.eq(f'quarter{k}')]
            for groups in [['eval_month_mixed_label_category','eval_month_zero_normal_category'],['fit_normal_category_supported','fit_normal_category_unsupported'],['merchant_seen_fit','merchant_unseen_fit'],['customer_seen_fit','customer_unseen_fit']]:
                for col in ['n','fraud','TP','FP','FN','TN','score']:assert sub[sub.group.isin(groups)][col].sum()==row[col]
    own=panel[panel.model.eq('own32')&panel.scope.eq('primary_Oct2024Jun2025')]
    mixed=own[own.group.eq('eval_month_mixed_label_category')].iloc[0];pure=own[own.group.eq('eval_month_zero_normal_category')].iloc[0]
    assert mixed.fraud+pure.fraud==5269 and pure.fraud==4842 and mixed.fraud==427
    q=read(H/'risk_identity_audit.json');assert q['training_static_vs_card_risk_exact'] and q['old_test_risk_reproduced_exact'];assert q['test_rows_any_risk_feature_changed']==9180
    submissions=read(H/'submission_file_audit.json')
    for f in submissions:assert sha(R/f['file'])==f['sha256'] and f['Dummy_ID_order_exact'] and f['raw_test_ID_set_exact']
    phase=read(H/'shift_summary.json');rules=read(H/'rules_audit.json')
    qa=dict(all_passed=True,no_fit_or_inference_calls_in_audit_sources=True,immutable_raw_sources_and_old_submissions=True,old_candidate_scores_exact=True,independent_threshold_curves=curves,pressure_group_partitions_exact=True,month_category_accounting_exact=True,original_and_static_train_risk_exact=True,original_test_risk_exact=True,static_history_literal_checks=q['literal_reference_checks'],submission_ID_sets_and_Dummy_order_exact=True,source_sha256=sha(__file__))
    write(H/'qa/independent_final_audit.json',qa)
    lines=['# 阶段一：数据机制、测试支持与提交链审计','', '状态：COMPLETE；只读计算，无新模型拟合、推理、提交或分数查询。训练1402996行、无标签测试469843行，原始CSV与三份既有提交哈希保持。', '', '## 结论','', '现有主验证与测试的整体特征构成明显不匹配；测试更接近全18个月训练集的整体构成。类别在时间上的出现次序高度结构化，不能把当前近满分解释为对一般欺诈机制的全面掌握。另确认新增风险链的原始卡号分组在测试端发生客户混合，需要先建立输入一致性修正版对照。两者均未被证明能单独解释公开5000分差。', '', '## 1. 正常样本支持的结构变化','', '- 原训练中正常记录只覆盖50/252个类别×月份格；欺诈覆盖252/252格。202格只有欺诈没有正常，包含8486/10593=80.11%的训练欺诈。正常交易每天活跃类别中位数仅2。', '- 2024Jan–Jul正常511837笔全部来自六类；2024Oct–2025Jun这六类正常为0，却有3803笔欺诈（主验证72.18%）。', f'- 更细到类别×月份，主验证{int(pure.fraud)}/5269={pure.fraud/5269:.2%}欺诈位于当月该类别没有正常记录的格。真正处于同月正常/欺诈混合类别的只有{int(mixed.fraud)}笔。此分组使用目标标签，只能事后诊断，不能当部署特征或先知筛选规则。', '', '证据：tables/train_month_category_label.csv、normal_daily_category.csv、category_active_spans.csv。实际构成已验证，生成/采样原因仍未识别，不直接称标签泄漏或数据错误。', '', '## 2. 测试更像全历史覆盖，而非主验证分布','', '总变差距离TV范围0–1；0表示所选分箱/类别分布相同，不涉及标签。金额用完整训练确定的20个分位分箱。', '', '|参考数据与test比较|类别TV|时段TV|金额分箱TV|','|---|---:|---:|---:|']
    for label,title in [('train_all','全18个月训练'),('train_primary_Oct2024Jun2025','现有9个月主验证')]:
        s=shift[shift.reference.eq(label)].set_index('column');lines.append(f"|{title}|{s.loc['category','total_variation']:.4f}|{s.loc['hour','total_variation']:.4f}|{s.loc['amt_train_quantile_bins','total_variation']:.4f}|")
    lines += ['', f"14类别的训练正常时间中位顺序与测试无标签时间中位顺序完全一致（rank相关{phase['category_progress_rank_correlation']:.3f}）。按两个文件各自相对进度分6段，类别JS平均{phase['mean_relative_progress_JS']:.4f}；按同日历月份比较为{phase['mean_same_calendar_month_JS']:.4f}。相对进度对齐明显更近，但最大类别中位进度差{phase['max_abs_category_median_progress_difference']:.3f}，不是精确3倍时间映射；比较也包含不同标签混合，不能证明生成代码。", '', '这一证据支持优先研究数据支持/阶段覆盖；不支持直接把test特征相似度解释为标签条件分布相同，也不能单凭无标签分布确定importance weights。未构建时间进度或类别纯度硬编码规则。', '', '证据：tables/distribution_shift.csv、relative_progress_alignment.csv、calendar_month_alignment.csv、relative_category_order.csv。', '', '## 3. 现有概率的压力面板','', '四模型均保留原五个严格前推节点，阈值按原中点规则从更早节点精确复现；没有在目标月份重新选阈值。以下仍是多次查看的开发数据。', '', '|模型|2024Jul|2024Aug–Sep|2024Oct–2025Jun|主验证同月混合类别|','|---|---:|---:|---:|---:|']
    for name in ['own30','own32','dual33','peer46_forward']:
        pp=panel[panel.model.eq(name)]
        def value(scope,group='all'):return int(pp[pp.scope.eq(scope)&pp.group.eq(group)].score.iloc[0])
        lines.append(f"|{name}|{value('early_stable_Jul2024')}|{value('transition_AugSep2024')}|{value('primary_Oct2024Jun2025')}|{value('primary_Oct2024Jun2025','eval_month_mixed_label_category')}|")
    lines += ['', 'dual33在转换期比own32低25、在Jul低290，主验证却高455；加看早期场景会暴露局部退化。但Jul至Jun直接相加后dual33仍高140，不能宣称单纯扩大窗口已修复公开排名反转，更不能为迎合旧公开分数事后调权。', '', '缓存的2024Apr–Jun概率是早期校准来源，没有更早的已缓存校准概率可评价其自适应阈值效用；2024Jan–Mar没有相应前推模型。没有为补齐缺口新训练。各季度还报告fit期正常类别支持、客户/商户已见与未见，见tables/cached_model_pressure_panels.csv。', '', '## 4. 输入与客户历史一致性问题','', 'test中469292/469843行的静态客户已见，只有551行属于新静态客户，全部693商户在训练中见过。不能把主要问题归结为大量新客户或新商户。', '', '基础30项个人历史已采用静态身份匹配；但scripts/predict_sequence32_lambda5.py第106行附近新增两项风险按原始cc_num分组。test中466881行卡号含科学计数格式；原始卡号字符串与训练相同的只有2962行。更关键的是22个test原始卡号组混合了多个静态客户，覆盖18922行。', '', f"独立按相同时间/阈值/last10/24h/整秒排除重建：训练期静态客户键与原始卡号的两列风险全部逐值一致；原test两列风险也逐值复现。仅改变分组键后，test有{q['test_rows_any_risk_feature_changed']}行（{q['test_rows_any_risk_feature_changed']/469843:.2%}）两列之一变化，其中{q['test_changed_rows_in_ambiguous_card_groups']}行处于混合客户卡号组。风险强度变{q['test_rows_strength_changed']}行、异常年龄变{q['test_rows_age_changed']}行；此前异常标记新增{q['prior_flag_added_by_static']}、移除{q['prior_flag_removed_by_static']}。", '', '这确认了测试端风险历史的客户一致性缺陷，也说明旧QA验证的是原始卡号定义的实现一致性，没有验证跨文件身份语义一致性。尚未重算模型预测、生成修正版提交或测分，不能声称9180行是错误预测或能修复5000分。只影响已核查的新增风险通道；基础30项另有静态键，不把缺陷扩大归因到全部特征。', '', 'test文本时间大量缺少秒，Unix秒完整；训练159次行序时间倒退。原管线按Unix秒排序，未发现把分钟字符串当秒的证据。冻结输入的分布变化见tables/frozen_model_input_profiles.csv；个人历史笔数自然增长不能单凭漂移判为坏变量。', '', '## 5. 规则、模板与原文件','', '竞赛Overview/Evaluation浏览器正文已核实：https://www.kaggle.com/competitions/transaction-fraud-detection/overview 。课程PDF第2–3页与其一致：TP+50、FN−100、FP−5；公开30%、隐藏70%。页面未写额外归一化；后台custom metric代码未审计，不凭空增加缩放系数。两批总分不能直接换算。', '', '页面当前写每队每天4次提交，旧用户约束为滚动2小时4次；未来必须同时遵守两者，并检查当天重置时区/实际时间。未进入提交记录或查询分数。', '', '项目说明和网页示例用469842，实际原test与Dummy有469843个唯一ID。三份现有CSV均精确覆盖原test ID集合并符合Dummy排列，哈希与旧记录一致；Dummy本来就是原test顺序的置换，没有发现ID错位，不能为匹配说明删掉一行。', '', '## 6. 对下一阶段的约束','', '1. 先建立客户风险输入一致性的独立修正版对照；原151190文件保持，不把代码缺陷未经实测认作分差主因。此步骤尚未执行。', '2. 第二阶段评价应同时覆盖类别支持与转换场景，保留原主目标；需要审视“全类别支持且客户商户已见”的测试条件，而非只强化后期前推窗口。不能事后调面板权重来复现公开排名。', '3. 目前只能支持审查覆盖与构成代理的假设，不能据无标签test确定最优重加权，更不能造出某期缺失的正常类别。原计划2×2的权重/输入组仍未冻结，不启动训练。', '4. 历史纯类别月份近乎完美、混合类别样本较少，故后续少量增益尤其需要说明支持范围。旧标签所有切分仍属开发，不能包装成新独立盲测。', '', '## 执行与验证','', '独立审计验证原数据/既有CSV哈希、16条阈值成本曲线、四模型主分数、压力分组整数加总、月份类别总计，以及无模型fit/predict调用。身份风险另完成130个独立字面历史回放。', '', '首次审计将最优区间端点当阈值，校准判定相同但风险归一化不完全相同；已保留失败源/日志并恢复原中点定义。第二次误以为CSV应按原test行序；已保留失败并改按Dummy顺序+完整ID集合验证。两次均为只读审计修复，未改原模型/数据/CSV。qa/下保留记录。', '', '来源与产物：RESULTS.json、rules_audit.json、risk_identity_audit.json、submission_file_audit.json、pressure_sources.json、input_manifest.json、qa/independent_final_audit.json。阶段一完成，到此停止，不自动进入阶段二或拟合候选。']
    (H/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(H/'stage1_decision.json',dict(status='complete',next_stage_started=False,research_claim='Data-support/phase mismatch and concrete risk identity inconsistency warrant revising evaluation priorities.',unknowns=['Exact data generation/label-sampling mechanism','Hidden labels and public-score error decomposition','Public impact of correcting risk identity','Best weighting/evaluation design'],public_champion_unchanged=151190,no_new_model_or_submission=True))
    print(json.dumps(qa,ensure_ascii=False))

if __name__=='__main__':main()
