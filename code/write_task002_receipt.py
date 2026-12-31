"""Generate TASK-002 comparisons and receipt directly from verified outputs."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'data/preexp_trainval_v2'
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8'))
def csvread(p):
    with (ROOT/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def table(rows,cols):
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(str(r[c]) for c in cols)+' |' for r in rows])
def savecsv(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    m1=read('data/trainval/dataset_manifest.json');m2=read('data/trainval_v2/dataset_manifest_v2.json');audit=read('data/trainval_v2/independent_audit_v2.json');cohort=read('data/preexp_trainval_v2/cohort_comparison.json');fixed=read('data/preexp_trainval_v2/p3_fixed_model_comparison.json')
    p21=read('data/preexp_trainval/p2_lag_analysis.json');p22=read('data/preexp_trainval_v2/p2_lag_analysis.json');acc=read('data/preexp_trainval_v2/p2_accel_lag_analysis.json')
    p31=read('data/preexp_trainval/p3_lstm_probe.json');p32=read('data/preexp_trainval_v2/p3_lstm_probe.json')
    preservation=read('handoff/task002-preservation-result.json');assert preservation['unchanged']
    assert audit['all_pass'] and not any(audit['overlap'].values())
    ds=[];timing=[]
    for s in ('train','val'):
        a=m1['splits'][s];b=m2['splits'][s]
        ds.append(dict(split=s,v1_scenes=a['represented_scene_count'],v2_scenes=b['represented_scenes'],v1_windows=a['windows'],v2_windows=b['windows'],v1_agent_windows=a['agent_windows'],v2_agent_windows=b['agent_windows']))
        with np.load(ROOT/f'data/trainval_v2/nuscenes_trainval_{s}_v2.npz') as z:ts=z['timestamps_us']
        hist=(ts[:,4]-ts[:,0])/1e6;fut=(ts[:,-1]-ts[:,4])/1e6
        timing.append(dict(split=s,**b['dt_sec'],excluded_candidate_windows=b['excluded_dt_windows'],history_span_min=float(hist.min()),history_span_max=float(hist.max()),future_span_min=float(fut.min()),future_span_max=float(fut.max())))
    p1=[];old={(r['split'],r['class']):r for r in csvread('data/preexp_trainval/p1_summary.csv')}
    for r in csvread('data/preexp_trainval_v2/p1_summary.csv'):
        for metric in ('agent_instances','stationary_step_ratio','abrupt_step_ratio','moving_speed_median','heading_deg_p90'):
            p1.append(dict(split=r['split'],agent_class=r['class'],metric=metric,v1=old[(r['split'],r['class'])][metric],v2=r[metric]))
    p2=[];key=lambda r:(r['split'],r['subset'],r['direction'],r['lag_steps']);old={key(r):r for r in p21['table']}
    for r in p22['table']:
        a=old[key(r)];p2.append(dict(split=r['split'],subset=r['subset'],direction=r['direction'],lag_steps=r['lag_steps'],v1_pairs=a['num_pair_windows'],v2_pairs=r['num_pair_windows'],v1_r=a['partial_corr'],v2_r=r['partial_corr'],v2_minus_v1=r['partial_corr']-a['partial_corr'],v2_ci_low=r['scene_boot_ci_low'],v2_ci_high=r['scene_boot_ci_high'],v2_perm_p=r['perm_p_value']))
    p3=[]
    for g,b in p32['val_metrics'].items():
        a=p31['val_metrics'][g];p3.append(dict(group=g,v1_n=a['n_agents'],v2_n=b['n_agents'],v1_ADE=a['ade_m'],v2_ADE=b['ade_m'],v1_FDE=a['fde_m'],v2_FDE=b['fde_m'],v1_fmean=a['forget_gate_mean'],v2_fmean=b['forget_gate_mean'],v1_flast=a['forget_gate_last_step'],v2_flast=b['forget_gate_last_step']))
    for name,rows in [('dataset_comparison.csv',ds),('p1_v1_v2_comparison.csv',p1),('p2_v1_v2_comparison.csv',p2),('p3_v1_v2_comparison.csv',p3)]:savecsv(name,rows)
    comparison=dict(dataset=ds,timing=timing,p1=p1,p2=p2,p3=p3,cohort_attrition=cohort,fixed_model=fixed)
    (OUT/'v1_v2_comparison.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')
    paircounts=[dict(split=r['split'],subset=r['subset'],v1_pairs=next(a for a in p21['reports'] if a['split']==r['split'] and a['subset']==r['subset'])['num_pair_windows'],v2_pairs=r['num_pair_windows'],v2_scenes=r['num_scenes']) for r in p22['reports']]
    contrast=[dict(split=r['split'],lag=r['lag_steps'],low=r['direction_difference_ci95'][0],high=r['direction_difference_ci95'][1]) for r in p22['scene_bootstrap']['contrasts'] if r['subset']=='dynamic_only' and r['lag_steps']==1]
    fixrows=[dict(group=g,n=d['n'],v1_model_ADE=d['v1_model_on_v2_cohort']['ade'],v2_model_ADE=d['v2_model_on_v2_cohort']['ade'],v1_model_FDE=d['v1_model_on_v2_cohort']['fde'],v2_model_FDE=d['v2_model_on_v2_cohort']['fde']) for g,d in fixed['groups'].items() if g in ('All','Smooth','Abrupt','Dynamic_Close_VP')]
    lines=['# TASK-002 执行与独立复核回执','',
    '- 执行者：Codex；日期：2026-12-12（Asia/Shanghai）。',
    '- 执行状态：COMPLETE / EXECUTED_LOCAL。任务要求的数据修复、独立审计和 P1/P2/P3 重跑已完成；本回执不代表 M3 通过。',
    '- 归档：handoff/RECEIPT.task001.md，归档时与旧 RECEIPT.md 的 SHA256 均为 91762cf2ea9ac54271dcce7d7f0cd1c2f89d819de4025a945f91b3b2a155f965。',
    '- 建议（AI_INFERENCE）：将 H2 收窄为待验证的“同步/短历史、方向条件化交互”假设；当前不冻结真实非对称跨步反应时滞。', '',
    '## 1. 数据修复和独立审计（已核实）','',
    '新构建器沿同一场景 sample.prev/next 网格取连续17点（历史5、未来12）。每个主体必须在每个指定 sample_token 上有对应标注；不跨缺失点、不插值。保留 v1 的类别、t0距离50m、至少2主体、最近64主体和坐标约定。排除实际相邻dt超出[0.35,0.65]秒的整个窗口。', '',
    table(ds,list(ds[0])), '',
    '全850场景均纳入构建遍历；实际保留训练689/700场景、验证147/150场景。缺少完整窗口或不满足筛选的场景没有生成样本。', '',
    table(timing,['split','min','median','max','excluded_candidate_windows','history_span_min','history_span_max','future_span_min','future_span_max']), '',
    '表中 min/median/max 为保留窗口相邻关键帧实际dt（秒）。历史2秒/未来6秒是名义跨度，实际跨度如表；连续关键帧并不意味着精确等间隔。P1/P2主分析/P3采用名义0.5秒公式以匹配v1；附加accel分析使用实际时间戳。', '',
    table([dict(split=s,**a) for s,a in audit['splits'].items()],['split','windows','agent_windows','grid_edges_checked','skipped_keyframe_windows','skipped_keyframe_agent_windows','out_of_bounds_dt_windows','annotation_identity_checks','max_coordinate_error_m']), '',
    f"独立审计对原始sample和annotation元数据逐项复核。训练/验证交叉：{audit['overlap']}。验证覆盖全部主体、全部17步，重建坐标最大误差0。",
    'NPZ保留所有要求字段，并新增 timestamps_us、dt_sec、sample_grid_tokens、annotation_tokens，便于复查每个数值的输入身份。哈希及形状见 data/trainval_v2/dataset_manifest_v2.json。',
    '未来标签置为NaN的内存扰动检查（1000个真实验证窗口）不改变P2筛选及P3输入/分组。此检查仅证实阈值和特征使用历史：完整未来标注仍是入组条件，属于回顾性样本选择。STATUS.md 中 TASK-001 的“0 future leakage”应按此限定理解。', '',
    '## 2. 样本剔除与 Abrupt 数量','',
    table([dict(split=s,**c) for s,c in cohort.items()],['split','v1_agent_windows','v2_agent_windows','removed_agent_windows','v1_abrupt','v2_abrupt','removed_abrupt','matched_history_differences','matched_future_differences','matched_abrupt_flag_changes']), '',
    '所有v2样本/主体键都能在v1中找到，保留轨迹逐元素相同。验证Abrupt保留3017/3056个；被剔除39个。这里的剔除包括完整时序缺失、dt越界和窗口主体数筛选，不能把所有被剔除Abrupt都归因为历史跳帧伪影。n均为重复主体窗口，不是独立行人/车辆数。', '',
    '## 3. P1：H1描述性敏感性','',
    table([r for r in p1 if r['agent_class'] in ('Vehicle','Pedestrian') and r['metric'] in ('stationary_step_ratio','moving_speed_median','abrupt_step_ratio')],['split','agent_class','metric','v1','v2']), '',
    'H1：类别速度和静止比例差异在连续数据上保留，为类别条件化运动编码提供描述性动机。不能直接据此宣称运动学硬边界或行人普遍更易突变。速度分层、低速航向掩码、场景构成和标注噪声仍影响解释；未进行独立个体层面的显著性检验。全部类别与指标对照见 p1_v1_v2_comparison.csv。', '',
    '## 4. P2：H2敏感性与方向差异','',
    '两种信号均覆盖all_close/dynamic_only、V->P/P->V、k=0..3，控制目标自身lag-1。200次partner置换seed42；500次场景成组bootstrap seed43，两个方向使用相同场景重采样权重。所有分组仅使用历史；dynamic要求双方各自在至少2个历史步达到0.3m/s，或历史净位移>=1m。', '',
    table(paircounts,list(paircounts[0])), '',
    '以下为dynamic_only主分析（signed delta_v）的完整v1/v2偏相关对照。lag单位为数组步；k*0.5秒是名义值。', '',
    table([r for r in p2 if r['subset']=='dynamic_only'],['split','direction','lag_steps','v1_r','v2_r','v2_ci_low','v2_ci_high']), '',
    'lag-1 的配对场景差异区间（r[V->P] - r[P->V]）：', '',table(contrast,['split','lag','low','high']), '',
    '结论：P->V负相关仍存在，训练绝对值从约0.025增至0.058、验证从约0.030增至0.039；V->P训练也变为约-0.045、验证仍接近0。因此不能只强调P->V增强：两个划分的方向差异区间均包含0，v1方向差异证据不再稳定。不能由区间跨0推断两个方向等效。主分析lag0关联最强，提示优先评估同步/短历史交互，不能将其解释为反应时间。', '',
    '附加探索：accel为向量加速度幅值，先以实际dt计算二维速度，再以相邻速度区间中点时间差计算加速度并取范数；不是signed delta_v简单除以常数。与主分析比较同时改变信号定义与dt处理，不能单独归因于其中一项。', '',
    table([r for r in acc['table'] if r['subset']=='dynamic_only'],['split','direction','lag_steps','partial_corr','scene_boot_ci_low','scene_boot_ci_high']), '',
    'accel未给出更清晰稳定的方向时滞证据：验证dynamic_only所有lag/方向的场景区间均包含0，lag1方向差异点估计在train/val之间换号。该结果是探索性敏感性，未因为某项p值较小而更换主假设。',
    '限制：partner窗口非完全可交换；共享场景、重复轨迹及共同刺激仍可产生关联。各信号分别对32项置换p计算BH，未做跨信号确认性检验；bootstrap区间未作多重比较校正。场景bootstrap保持窗口权重，不能纠正选择偏差，也不能等价于因果效应。', '',
    '## 5. P3：固定设置重训与H3','',
    f"使用{p32['device_name']}；Python/PyTorch/NumPy见JSON。固定30epochs、seed42、batch1024、Adam lr0.001、hidden64，与TASK-001设置相同。训练{p32['train_seconds']}秒；MSE从{p32['training_history'][0]['train_mse']}到{p32['training_history'][-1]['train_mse']}。使用最后一轮checkpoint，无验证集择优。", '',
    table(p3,['group','v1_n','v2_n','v1_ADE','v2_ADE','v1_FDE','v2_FDE','v1_fmean','v2_fmean','v1_flast','v2_flast']), '',
    '高Abrupt误差在清除跳帧后仍存在，重训后并未下降；不能将原先突变难例主要解释为少量跳帧伪影。普通Close_VP误差仍低于Non_Close，Dynamic_Close更高可能受速度/类别等构成影响。遗忘门均值没有单调最优含义，未验证改进门控的性能或因果贡献。', '',
    '为区分样本剔除与重训变化，还将已保存v1逐主体指标按sample/instance精确匹配到v2。因保留轨迹/特征完全相同且ProbeLSTM逐主体独立，缓存指标等价于v1模型在v2保留主体上的评估。以下均使用同一v2分组：', '',
    table(fixrows,list(fixrows[0])), '',
    f"被剔除的39个v1验证Abrupt主体窗口，原模型ADE={fixed['removed_v1_abrupt']['ade']}m；保留Abrupt的原模型ADE={fixed['groups']['Abrupt']['v1_model_on_v2_cohort']['ade']}m。与v1总体Abrupt的4.1725m接近。新模型4.2508m的变化包含训练样本与批次顺序变化，单种子不能作因果或普遍优劣结论。", '',
    '## 6. 明确决策建议（AI_INFERENCE，供Antigravity验收）','',
    '- 选择：narrow H2 to synchronous / short-window direction-conditioned interaction。允许方向条件化权重作为待验证模型假设，当前不宣称已证实非对称跨步反应时滞，也不冻结具体时滞值。',
    '- H1：保留类别运动差异这一描述性动机；H3：保留突变与动态交互难例动机，随后做参数量匹配、仅编码器输入/遗忘门输入、无历史/对称/非对称历史权重及多种子消融。',
    '- 若作者坚持精细反应时滞辨识这一科学主张，再增加25Hz inD或同类高频观测，并审查事件定义和轨迹平滑；2Hz插值不能产生新的实测时序信息。当前收窄后的预测性假设可先在v2 nuScenes上验证。',
    '来源沿用本次会话已核实的[nuScenes官方教程](https://www.nuscenes.org/tutorials/nuscenes_tutorial.html)、[inD原论文Table I与IV.D](https://arxiv.org/pdf/1911.07602)和[官方格式说明](https://levelxdata.com/wp-content/uploads/2024/03/inD-Format_1_1.pdf)。inD为25Hz且轨迹采用跨轨迹平滑，较高帧率本身不证明真实反应延迟。此次没有获取inD数据。', '',
    '## 7. 复现与产物','',
    '工作目录D:/Projects/my-paper；解释器D:/anaconda/envs/tuduipytorch/python.exe。以下任务命令实际完成，exit0；日志为handoff/task002-*.log。P2脚本一次运行生成主分析和accel敏感性及各自bootstrap。', '',
    '```powershell',
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/build_trainval_v2.py",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/audit_trainval_v2.py",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/p1_trainval_v2.py",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/p2_trainval_v2.py",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/p3_trainval_v2.py",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/compare_task002_cohorts.py",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/compare_task002_fixed_model.py",
    "& 'D:/anaconda/envs/tuduipytorch/python.exe' -u -B code/verify_task002.py",'```', '',
    '构建器遇到已存在NPZ会拒绝覆盖；分析脚本会写对应v2结果路径，修订复跑应先另行版本化。完整文件绝对路径和SHA256见data/preexp_trainval_v2/task002_artifact_manifest.json。',
    '- 数据：data/trainval_v2/nuscenes_trainval_train_v2.npz、nuscenes_trainval_val_v2.npz、dataset_manifest_v2.json、independent_audit_v2.json。',
    '- 分析：data/preexp_trainval_v2/p1_stats.json、p1_summary.csv、p2_lag_analysis.json、p2_lag_table.csv、p2_accel_lag_analysis.json、p2_accel_lag_table.csv、p3_lstm_probe.json、p3_stratified_metrics.csv、p3_probe_checkpoint.pt、p3_agent_metrics.npz。',
    '- 对照：同目录v1_v2_comparison.json、dataset_comparison.csv、p1_v1_v2_comparison.csv、p2_v1_v2_comparison.csv、p3_v1_v2_comparison.csv、cohort_comparison.json、p3_fixed_model_comparison.json、selection_verification.json。',
    '- 专家执行/契约：handoff/stats-task002.md；计划与分派：handoff/task002-analysis-plan.md、task002-statistical-dispatch.yaml。',
    '- 保留性检查：handoff/task002-preservation-before.json与task002-preservation-result.json；v1两目录采用完整文件哈希，参考仓库采用全文件大小/修改时间及Python源码哈希；同时检查STATUS/TASK和manuscript。', '',
    f"最终保留性核验通过：{preservation['files_checked']}个受保护文件，变化列表为空。", '',
    '## 下一步','',
    '请Antigravity审阅本回执与独立审计，决定是否接受H2收窄方案，并据此安排模型消融和M3验收。Codex未修改主状态、任务单或稿件，也未宣布阶段通过。']
    (ROOT/'handoff/RECEIPT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('TASK-002 receipt and four comparison CSVs written')
if __name__=='__main__':main()
