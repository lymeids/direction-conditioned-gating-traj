"""Compose the TASK-004 handoff from audited local artifacts."""
from guard_m5 import ROOT,OUT,sha
import json
import csv

HAND = ROOT/'handoff'
dest = HAND/'RECEIPT.md'
archive = HAND/'RECEIPT.task003.md'
assert sha(dest)==sha(archive)==json.loads((OUT/'protected_before.json').read_text())['handoff/RECEIPT.task003.md']
assert sha(OUT/'protected_before.json')==sha(OUT/'protected_after.json')
s = json.loads((OUT/'m5_summary.json').read_text())
audit = json.loads((OUT/'verification.json').read_text())
assert audit['summary_sha256']==sha(OUT/'m5_summary.json')
models = s['models']
groups = list(models['CV']['metrics'])
L = []
add = L.append


def pm(r,k,scale=1.):
    a,b = r[k+'_mean'],r[k+'_sd']
    return f'{a*scale:.5f}'+('' if b is None else f' ± {b*scale:.5f}')


def tr(*cells):
    add('| '+' | '.join(map(str,cells))+' |')


def header(*cols):
    tr(*cols)
    tr(*['---']*len(cols))


add(f"""# TASK-004 执行回执 · M5 受控消融

2026-12-20 · Codex → Antigravity · EXECUTED_LOCAL。仅提交阶段验收证据，未改 STATUS、TASK、manuscript 或方法图。原回执已在训练前逐字节归档到 [RECEIPT.task003.md](RECEIPT.task003.md)，SHA-256 为 {sha(archive)}。

## 结论与证据边界

**同为 25,264 个参数，OutputGate 的 12 步 All ADE 与 FDE 均低于 HAD_LSTM。** 逐主体窗口加权下，HAD_LSTM 的 ADE 比 OutputGate 高 0.01454 m，较 InputConcat 低 0.03648 m。场景等权结果方向一致。现有数据不支持“方向条件化遗忘门优于输出门”的主张。相对对称交互和参数匹配标准模型的区间均跨零，不能据此认定等效。短历史变体的误差和推理耗时均高于同步 HAD_LSTM。上述结果只覆盖本批内部消融，未纳入第二批外部方法。

## 训练、分割与选模

使用 trainval_v2 连续关键帧 5→12。核对两个 NPZ 的 manifest SHA-256。将 689 个训练 scene_token 排序后用 NumPy default_rng(42) 打乱，前 69 个分给 dev。各分区的场景、中心 sample、完整 17 帧 sample grid、实例 ID 在三组两两间均为 0 交集，已从 NPZ 独立重建验证。分区明细在 [split_manifest.json](../data/m5_formal/split_manifest.json)。

""")
header('分区','场景','窗口','有效主体窗口')
for name,r in json.loads((OUT/'split_manifest.json').read_text())['partitions'].items():
    tr(name,len(r['scenes']),r['windows'],r['agents'])
add("""
沿用 M4 原型、掩码和历史分组，仅送入历史位置、有效位、类型与前四段 dt。每个模型重新初始化，42、43、44 三个种子，每轮按 seed × 1000 + epoch 重排窗口。每批 64 窗口，尾批保留，Adam 0.001，损失为有效主体 12 × 2 坐标均方误差。每轮末在 dev 计算 12 步 All ADE。完整跑满 30 轮，取最早最小值，随后只评估一次所选权重，另报末轮敏感性，若重合则复用。CV 无训练，确定性运行一次。M5 不据 val 选模，前期预实验和冒烟已使用同源 val，不能将其描述成项目从未接触的外部盲测集。

训练主进程 exit 0，日志共 630 条训练轮次。每次训练的 runs/<模型>_<种子>.last.pt 保存模型、优化器、轮次历史及当前最佳快照，.best.pt 保存选中权重，.npz 保存窗口顺序和有效槽位顺序展开的 t0 相对偏移、12 步误差、分组掩码和 5 步隐单元平均遗忘门。JSON 为完成标志并含校验值。相同命令可恢复中断轮次，已完成项检查哈希后跳过。固定种子不保证跨设备逐位一致。

## 主结果

按有效主体窗口加权。三种子均值 ± 样本标准差，单次 CV 无标准差。距离单位 m，推理单位 ms。耗时在 RTX 4060 Laptop 上取 val 第一批，CUDA Event 预热 3 次后 10 次前向平均，未含数据搬运。单批计时易受负载与频率影响。末轮列仅用于敏感性核对。

""")
header('模型','最佳轮次 42/43/44','参数','批推理 ms','All ADE12','All FDE12','末轮 ADE12')
for name,m in models.items():
    a=m['metrics']['All']['12']
    last=next((r for r in s['last_epoch'] if r['model']==name and r['group']=='All' and r['h']==12),None)
    tr(name,'/'.join(map(str,m['selected'])) if last else '—',m['params'],pm(m,'ms'),pm(a,'ADE'),pm(a,'FDE'),pm(last,'ADE') if last else '—')
add("""
末轮仍为 OutputGate 误差更低。参数匹配范围只适用于 Matched 及其后的可比模型，原始 Standard 的参数量比 HAD 少约 6.43%。[主表](../data/m5_formal/m5_main_table.csv) 给出 All 四个跨度。[分层总表](../data/m5_formal/m5_horizon_breakdown.csv) 含 8 × 6 × 4 共 192 行，另附各组内非空场景等权 ADE/FDE 敏感性。[末轮表](../data/m5_formal/m5_last_epoch.csv) 含 168 行。[汇总 JSON](../data/m5_formal/m5_summary.json) 保留逐种子值。

### 12 步分层 ADE（m）

""")
header('模型',*[f"{k} (n={models['CV']['metrics'][g]['12']['n']})" for k,g in zip(['车辆','行人','平稳','突变','动态近距 V-P'],groups[1:])])
for name,m in models.items():
    tr(name,*[pm(m['metrics'][g]['12'],'ADE') for g in groups[1:]])
add("""
突变按历史名义半秒速度跳变 >1 m/s，动态近距车人沿用 TASK-002 掩码。各层有交叉，禁止把 n 相加作为独立样本。HAD 在突变与动态近距组的 ADE 均略高于 OutputGate。突变组也没有优于 InputConcat，难例优势缺少一致支持。

### 场景配对差值

12 步 All 误差先在各场景内按主体窗口和三个种子取均值，再让 147 个场景等权。Δ = 对照 − HAD，正值有利于 HAD。用 default_rng(43) 共同有放回抽场景，每次抽 147 个，500 次均值的 2.5% 与 97.5% 分位数为区间端点。未按滑窗独立抽样。

""")
header('对照','ΔADE (m)','95% 区间 (m)','HAD 误差较低的场景')
for r in s['paired']:
    tr(r['baseline'],f"{r['delta_ADE_m']:+.6f}",f"[{r['lo95']:+.6f}, {r['hi95']:+.6f}]",f"{r['had_wins']}/147")
add("""
[配对结果](../data/m5_formal/m5_paired_scene_stats.csv) · [场景均值](../data/m5_formal/m5_scene_ade12.csv)。场景独立是假设，场景内允许滑窗相关。区间以三个已训练种子为条件，未覆盖重新训练或切分带来的全部变异。五个区间未经多重比较校正，按探索性边际区间解读，500 次重采样的端点也有 Monte Carlo 误差。未执行额外假设检验。

## 物理代理

车辆共 28,435 个主体窗口、341,220 帧。以末个真实历史间隔计算 t0 速度，所有模型与 GT 在未来名义 0.5 s 网格计算。速度 >30 m/s、矢量加速度模长 >8 m/s²，或前后速度均 ≥1.5 m/s 且航向改变 >45°，任意满足即越界。窗口列为车辆 12 帧至少一次越界。预测偏移加回各主体 t0 位置后比较同窗无序对，车、人、骑行者半径分别 1.0、0.3、0.5 m，任一步距离严格小于半径和记一次。全部 320,659 对窗口，V-P 79,337，V-V 184,403。

下表为百分比。原始 [物理表](../data/m5_formal/m5_physical_metrics.csv) 用 0 到 1 比例，另含逐步、分量、受影响主体和窗口统计。

""")
header('轨迹','越界帧 %','越界车辆窗口 %','全部对 %','V-P %','V-V %')
for r in s['physical']:
    tr(r['model'],*[pm(r,k,100) for k in ['kin_frame','kin_window','pair_all','pair_vp','pair_vv']])
add("""
GT 也有阈值触发。低越界可能源于预测过于平滑，CV 零越界仍有较高圆形重叠率。HAD 的全部对及 V-P 触发率高于 GT 和 OutputGate。中心点圆形近似缺少车身尺寸与朝向，不能解释为真实车身碰撞或道路安全结论。

## 结果图及审核

已由 matplotlib 读取真实输出直接渲染，随附同名矢量 PDF。各图预览经人工目视检查。PNG 分辨率、文件完整性、输入和输出哈希、绘图区域与案例选择另行检查。静态检查仅提示须复核执行与数据来源，未检出模拟或图像生成路径。图例顺序与模型映射、源脚本 SHA-256、文件路径、绘图日志见 [figure_traceability.json](../data/m5_formal/figure_traceability.json)。未插入文稿，待作者审阅，未按特定期刊版面验收。

- [R1](../figures/m5/fig_r1_model_comparison.png) · 3900 × 1590。分组柱高为 ADE12，白点为各次训练，误差线为 ±1 样本 SD，右图比较参数量与 ADE，CV 标作水平参照。
- [R2](../figures/m5/fig_r2_horizon_breakdown.png) · 3540 × 2310。各点为同一 12 步预测的前 3、4、6、12 步累计 ADE。初版共享纵轴截断了难例曲线，已改为各面板从零起的独立纵轴，重绘并核验全部端点。部分模型线条接近，精确差值以 CSV 为准。
- [R3](../figures/m5/fig_r3_training_curves_and_gates.png) · 3690 × 2430。seed 42 训练中及轮末 dev 的坐标 MSE 采用对数轴。每个主体窗口先跨隐单元和五步历史求平均，箱体为四分位距，线为中位数，须到第 5 与 95 百分位，隐藏须外散点。仅作描述，不能据此推断门值变化的因果作用。
- [R4](../figures/m5/fig_r4_qualitative_cases.png) · 3300 × 2610。seed 42，顺序为突变、动态近距车人，各按 OutputGate − HAD 的 ADE 正负分层，排除精确平局，取最接近层内中位差者，同距按展平索引，跳过已用场景。坐标原点为最后观测，等比例显示，面板范围独立。[案例 token 和误差](../data/m5_formal/case_selection.json) 可供定位。固定选例不估计总体胜率。

""")
header('面板','窗口 / 槽位（从 0）','候选数','CV ADE','OutputGate ADE','HAD ADE','Δ (m)')
for r in json.loads((OUT/'case_selection.json').read_text()):
    tr(r['panel'],f"{r['window']} / {r['slot']}",r['eligible'],*[f'{v:.5f}' for v in r['ADE'].values()],f"{r['delta']:+.5f}")
add(f"""
A 相对 OutputGate 有改善，CV 仍更低。B 与 D 显示相对退化，D 两个学习模型均有较大偏差。C 为行人案例，HAD 的相对改善未推广到整个动态近距车人组。

## 复核与复现

[预先记录的口径](../data/m5_formal/analysis_plan.md) · [执行记录](../data/m5_formal/execution-record.yaml) · [独立复核](../data/m5_formal/verification.json)。Python 3.10.20，PyTorch 2.5.1，CUDA 12.4，NumPy 1.26.4，matplotlib 3.7.5。项目根目录下用 D:/anaconda/envs/tuduipytorch/python.exe -B -u 依次执行下列脚本，均 exit 0。

""")
header('脚本与参数','记录或输出')
for command,log in [('guard_m5.py --before','../data/m5_formal/protected_before.json'),('run_m5_formal.py','task004-train.log'),('test_had_suite.py','task004-tests.log'),('eval_m5_formal.py','task004-eval.log'),('verify_m5.py','task004-verify.log'),('plot_m5_results.py','task004-plot.log'),('check_m5_figures.py','task004-figure-qa.log'),('guard_m5.py','task004-protected.log')]:
    tr('code/'+command,f'[{log.split("/")[-1]}]({log})')
add(f"""
首次快照为只建一次，已有快照时直接执行末尾比对。训练与测试日志分别记录完整训练、四项原型测试通过。独立复核采用 TASK-002 分组，复算全部 ADE/FDE 均值与 SD、末轮汇总、场景等权敏感性和五组重采样。检查 21 组最优轮次、Adam 步数、权重可载入性与 630 条记录，未重复用 val 挑选或重跑模型。逐主体误差重汇总最大偏差 {audit['worst_aggregate_m']:.3g} m，预测偏移重算逐点距离最大偏差 {audit['worst_point_m']:.6g} m。独立枚举同窗主体对并按航向展开复算 23 套轨迹的主要代理率。图件 QA 从原始位置和既有分层独立复选 4 个案例。统计执行记录校验 PASS。

保护快照前后一致。data/trainval、trainval_v2、m4_smoke、manuscript 核对路径、大小、修改时间与内容 SHA-256。外部 third_week 共 24,968 项核对路径、大小与修改时间，另核对 Python 文件内容，未全量哈希外部非代码文件。原 M4 模块、AGENTS、STATUS、TASK 和归档回执均核对 SHA-256。快照文件为 data/m5_formal/protected_before.json 与 protected_after.json。

## 专家交接记录
""")
for skill,out,checks in [('statistical-reporting','[data/m5_formal/m5_summary.json, data/m5_formal/execution-record.yaml, data/m5_formal/verification.json]','[scene_disjoint, dev_selection, independent_recalculation, proxy_checks]'),('scientific-figures','[figures/m5, data/m5_formal/figure_traceability.json, data/m5_formal/case_selection.json]','[data_mapping, source_preflight, visual_review, export_validation, case_reselection]')]:
    add(f"""~~~yaml
contract_version: "1.0"
expert_skill: sci-skills-{skill}
project_id: null
paper_family: M
stage_id: M5
task_id: TASK-004
task_status: COMPLETE
inputs_reviewed: [handoff/TASK.md, manuscript/m5-validation-plan.md, data/trainval_v2, data/m5_formal/runs]
outputs: {out}
evidence_status: [VERIFIED_USER_MATERIAL, EXECUTED_LOCAL]
assumptions: [scene_independence, nominal_future_grid, exploratory_intervals]
author_input_needed: []
manual_actions: []
quality_checks: {checks}
conflicts: []
conflict_resolution_status: NOT_REQUIRED
merge_permission: orchestrator_only
recommended_next_action: "Antigravity review of TASK-004 evidence and claim scope"
stage_acceptance_recommendation: NOT_ASSESSED
~~~
""")
add('建议 Antigravity 在 M5 验收时按 OutputGate 领先的结果审查核心主张。')
tmp = dest.with_suffix('.task004.tmp')
tmp.write_text('\n'.join(L)+'\n',encoding='utf8')
tmp.replace(dest)
print(dest,sha(dest))
