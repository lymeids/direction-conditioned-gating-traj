"""TASK-005 one-time handoff. Fail closed if the previous receipt changed."""
import json
import re
from guard_m5_ablation import OUT,FORMAL,ROOT,ARCHIVE,sha

dest = ROOT/'handoff/RECEIPT.md'
assert sha(dest)==sha(ARCHIVE)==json.loads((OUT/'protected_before.json').read_text())['handoff/RECEIPT.task004.md']
assert sha(OUT/'protected_before.json')==sha(OUT/'protected_after.json')
report = json.loads((OUT/'verification.json').read_text())
fig = json.loads((OUT/'figure_traceability.json').read_text())
assert all(sha(ROOT/k)==v for k,v in {**fig['inputs'],**fig['outputs']}.items())
assert sha(OUT/'m5_combined_summary.json')==report['summary_sha256']
s = json.loads((OUT/'m5_combined_summary.json').read_text())
models = s['models']
new = list(models)[-3:]
focused = ['LSTM_OutputGate','HAD_LSTM',*new]
lines = []
add = lines.append


def row(*fields):
    add('| '+' | '.join(str(f) for f in fields)+' |')


def table(*headers):
    add('')
    row(*headers)
    row(*['---']*len(headers))


def pm(obj,key,scale=1):
    m,d = obj[key+'_mean'],obj[key+'_sd']
    return f'{m*scale:.5f}'+('' if d is None else f' ± {d*scale:.5f}')


def a12(name,g='All'):
    return models[name]['metrics'][g]['12']


add(f"""# TASK-005 执行回执 · M5 门控消融

2026-12-20 · Codex → Antigravity · EXECUTED_LOCAL

训练前已归档 [TASK-004 回执](RECEIPT.task004.md)，与原件 SHA-256 一致，值为 {sha(ARCHIVE)}。未修改手稿、任务书、阶段记录、原训练结果或已确认的 R1–R4。以下供主线验收，未推进阶段。

## 核心判断

1. **本轮支持在输出门中使用有序类别对权重。** 12 步 All ADE 按主体窗口加权时，LSTM_OutputGate 为 1.02306 m，OutputGate_Sym 为 1.05522 m。按场景等权，方向条件化版本低 0.03272 m，147 个场景中有 117 个误差更低。两者仍有 64 个参数的差异，消融只涉及交互权重的类型共享方式，不能把结果外推成一般性的因果机制。
2. **解耦双门有竞争力，但证据不足以认定它优于输出门。** 两者均为 25,264 参数。按主体窗口加权，Decoupled_DualGate 的 ADE 高 0.00571 m。按场景等权，它低 0.00090 m，配对区间跨零，只有 60/147 个场景误差更低。不同场景的有效主体数和差值幅度不同，两个加权口径的排序可以反转。未做等效性检验。相对 HAD_LSTM 与参数匹配标准模型，解耦双门的两个场景差值区间均在零以上。
3. **全量双门没有带来增益。** BothGates 相对 OutputGate 和 HAD_LSTM 的场景差值区间均低于零。隐藏层从 64 调整到 63，参数量增加约 1.22%，不宜把全部差异归因为双门路由本身。
4. 当前 11 个模型中，按主体窗口加权的 12 步 All ADE、FDE 最低者均为 LSTM_OutputGate。训练末轮的 All ADE 仍是它最低。没有证据支持遗忘门独调、解耦双门或全量双门在总体精度上稳定超过它。

## 实现与前置测试

[变体代码](../code/m5_ablation_models.py) 复用原 Interaction、历史特征和递推结构。所有投影在 sigmoid 之前相加，不带偏置。m 为 8 维本体运动编码，z 为 8 维同步交互编码。""")
table('变体','门控路径','隐藏维数','参数','相对 25,264')
for name,route,h in zip(new,['共享一个类别对权重向量，拼接 m 与 z 后仅调制 o',
                             '独立 8→64 投影，m 仅调制 f，方向条件化 z 仅调制 o',
                             '完整拼接量经 16→126 投影后按 f、o 分为两半'],[64,64,63]):
    n = models[name]['params']
    row(name,route,h,f'{n:,}',f'{(n/25264-1)*100:+.4f}%')
add("""
BothGates 在允许的 62 和 63 中选参数量更接近目标的 63。OutputGate_Sym 保留类别编码和相对几何，只有方向权重共享，整体消息仍可受相对位置与类别影响。

[单元测试](../code/test_m5_ablation.py) 在训练前执行，4/4 通过，exit 0。未来轨迹与未来 dt 置为 NaN，输出和历史分层不变。扰动各个历史后缀，检查前缀隐藏状态与遗忘门。污染无效槽位并置换槽位，最大差 4.47×10⁻⁸。核对精确参数、±5% 限制、权重表规模、分支输入隔离及所有可训练参数梯度非空、有限且有非零分量。前两项涉及数据和掩码的通用检查沿用 M4 测试逻辑。[测试日志](task005-tests.log)

## 训练协议与可复现性

[固定方案](../data/m5_ablation/analysis_plan.md) · [原划分](../data/m5_formal/split_manifest.json) · [逐字节副本](../data/m5_ablation/split_manifest.json) · [执行记录](../data/m5_ablation/execution-record.yaml)

使用 trainval_v2 的 5 帧历史预测 12 步。原划分与副本 SHA-256 均为 """+sha(FORMAL/'split_manifest.json')+"""。复算全部成员并与清单核对。fit_train / dev / val 分别为 620 / 69 / 147 场景，13,980 / 1,576 / 3,293 窗口，187,900 / 23,699 / 38,879 个有效主体窗口。两两之间 scene、中心 sample、完整 sample grid 及 instance 交集全部为 0。

原训练循环仅在进程内替换模型构造器与输出路径，原文件不变。种子 42、43、44，打乱种子为 seed × 1000 + epoch，每批 64 窗口，Adam 0.001，损失为有效主体 12 × 2 坐标 MSE。每轮评估 dev，跑满 30 轮，取最早的最低 12 步 All ADE。仅在选定后评估 val，末轮单列，若重合则复用。新训练 9 次共 270 轮，exit 0。已在 TASK-004 结果基础上设计本轮扩展，同一 val 不构成全新外部确认集。

[9 组运行文件](../data/m5_ablation/runs/) 共 36 个，按模型和种子保存 .json、.last.pt、.best.pt 及 .npz。含每轮损失与 dev ADE、优化器和权重、逐有效主体偏移预测、逐步误差、分组和遗忘门。复用 TASK-004 只读 8 模型记录，重建旧指标与旧物理率后逐项比对。设备 RTX 4060 Laptop，Python 3.10.20，PyTorch 2.5.1，CUDA 12.4，NumPy 1.26.4，matplotlib 3.7.5。固定种子不保证跨硬件逐位一致。

## 合并主表

距离为米。前 12 步累计 ADE 和第 12 步 FDE 采用主体窗口加权，三种子均值 ± 样本标准差。CV 确定性运行一次。场景列先按各场景内有效主体求均值，再对场景等权。单批推理 ms 采用 CUDA Event，首批预热 3 次，计时 10 次前向，未含数据拷贝。批间运行负载可能变化。""")
table('模型','最佳轮次 42/43/44','参数','ms','ADE12','FDE12','场景等权 ADE','末轮 ADE')
for name,m in models.items():
    last=next((r for r in s['last_epoch'] if r['model']==name and r['group']=='All' and r['h']==12),None)
    row(name,'/'.join(map(str,m['selected'])) if last else '—',m['params'],pm(m,'ms'),pm(a12(name),'ADE'),
        pm(a12(name),'FDE'),pm(a12(name),'scene_ADE'),pm(last,'ADE') if last else '—')
add("""
[完整汇总 JSON](../data/m5_ablation/m5_combined_summary.json) · [全体四跨度 44 行](../data/m5_ablation/m5_combined_main_table.csv) · [全部分层 264 行](../data/m5_ablation/m5_combined_horizon_breakdown.csv) · [末轮敏感性 240 行](../data/m5_ablation/m5_combined_last_epoch.csv)

### 逐种子与难例核对

下表均为 12 步 ADE。种子列为 All，其余为分层均值 ± SD。突变来自历史速度跳变 >1 m/s，动态近距车人沿用 TASK-002 定义，非互斥分组不累加样本数。""")
table('模型','42','43','44','车辆 n=28,435','行人 n=9,170','平稳 n=35,862','突变 n=3,017','动态近距 V-P n=2,125')
for name in focused:
    row(name,*[f'{v:.6f}' for v in a12(name)['by_run']['ADE']],
        *[pm(a12(name,g),'ADE') for g in list(models[name]['metrics'])[1:]])
add("""
解耦双门在 42、43 上略低于 OutputGate，44 上高约 0.02049 m，足以改变三次运行均值。突变组的 ADE 略低，动态近距车人组略高。以上为描述性观察，没有分层优越性检验。

## 场景成组配对

目标和对照的逐主体 ADE 在每个场景内跨窗口及三个种子取平均。Δ 为对照减目标，正值表示目标误差更低。147 个场景等权，NumPy default_rng(43) 生成 500 组共享抽样，每组有放回抽 147 个完整场景，报告均值的 2.5% 与 97.5% 分位点。""")
table('目标','对照','ΔADE (m)','95% 区间 (m)','目标误差更低')
for r in s['paired']:
    row(r['target'],r['baseline'],f"{r['delta_ADE_m']:+.6f}",f"[{r['lo95']:+.6f}, {r['hi95']:+.6f}]",f"{r['target_wins']}/147")
add("""
[配对统计](../data/m5_ablation/m5_combined_paired_scene_stats.csv) · [147 场景均值](../data/m5_ablation/m5_combined_scene_ade12.csv)。假设场景间独立，容许场景内滑窗相关。六个区间是未经多重校正的探索性边际区间，以三个已训练种子和当前划分为条件，有限重复带来端点误差。未将滑窗或训练次数当成独立场景，未据此推断等效性或给出因果结论。

## 物理代理

下表为百分比，原始 [物理表](../data/m5_ablation/m5_combined_physical_metrics.csv) 为比例，另含逐步越界率、各分量与受影响主体和窗口比例。历史末段用实测 dt，未来全体含 GT 用名义 0.5 s。车辆速度 >30 m/s、矢量加速度模长 >8 m/s² 或相邻速度均 ≥1.5 m/s 时航向改变 >45°，任一触发算越界。逐帧分母 341,220，窗口分母 28,435。各主体偏移加回自身 t0，车、人、骑行者半径 1.0、0.3、0.5 m。同窗无序对任一步中心距严格小于半径和记一次。全部 320,659、V-P 79,337、V-V 184,403 对窗口。""")
table('轨迹','越界帧 %','越界车辆窗口 %','全部对 %','V-P %','V-V %')
for r in s['physical']:
    row(r['model'],*[pm(r,k,100) for k in ['kin_frame','kin_window','pair_all','pair_vp','pair_vv']])
add("""
三个新增变体的全部对触发率均高于 OutputGate 与 GT。GT 亦可触发越界，平滑预测可能压低越界率。圆形距离代理不含真实车身尺寸与朝向，不能解释为实际碰撞率或安全优势。

## 扩展 R1 与质量核验

[PNG](../figures/m5_ablation/fig_r1_extended_gate_comparison.png) · [PDF](../figures/m5_ablation/fig_r1_extended_gate_comparison.pdf) · [来源与映射](../data/m5_ablation/figure_traceability.json)

使用合并汇总和验证记录绘制，沿用已确认的 R1 风格。A 为 All、Smooth、Abrupt、Dynamic Close V-P 的 ADE12，白点为单个种子，误差线为 ±1 样本标准差。B 为参数量与 All ADE，CV 为零参数参照。同参数点保留真实横坐标，邻近标记有重叠，内表列出按均值排序的数值。原图件未替换。独立审阅后方可入稿。

PNG 4740 × 1860，300 dpi。已查轴界、图例、单位、数据映射、输入与导出哈希，目视核对 PNG 预览与 PDF 渲染。静态源码检查只提示须验证执行与数据追溯。环境缺少 pypdf 和 pdffonts，改用 pdfinfo 与 pdftoppm 核对单页 PDF 及实际渲染，PDF 内有两处 FontFile2 字体流引用。未执行特定期刊版面验收。

## 独立复核及命令

在项目根目录使用 D:/anaconda/envs/tuduipytorch/python.exe -B -u 后接下列路径，核心脚本均 exit 0。保护基线仅在归档后首次创建，复核时沿用原快照。""")
table('脚本','日志或证据')
for command,path in [('guard_m5_ablation.py --before','../data/m5_ablation/protected_before.json'),
                     ('test_m5_ablation.py','task005-tests.log'),('run_m5_ablation.py','task005-train.log'),
                     ('eval_m5_ablation.py','task005-eval.log'),('verify_m5_ablation.py','task005-verify.log'),
                     ('plot_m5_ablation.py','task005-plot.log'),('guard_m5_ablation.py','task005-protected.log')]:
    row(f'[code/{command}](../code/{command.split()[0]})',f'[{path.split("/")[-1]}]({path})')
add(f"""
[独立验证记录](../data/m5_ablation/verification.json) · [统计执行记录](../data/m5_ablation/execution-record.yaml) · [保护快照复查](../data/m5_ablation/protected_after.json)。独立脚本不导入聚合器，使用 P3 掩码复算全部主表、场景加权、末轮统计和六个区间。核验检查点、Adam 步数、每轮窗口数与最佳轮次，并单独在 dev 重放新增 9 份最佳权重，ADE 最大绝对偏差 {max(report['dev_replay_abs_m'].values()):.4g} m。逐点距离重算最大偏差 {report['point_max_m']:.5g} m，按已存逐主体误差重汇总最大偏差 {report['aggregate_max_m']:.4g} m。独立枚举同窗主体对并展开航向，核对含 GT 共 32 套轨迹的主要物理代理率。统计执行记录校验通过。

保护快照一致。data/m5_formal 下 105 个文件、figures/m5 下 8 个文件、trainval、trainval_v2、m4_smoke 和 manuscript 均核对路径、大小、修改时间与内容哈希。外部 third_week 共 24,968 个文件比对路径、大小、修改时间及 Python 文件哈希，未全量散列外部非代码文件。原 M4/M5 相关模块、AGENTS、STATUS、TASK、归档回执等核对 SHA-256。

## 专家交接
""")
for skill,outputs,checks in [('statistical-reporting','[data/m5_ablation/m5_combined_summary.json, data/m5_ablation/verification.json, data/m5_ablation/execution-record.yaml]','[dev_replay, scene_pairs, independent_aggregation, proxy_checks]'),('scientific-figures','[figures/m5_ablation, data/m5_ablation/figure_traceability.json]','[source_preflight, values, raster_check, pdf_render, visual_review]')]:
    add(f"""~~~yaml
contract_version: "1.0"
expert_skill: sci-skills-{skill}
project_id: null
paper_family: M
stage_id: M5
task_id: TASK-005
task_status: COMPLETE
inputs_reviewed: [handoff/TASK.md, handoff/STATUS.md, data/m5_formal, data/trainval_v2, data/m5_ablation/runs]
outputs: {outputs}
evidence_status: [VERIFIED_USER_MATERIAL, EXECUTED_LOCAL]
assumptions: [independent_scenes, conditional_on_three_seeds, nominal_future_grid]
author_input_needed: []
manual_actions: []
quality_checks: {checks}
conflicts: []
conflict_resolution_status: NOT_REQUIRED
merge_permission: orchestrator_only
recommended_next_action: "Antigravity review of gate ablation evidence and claim boundaries"
stage_acceptance_recommendation: NOT_ASSESSED
~~~
""")
add('建议 Antigravity 验收时将有序类别对权重对输出门的贡献作为主要发现，保留解耦双门与输出门的排序敏感性。')
text = '\n'.join(lines)+'\n'
links = re.findall(r'\]\(([^)]+)\)',text)
assert all((dest.parent/link).exists() for link in links)
tmp = dest.with_suffix('.task005.tmp')
tmp.write_text(text,encoding='utf8')
tmp.replace(dest)
print('receipt',sha(dest),'links',len(links))
