"""Extended R1. Real input only, no hand-entered result series."""
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from PIL import Image
from guard_m5_ablation import ROOT,OUT,FIG,sha
from plot_m5_results import COLORS,MARKS,INK,GROUPS,SHORT,NAMES

SRC = OUT/'m5_combined_summary.json'
CHECK = OUT/'verification.json'
STEM = 'fig_r1_extended_gate_comparison'
LABEL = NAMES+['OutputGate Sym','Decoupled DualGate','BothGates']
COLOR = COLORS+['#93601D','#003F64','#79569D']
MARK = MARKS+['<','*','X']


def main():
    with SRC.open(encoding='utf8') as f:
        s = json.load(f)
    with CHECK.open(encoding='utf8') as f:
        audit = json.load(f)
    assert audit['summary_sha256']==sha(SRC) and audit['rows']==264
    models = s['models']
    assert len(models)==len(LABEL) and list(models)[-3:]==['OutputGate_Sym','Decoupled_DualGate','BothGates']
    log = [datetime.now().astimezone().isoformat(),sys.executable,str(Path(__file__).resolve()),
           'matplotlib '+mpl.__version__]
    profile = {}
    for name,m in models.items():
        all_values = []
        for group in GROUPS:
            row = m['metrics'][group]['12']
            vals = np.array(row['by_run']['ADE'])
            assert len(vals)==(1 if name=='CV' else 3)
            assert np.isfinite(vals).all() and np.all(vals>=0)
            np.testing.assert_allclose(vals.mean(),row['ADE_mean'])
            if len(vals)>1:
                np.testing.assert_allclose(vals.std(ddof=1),row['ADE_sd'])
            all_values.extend(vals)
        profile[name] = dict(min_m=min(all_values),max_m=max(all_values),replicates=m['replicates'])
    print('profile',profile,flush=True)
    FIG.mkdir(exist_ok=True,parents=True)
    fig = plt.figure(figsize=(15.8,6.2))
    grid = fig.add_gridspec(1,2,width_ratios=[1.82,1],left=.05,right=.976,
                            top=.775,bottom=.20,wspace=.20)
    ax,trade = [fig.add_subplot(g) for g in grid]
    handles = []
    points = []
    for i,(name,m) in enumerate(models.items()):
        color,marker = COLOR[i],MARK[i]
        handles.append(Line2D([],[],color=color,marker=marker,ms=7,lw=1.5,label=LABEL[i]))
        for j,group in enumerate(GROUPS):
            row = m['metrics'][group]['12']
            x = j+(i-5)*.079
            ax.bar(x,row['ADE_mean'],width=.073,color=color,alpha=.89)
            if row['ADE_sd'] is not None:
                ax.errorbar(x,row['ADE_mean'],yerr=row['ADE_sd'],color=INK,capsize=2,lw=1.1)
                ax.scatter(x+np.linspace(-.021,.021,m['replicates']),row['by_run']['ADE'],
                           color='white',s=10,edgecolor=INK,lw=.65,zorder=5)
        r = m['metrics']['All']['12']
        x,y = m['params']/1000,r['ADE_mean']
        if name=='CV':
            trade.axhline(y,color=color,ls='--',lw=1.4)
            trade.annotate(f'CV  ·  0 parameters  ·  {y:.4f} m',(.02,y),xycoords=('axes fraction','data'),
                           xytext=(0,4),textcoords='offset points',fontsize=9)
        else:
            trade.plot(x,y,ls='none',marker=marker,ms=9 if marker!='*' else 12,
                       color=color,mec='white',mew=.75,zorder=4)
            points.append((x,y,i))
    labels = [f"{l}\n{models['CV']['metrics'][k]['12']['n']:,}" for l,k in zip(SHORT,GROUPS)]
    ax.set_xticks(range(len(GROUPS)),labels)
    ax.set_xlim(-.5,len(GROUPS)-.5)
    ax.set_ylabel('12-step ADE (m)')
    ax.set_title('A   Validation error by stratum',loc='left')
    trade.set_title('B   Model size and error',loc='left')
    trade.set_ylabel('All · 12-step ADE (m)')
    trade.set_xlabel('Trainable parameters (thousands)')
    trade.margins(.10,.13)
    trade.xaxis.set_major_locator(MaxNLocator(6))
    # Exact x and y for every observation, including shared parameter counts.
    # A ranked inset in the empty space below CV distinguishes nearby points.
    for j,(x,y,i) in enumerate(sorted(points,key=lambda p:p[1])):
        col,row = divmod(j,5)
        xx,yy = .04+col*.51,.765-.069*row
        trade.plot(xx,yy,marker=MARK[i],ms=6,color=COLOR[i],transform=trade.transAxes,ls='none')
        trade.text(xx+.027,yy,LABEL[i],transform=trade.transAxes,va='center',fontsize=8.7)
        trade.text(xx+.403,yy,f'{y:.4f}',transform=trade.transAxes,va='center',ha='right',
                   fontsize=8.7,fontweight='bold')
    # Matplotlib lays out the shared legend by columns. Keep row order equal to bar order.
    order = [j for i in range(6) for j in (i,i+6) if j<len(handles)]
    fig.legend(handles=[handles[i] for i in order],ncol=6,loc='upper center',
               bbox_to_anchor=(.5,.994),columnspacing=2,handletextpad=.6,labelspacing=.9)
    fig.text(.05,.060,'Bars follow legend order, read across rows. Counts are agent-windows. White dots show individual seeds. Error bars show ±1 sample SD. CV is deterministic.',fontsize=9.5)
    fig.text(.05,.024,'Panel B shows mean ADE in metres. The same parameter count can occur in multiple models. Points are plotted without horizontal offsets.',fontsize=9.5)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in fig.axes+fig.legends:
        box = artist.get_tightbbox(renderer)
        assert (box.min>=-1).all() and (box.max<=fig.bbox.max+1).all()
    for a in fig.axes:
        for line in a.lines:
            xy = line.get_transform().transform(line.get_xydata())
            assert ((xy>=a.bbox.min-1)&(xy<=a.bbox.max+1)).all()
    for a,b in zip(trade.texts[1::2],trade.texts[2::2]):
        assert a.get_window_extent(renderer).x1<b.get_window_extent(renderer).x0,(a.get_text(),b.get_text())
    bottom_text = min(t.get_window_extent(renderer).y0 for t in trade.texts[1:])
    assert max(trade.transData.transform((x,y))[1] for x,y,_ in points)+8<bottom_text
    outputs = {}
    for suffix in ('.png','.pdf'):
        path = FIG/(STEM+suffix)
        fig.savefig(path,dpi=300,facecolor='white')
        outputs[str(path.relative_to(ROOT))] = sha(path)
    fig.savefig(OUT/'figure_preview.png',dpi=100)
    plt.close(fig)
    with Image.open(FIG/(STEM+'.png')) as im:
        size = im.size
        assert abs(im.info['dpi'][0]-300)<1
        im.verify()
    pdf = (FIG/(STEM+'.pdf')).read_bytes()
    assert pdf.startswith(b'%PDF') and pdf.rstrip().endswith(b'%%EOF')
    log.extend(['Verified 11 models x 4 strata against individual seeds',str(size),'PNG and PDF exported'])
    trace = dict(category='RESULT',location='IV-B candidate',source=str(Path(__file__).resolve()),
        source_sha256=sha(Path(__file__)),style_source_sha256=sha(ROOT/'code/plot_m5_results.py'),
        inputs={str(p.relative_to(ROOT)):sha(p) for p in (SRC,CHECK)},
        execution_log=log,profile=profile,outputs=outputs,dimensions_px=size,dpi=300,
        display_names=dict(zip(models,LABEL)),strata=dict(zip(GROUPS,SHORT)),
        mapping={'A':'models.*.metrics[group].12.ADE_mean and sample SD, by_run.ADE as seed dots. CV once. n active agent-windows.',
                 'B':'params / 1000 vs All ADE_mean (m). CV reference. Inset sorted by mean. No jitter.'},
        assumptions='Active agents only, no imputation. Seeds 42,43,44. SD across seeds is not a scene interval.',
        adaptation='Original extended rendering using TASK-004 style. No insertion pending author review.',
        qa='Input replication, layout extents, point bounds, inset clearance, raster DPI and PDF signature checked.')
    (OUT/'figure_traceability.json').write_text(json.dumps(trace,indent=2),encoding='utf8')
    print(log,outputs)


if __name__=='__main__':
    main()
