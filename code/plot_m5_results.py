"""Traceable M5 result panels. Execute after eval_m5_formal.py and verify_m5.py."""
import csv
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
from guard_m5 import ROOT, OUT, sha

FIG = ROOT/'figures/m5'
RUN = OUT/'runs'
VAL = ROOT/'data/trainval_v2/nuscenes_trainval_val_v2.npz'
SUMMARY = OUT/'m5_summary.json'
CSV = OUT/'m5_horizon_breakdown.csv'
NAMES = ['CV','Standard','Matched','InputConcat','OutputGate','Symmetric','HAD-LSTM','Lag']
COLORS = ['#718096','#6654A3','#AC6535','#438B53','#1475B1','#A54682','#C44125','#087A79']
MARKS = ['x','^','s','v','D','P','o','>']
STYLES = ['--',':','-.','--','-','-.','-',':']
GROUPS = ['All','Smooth','Abrupt_SpeedJump>1.0','Dynamic_Close_VP']
SHORT = ['All','Smooth','Abrupt','Dynamic close V–P']
INK = '#172E40'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
    'axes.labelcolor':INK,'axes.edgecolor':'#A6B3BF','axes.spines.top':False,
    'axes.spines.right':False,'axes.titlesize':12,'axes.titleweight':'bold',
    'axes.titlepad':10,'axes.axisbelow':True,'axes.grid':True,'axes.grid.axis':'y',
    'grid.color':'#DEE6EA','grid.linewidth':.7,'xtick.color':INK,'ytick.color':INK,
    'xtick.major.size':3,'ytick.major.size':3,'legend.frameon':False,'pdf.fonttype':42})
TRACE = {}
LOG = []


def load(p):
    with p.open(encoding='utf8') as f:
        return json.load(f)


def log(*args):
    s = ' '.join(map(str,args))
    LOG.append(s)
    print(s,flush=True)


def legend(fig,indices,cols):
    handles = [Line2D([],[],color=COLORS[i],ls=STYLES[i],marker=MARKS[i],
                      ms=6,label=NAMES[i],lw=1.6) for i in indices]
    fig.legend(handles=handles,ncol=cols,loc='upper center',bbox_to_anchor=(.5,.995),
               columnspacing=1.45,handletextpad=.55)


def finish(fig,name,files,caption,location):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        for line in ax.lines:
            xy = line.get_transform().transform(line.get_xydata())
            if len(xy) and not ((xy >= ax.bbox.min-1) & (xy <= ax.bbox.max+1)).all():
                raise ValueError((name,'clipped data',ax.get_title(),line.get_label()))
    for artist in fig.axes+fig.legends:
        box = artist.get_tightbbox(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1>fig.bbox.width+1 or box.y1>fig.bbox.height+1:
            raise ValueError((name,'outside canvas',box.bounds))
    saved = {}
    for fmt in ['png','pdf']:
        path = FIG/(name+'.'+fmt)
        fig.savefig(path,dpi=300,facecolor='white')
        saved[str(path.relative_to(ROOT))] = sha(path)
    fig.savefig(OUT/(name+'_preview.png'),dpi=100)
    TRACE[name] = dict(inputs={str(p.relative_to(ROOT)):sha(p) for p in files},
                       outputs=saved,caption_and_mapping=caption,location=location,
                       canvas_inches=fig.get_size_inches().tolist(),dpi=300,layout_checked=True)
    plt.close(fig)
    log('rendered',name,saved)


def r1(models):
    fig = plt.figure(figsize=(13,5.3))
    g = fig.add_gridspec(1,2,width_ratios=[1.8,1],left=.06,right=.98,top=.82,bottom=.21,wspace=.22)
    ax,trade = fig.add_subplot(g[0]),fig.add_subplot(g[1])
    for i,m in enumerate(models.values()):
        for j,group in enumerate(GROUPS):
            row = m['metrics'][group]['12']
            x = j+(i-3.5)*.107
            ax.bar(x,row['ADE_mean'],width=.098,color=COLORS[i],alpha=.88)
            if row['ADE_sd'] is not None:
                ax.errorbar(x,row['ADE_mean'],yerr=row['ADE_sd'],color=INK,capsize=2,lw=1.1)
                ax.scatter(x+np.linspace(-.024,.024,len(row['by_run']['ADE'])),row['by_run']['ADE'],
                           color='white',s=10,edgecolor=INK,lw=.6,zorder=5)
        row = m['metrics']['All']['12']
        if i:
            trade.errorbar(m['params']/1000,row['ADE_mean'],yerr=row['ADE_sd'],marker=MARKS[i],
                           color=COLORS[i],ms=8,mec='white',mew=.65,capsize=3,lw=1.3)
        else:
            trade.axhline(row['ADE_mean'],color=COLORS[i],ls='--',lw=1.4)
            trade.text(.02,row['ADE_mean'],'CV  ·  0 parameters',transform=trade.get_yaxis_transform(),
                       va='bottom',fontsize=9)
    ref = models['CV']['metrics']
    ax.set_xticks(range(len(GROUPS)),[f"{label}\n{ref[k]['12']['n']:,}" for label,k in zip(SHORT,GROUPS)])
    ax.set_xlim(-.51,3.51)
    ax.set_ylabel('12-step ADE (m)')
    ax.set_title('A   Validation error by stratum',loc='left')
    trade.set_title('B   Model size and error',loc='left')
    trade.set_ylabel('All · 12-step ADE (m)')
    trade.set_xlabel('Trainable parameters (thousands)')
    trade.margins(.13,.16)
    trade.xaxis.set_major_locator(MaxNLocator(5))
    legend(fig,range(len(models)),8)
    fig.text(.06,.035,'Bars follow legend order. Counts are agent-windows. White dots show seeds. Error bars show ±1 sample SD. CV is deterministic.',fontsize=9)
    finish(fig,'fig_r1_model_comparison',[SUMMARY],
           'A: 12-step ADE, agent-window means, individual seeds and sample SD. B: neural parameter count vs All ADE with SD and zero-parameter CV reference.','IV-B')


def r2(models):
    with CSV.open(encoding='utf8') as fp:
        records = list(csv.DictReader(fp))
    fig,axs = plt.subplots(2,2,figsize=(11.8,7.7))
    fig.subplots_adjust(left=.08,right=.98,top=.87,bottom=.12,wspace=.13,hspace=.43)
    for j,(ax,group) in enumerate(zip(axs.flat,GROUPS)):
        for i,name in enumerate(models):
            rows = sorted([r for r in records if r['group']==group and r['model']==name],
                          key=lambda r:int(r['h']))
            x = [float(r['seconds']) for r in rows]
            y = [float(r['ADE_mean']) for r in rows]
            assert len(rows)==4 and np.isfinite(y).all()
            ax.plot(x,y,color=COLORS[i],marker=MARKS[i],ms=5.8,ls=STYLES[i],lw=1.9 if i==6 else 1.35,
                    markerfacecolor=COLORS[i] if i==6 else 'white',zorder=8 if i==6 else 2)
        ax.set_title(f"{'ABCD'[j]}   {SHORT[j]}   ·   n = {int(rows[0]['n']):,}",loc='left')
        ax.set_xticks(x,[f'{v:.1f}' for v in x])
        ax.set_ylim(0,max(max(line.get_ydata()) for line in ax.lines)*1.08)
        ax.set_ylabel('ADE (m)')
        if j>=2:
            ax.set_xlabel('Forecast horizon (s)')
    legend(fig,range(len(models)),8)
    fig.text(.08,.022,'Vertical scales vary by panel. Points show cumulative ADE at each horizon, averaged across three seeds for trained models.',fontsize=9)
    finish(fig,'fig_r2_horizon_breakdown',[CSV,SUMMARY],
           'Each point is the agent-window weighted mean across a prefix of the 12-step forecast, averaged over seeds. CV once. Panel-specific y scales from zero.','IV-C')


def r3(models):
    fig = plt.figure(figsize=(12.3,8.1))
    g = fig.add_gridspec(2,2,left=.075,right=.98,bottom=.14,top=.87,wspace=.2,hspace=.48)
    a,b,c = fig.add_subplot(g[0,0]),fig.add_subplot(g[0,1]),fig.add_subplot(g[1,:])
    files = [SUMMARY]
    for i,m in enumerate(models.values()):
        if not i:
            continue
        key = m['runs'][0]
        js,raw = RUN/(key+'.json'),RUN/(key+'.npz')
        files += [js,raw]
        rec = load(js)
        assert rec['seed']==42
        for ax,part in [(a,'fit_train'),(b,'dev')]:
            x = [r['epoch'] for r in rec['epochs']]
            y = [r[part]['mse'] for r in rec['epochs']]
            assert len(x)==30 and np.isfinite(y).all() and min(y)>0
            ax.plot(x,y,ls=STYLES[i],marker=MARKS[i],markevery=(i%5,5),ms=4,color=COLORS[i],lw=1.4)
        with np.load(raw) as z:
            gate = z['forget'].mean(1)
            masks = z['groups']
        groups = list(m['metrics'])
        samples = [gate[masks[:,groups.index(k)]] for k in GROUPS]
        boxes = c.boxplot(samples,positions=np.arange(len(samples))+(i-4)*.115,
                          widths=.088,whis=(5,95),patch_artist=True,showfliers=False,
                          medianprops={'color':INK,'linewidth':1.3},
                          whiskerprops={'color':COLORS[i]},capprops={'color':COLORS[i]})
        for patch in boxes['boxes']:
            patch.set(facecolor=COLORS[i],edgecolor=COLORS[i],alpha=.72)
    for ax,title in [(a,'A   Fit training windows'),(b,'B   Development windows')]:
        ax.set_title(title,loc='left')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Coordinate MSE (m²)')
        ax.set_yscale('log')
        ax.set_xticks([1,5,10,15,20,25,30])
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10,subs=(1,2,3,4,5,7)))
        ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter('{x:g}'))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    c.set_xlim(-.54,3.54)
    c.set_title('C   Validation forget gates at the selected checkpoints',loc='left')
    c.set_xticks(np.arange(len(SHORT)),SHORT)
    c.set_ylabel('Mean gate activation')
    legend(fig,range(1,len(models)),7)
    fig.text(.075,.055,'Seed 42. Loss axes are logarithmic. Boxes follow legend order and show the median and interquartile range.',fontsize=9)
    fig.text(.075,.029,'Whiskers span the 5th to 95th percentiles. Each observation averages hidden units and five history steps within an agent-window.',fontsize=9)
    finish(fig,'fig_r3_training_curves_and_gates',files,
           'A,B: valid-coordinate MSE, fit during updates, dev after epoch. C: seed 42 validation gate distributions. Outside-whisker points hidden. Descriptive only.','IV-D / appendix')


def r4(models):
    names = ['CV','LSTM_OutputGate','HAD_LSTM']
    paths = [RUN/(models[n]['runs'][0]+'.npz') for n in names]
    preds,errors = [],[]
    for p in paths:
        with np.load(p) as z:
            preds.append(z['pred'])
            errors.append(z['errors'].mean(1,dtype=float))
            masks = z['groups']
    diff = errors[1]-errors[2]
    with np.load(VAL) as z:
        w,s = np.nonzero(z['agent_mask'])
        scenes,anchors,instances = z['scene_tokens'][w],z['sample_tokens'][w],z['instance_tokens'][w,s]
        history,future,typ = z['history'][w,s],z['future'][w,s],z['agent_type'][w,s]
    chosen,used = [],set()
    fig,axs = plt.subplots(2,2,figsize=(11,8.7))
    fig.subplots_adjust(left=.08,right=.98,top=.87,bottom=.13,wspace=.28,hspace=.46)
    for j,ax in enumerate(axs.flat):
        g = 2+j//2
        sign = 1 if j%2==0 else -1
        col = list(models['CV']['metrics']).index(GROUPS[g])
        candidates = np.flatnonzero(masks[:,col]&(sign*diff>0))
        median = np.median(diff[candidates])
        ranked = candidates[np.argsort(abs(diff[candidates]-median),kind='stable')]
        i = next(k for k in ranked if scenes[k] not in used)
        used.add(scenes[i])
        chosen.append(dict(panel='ABCD'[j],group=GROUPS[g],seed=42,flat=int(i),window=int(w[i]),
                           slot=int(s[i]),scene=scenes[i],sample=anchors[i],instance=instances[i],
                           agent_type=int(typ[i]),eligible=len(candidates),median=median,delta=diff[i],
                           ADE={k:e[i] for k,e in zip(names,errors)}))
        origin = history[i,-1]
        series = [history[i]-origin,future[i]-origin]+[p[i] for p in preds]
        labels = ['History','Ground truth','CV','OutputGate','HAD-LSTM']
        for k,xy in enumerate(series):
            if k:
                xy = np.vstack([np.zeros_like(origin),xy])
            ax.plot(*xy.T,color=[INK,'#158055',COLORS[0],COLORS[4],COLORS[6]][k],
                    ls=['-','-','--','-.','-'][k],marker=['.','s','x','D','o'][k],
                    lw=[2,2.6,1.6,1.7,1.6][k],ms=5,markevery=[-1] if k else 1,
                    mfc='white' if k in (1,3) else None,label=labels[k])
        ax.set_aspect('equal',adjustable='datalim')
        ax.grid(True,axis='both')
        ax.set_xlabel('Δx (m)')
        ax.set_ylabel('Δy (m)')
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        status = 'Improvement' if sign>0 else 'Failure'
        ax.set_title(f"{'ABCD'[j]}   {SHORT[g]}   ·   {status}   ({diff[i]:+.3f} m)",loc='left',fontsize=11)
    fig.legend(*axs.flat[0].get_legend_handles_labels(),ncol=5,loc='upper center',bbox_to_anchor=(.5,.99))
    fig.text(.08,.04,'Signed differences are OutputGate minus HAD-LSTM ADE over 12 steps. Each panel uses a local origin at the last observation.',fontsize=9)
    fig.text(.08,.017,'Seed 42. Nearest within-sign median per stratum, with distinct scenes. Axis limits vary across cases.',fontsize=9)
    casefile = OUT/'case_selection.json'
    casefile.write_text(json.dumps(chosen,indent=2),encoding='utf8')
    finish(fig,'fig_r4_qualitative_cases',[SUMMARY,VAL,casefile,*paths],
           'Four distinct validation scenes, sign-stratified median H12 ADE difference. History and GT shifted to t0. Predicted offsets in metres. Equal spatial aspect, endpoints marked.','IV-E')


if __name__=='__main__':
    FIG.mkdir(exist_ok=True,parents=True)
    src = Path(__file__)
    log(datetime.now().astimezone().isoformat(),sys.executable,src,sha(src),'matplotlib',mpl.__version__)
    assert load(OUT/'verification.json')['summary_sha256']==sha(SUMMARY)
    summary = load(SUMMARY)
    models = summary['models']
    assert len(models)==len(NAMES)
    for name,m in models.items():
        vals = np.array([v for gr in m['metrics'].values() for record in gr.values()
                         for v in record['by_run']['ADE']])
        assert np.isfinite(vals).all() and vals.min()>=0
        log('profile',name,'runs',m['runs'],'ADE range',vals.min(),vals.max())
        for key in m['runs']:
            assert sha(RUN/(key+'.npz'))==load(RUN/(key+'.json'))['files'][key+'.npz']
    for fn in [r1,r2,r3,r4]:
        fn(models)
    trace = dict(category='RESULT',source=str(src),source_sha256=sha(src),execution_log=LOG,
                 figures=TRACE,model_key=dict(zip(models,NAMES)),approval='pending review, no insertion',
                 missing='active agents only, no imputation',adaptation='original matplotlib rendering')
    (OUT/'figure_traceability.json').write_text(json.dumps(trace,indent=2),encoding='utf8')
