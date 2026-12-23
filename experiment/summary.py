"""Recreate all plots and the consolidated experiment CSV from retained logs."""
import csv, hashlib, os, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.report').resolve()))
os.environ.setdefault('MPLCONFIGDIR',str(Path('tmp/matplotlib').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

root=Path('runs')
colors=['#076682','#d27819','#537853','#8a5299']
plt.rcParams.update({'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'grid.alpha':.18,'axes.titlelocation':'left',
                     'axes.titleweight':'bold','axes.labelcolor':'#364552','font.size':10,
                     'axes.prop_cycle':plt.cycler(color=colors)})

def read(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))

def index(file):
    return {r['model']:r for r in read(root/file)}

def curves(label):
    out=root/label
    data=read(out/'metrics.csv')
    def col(name): return np.array([float(r[name] or 'nan') for r in data])
    x=col('step')
    if label=='C':
        fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained')
        for name in ['g_loss','d_loss']: ax.plot(x,col(name),label=name[0].upper())
        ax.set(title='C   /   DCGAN  ·  BCE, mean per 100 steps',xlabel='Update')
        ax.legend()
        meta=json.loads((out/'summary.json').read_text())
        rate=meta['steps_per_sec']
        sec=meta['elapsed_sec']
    else:
        fig,axs=plt.subplots(2,2,figsize=(11,6),layout='constrained')
        a,b,c,d=axs.flat
        a.semilogy(x,col('loss'),label='Mini-batch loss')
        a.semilogy(x,col('grad_norm'),label='Pre-clip gradient norm')
        a.set_title(f'{label}   /   Optimization  ·  changing bandwidth')
        a.legend(frameon=False)
        for k in ['coarse','mid','fine','mean']:
            y=col(k)
            m=np.isfinite(y)
            b.semilogy(x[m],y[m],label=k,lw=2 if k=='mean' else 1.2)
        i=np.nanargmin(col('mean')[1:])+1
        b.scatter(x[i],col('mean')[i],color=colors[3],zorder=5)
        b.set_title('Fixed validation CF  ·  best at '+str(int(x[i])))
        b.legend(frameon=False,ncol=2)
        for j in range(1,5):
            k=f'p{j}'
            c.plot(x,col(k),label=f'L{j}')
            c.fill_between(x,col(k+'_q5'),col(k+'_q95'),color=colors[j-1],alpha=.08)
        c.set_title('Extra-copy probability  ·  mean and 5–95%')
        c.legend(ncol=4,frameon=False)
        for k,legend in [('pred_power','Analytic'),('data_power','Data'),('below_1e_4','Near zero')]:
            d.plot(x,col(k),label=legend)
        d.set_title('CF power and fraction |φ| < 0.0001')
        d.legend(frameon=False)
        for ax in axs.flat: ax.set_xlabel('Update')
        sec=col('elapsed_sec')[-1]
        rate=(x[-1]-x[1])/(sec-col('elapsed_sec')[1])
    fig.savefig(out/'curves.png',dpi=155)
    plt.close(fig)
    return dict(wall_s=sec,steps_sec=rate,peak_MiB=max(col('peak_MiB')))

def contact():
    labels=['A/best','A/last','B/last','C/last','D/last','E/last','R/last']
    # Every panel contains all 64 in order. No real data in the contact sheet.
    panel=Image.new('RGB',(4*272+16,2*300+12),'#f6f6f2')
    draw=ImageDraw.Draw(panel)
    font=ImageFont.load_default(size=16)
    for i,(name,path) in enumerate([('A  /  initialization',root/'A/grid_000000.png')]+
                                 [(l,root/l/'fixed.png') for l in labels]):
        x,y=16+i%4*272,12+i//4*300
        draw.text((x,y),name,font=font,fill='#163749')
        panel.paste(Image.open(path),(x,y+26))
    panel.save(root/'all_fixed.png')

def main():
    timing={k:curves(k) for k in 'ABCDER' if (root/k/'metrics.csv').exists()}
    if not (root/'diagnostics.csv').exists(): return
    ext=index('external.csv')
    diag=index('diagnostics.csv')
    def digest(path):
        with path.open('rb') as f:
            return hashlib.file_digest(f,'sha256').hexdigest()
    audit=json.loads(Path('data/audit.json').read_text(encoding='utf8'))['files']
    rows=[]
    for label in ['A/last','B/last','C/last','D/last','E/last','R/last','A/best','reference','test']:
        row=diag[label]
        if label!='test':
            expected=(audit['reference']['npy_sha256'] if label=='reference' else
                      digest(root/label/'images.npy'))
            assert expected==ext[label]['images_sha256']
            assert ext[label]['test_sha256']==audit['test']['npy_sha256']
            for k in ['n','fid','kid','kid_std']: row[k]=ext[label][k]
        if label.endswith('last'): row.update(timing[label[0]])
        rows.append(row)
    with (root/'results.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    contact()

if __name__=='__main__': main()
