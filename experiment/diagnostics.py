"""Post-selection diagnostics; no image preprocessing other than the documented quantization."""
import csv, hashlib, json, math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from cf_random_sum_cnn import ecf, generator
from .sample import read_model
from .train import load, norm, setup, pixels

ROOT=Path('runs')
LABELS=['A/best','A/last','B/last','C/last','D/last','E/last','R/last']

def dump(rows,file):
    with file.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)

def stats(images):
    # Compute diversity after the identical conversion for real and generated data.
    x=norm(images)
    v=x.var(0).mean().item()
    colors=x.permute(1,0,2,3).reshape(3,-1)
    corr=torch.corrcoef(colors)
    unique=len({hashlib.sha256(row).digest() for row in images.cpu().numpy()})
    chroma=(x[:,0]-2*x[:,1]+x[:,2]).std()
    # Participation ratio of pixel covariance and observed horizontal/vertical variation.
    z=(x-x.mean(0)).flatten(1)
    cov=z.T@z/(len(x)-1)
    rank=cov.trace().square()/cov.square().sum()
    dx=x.diff(dim=-1).abs().mean()
    dy=x.diff(dim=-2).abs().mean()
    return dict(quant_var=v,duplicates=len(x)-unique,duplicate_rate=1-unique/len(x),
                effective_rank=rank.item(),rg=corr[0,1].item(),gb=corr[1,2].item(),rb=corr[0,2].item(),
                chroma_std=chroma.item(),neighbor_MAD=((dx+dy)/2).item(),
                **{f'{k}_{c}':v for k,vec in [('min',colors.amin(1)),('max',colors.amax(1))]
                   for c,v in zip('rgb',vec.tolist())})

def nearest(queries,train):
    # Direct Euclidean distances on byte values. Recompute winners in int64.
    q=queries.flatten(1).float()
    dist=torch.full((len(q),),torch.inf,device='cuda')
    ids=torch.zeros(len(q),device='cuda',dtype=torch.long)
    for start in range(0,len(train),4096):
        block=train[start:start+4096].flatten(1).float()
        d,i=torch.cdist(q,block,compute_mode='donot_use_mm_for_euclid_dist').min(1)
        ids=torch.where(d<dist,i+start,ids)
        dist=torch.minimum(d,dist)
    neighbors=train[ids]
    d=(queries.long()-neighbors.long()).square().flatten(1).sum(1).double().sqrt()/127.5
    return ids.cpu().numpy(),d.cpu().numpy(),neighbors

def pairs(q,n,path):
    im=torch.stack((q,n),dim=1).reshape(8,8,2,3,32,32)
    im=im.permute(0,4,1,2,5,3).reshape(256,512,3).cpu().numpy()
    Image.fromarray(im).resize((1024,512),Image.Resampling.NEAREST).save(path)

def probes(real):
    # Secondary, non-selection diagnostic. 512 sites of each fixed contrast.
    # t has +4 and -4 on a horizontal green pair or co-located red and green.
    rng=np.random.default_rng(517)
    loc=rng.choice(32*31,512,replace=False)
    y,x=loc//31,loc%31
    result={}
    for key,c,shift in [('green_edge',1,1),('red_green',0,0)]:
        t=torch.zeros(512,3,32,32)
        t[np.arange(512),c,y,x]=4.
        t[np.arange(512),1,y,x+shift]=-4.
        t=t.cuda()
        result[key]=(t,ecf(real,t))
    return result

@torch.no_grad()
def main(labels=LABELS, *, output=ROOT, cf_chunk=None, color_stats=False):
    def predict(model, t):
        if cf_chunk is None or len(t) <= cf_chunk:
            return model.cf(t)
        return torch.cat([model.cf(part) for part in t.split(cf_chunk)])

    setup()
    test,train=load('test'),load('train')
    real=norm(test)
    local_bank=probes(real)
    cfg=json.loads((ROOT/'A/config.json').read_text())
    hi,lo=[cfg['calibration'][k] for k in ('hi','lo')]
    z=torch.randn(1024,3072,device='cuda',generator=generator('cuda',417))
    bank=[]
    for s in [hi,math.sqrt(hi*lo),lo]:
        t=z/(math.sqrt(2)*s)
        bank.append((t,ecf(real,t)))
    rows=[]
    local=output/'nearest_local'
    local.mkdir(parents=True,exist_ok=True)
    names=Path('data/train.txt').read_text().splitlines()
    nnrows=[]
    for label in ['test','reference',*labels]:
        row=dict(model=label)
        if label in ('test','reference'):
            u=test if label=='test' else load('reference')
            if label=='reference':
                for key,(t,target) in local_bank.items():
                    row[key+'_real_ecf']=(ecf(norm(u),t)-target).abs().square().mean().item()
        else:
            folder=ROOT/label
            path=folder.with_suffix('.pt')
            model,state=read_model(path)
            info=json.loads((folder/'samples.json').read_text())
            assert info['sha256']==hashlib.sha256(path.read_bytes()).hexdigest() and info['preview_match']
            assert info['step']==state['step']
            row.update(step=info['step'],outside=info['outside'],raw_var=info['raw_var'],
                       seconds=info['seconds'],images_sec=info['images_sec'])
            u=torch.from_numpy(np.load(folder/'images.npy')).cuda()
            raw=np.load(folder/'raw.npy')
            np.testing.assert_array_equal(pixels(torch.from_numpy(raw)),u[:256].cpu().numpy())
            for i in range(256):
                np.testing.assert_array_equal(np.asarray(Image.open(folder/'png'/f'{i:04d}.png')),
                                              u[i].permute(1,2,0).cpu().numpy())
            if label!='C/last':
                val=state['validation']
                row.update(zip(['val_hi','val_mid','val_lo','val_mean'],val+[sum(val)/3]))
                scores=[(predict(model,t)-target).abs().square().mean().item() for t,target in bank]
                row.update(zip(['test_hi','test_mid','test_lo','test_mean'],scores+[sum(scores)/3]))
                for key,(t,target) in local_bank.items():
                    row[key+'_analytic']=(predict(model,t)-target).abs().square().mean().item()
                # Monte Carlo check of the trained sampler, not a training target.
                t=torch.cat([bank[2][0][:32]]+[b[0][:16].flatten(1) for b in local_bank.values()])
                truth=predict(model,t)
                torch.manual_seed(617)
                empirical=sum(ecf(model.sample(128),t) for _ in range(64))/64
                row['sampler_rmse_8192']=(truth-empirical).abs().square().mean().sqrt().item()
                row['expected_8192']=((1-truth.abs().square()).mean()/8192).sqrt().item()
                assert row['sampler_rmse_8192']<3*row['expected_8192']
        row.update(stats(u))
        x=norm(u)
        row['mean_rmse']=(x.mean(0)-real.mean(0)).square().mean().sqrt().item()
        if color_stats:
            # As with stats(), these are on the quantized RGB data in [-1, 1].
            sd,mean=torch.std_mean(x,dim=(0,2,3))
            row.update({f'mean_{c}':v for c,v in zip('rgb',mean.tolist())})
            row.update({f'std_{c}':v for c,v in zip('rgb',sd.tolist())})
        del x
        ids,d,n=nearest(u[:64],train)
        row.update(nn_mean=d.mean(),nn_sd=d.std(ddof=1),nn_exact=int((d==0).sum()))
        row.update(zip(['nn_min','nn_q05','nn_median','nn_q95','nn_max'],np.quantile(d,[0,.05,.5,.95,1])))
        nnrows.extend(dict(model=label,query=i,train_index=idx,train_file=names[idx],l2=dd)
                      for i,(idx,dd) in enumerate(zip(ids,d)))
        pairs(u[:64],n,local/(label.replace('/','_')+'.png'))
        print(label,row,flush=True)
        rows.append(row)
    dump(rows,output/'diagnostics.csv')
    dump(nnrows,local/'matches.csv')

if __name__=='__main__': main()
