"""CelebA random-sum experiment. Run from the project root, as a module."""
import argparse, csv, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from cf_random_sum_cnn import ecf, generator, validation_bank
from .model import Generator

DATA = Path('data')
VARIANTS = {'A': (.05, .25), 'B': (.05, 0.), 'D': (0., 0.), 'E': (0., .25), 'R': (.05, .25),
            'G': (.05, .25)}

def setup():
    torch.set_num_threads(6)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(17)

def pixels(x):
    return ((x.clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()

def grid(u8, path):
    arr = u8[:64].reshape(8,8,3,32,32).transpose(0,3,1,4,2).reshape(256,256,3)
    im = Image.fromarray(arr)
    im.save(path)
    im.resize((768,768), Image.Resampling.NEAREST).save(path.with_stem(path.stem+'_3x'))

def load(split):
    y = np.load(DATA/f'{split}.npy')
    assert y.dtype==np.uint8 and y.shape[1:]==(3,32,32)
    return torch.from_numpy(y).cuda()

def norm(x):
    return x.float().div_(127.5).sub_(1.)

def calibrate(x, out):
    ix = torch.randint(len(x),(2,8192),generator=generator('cpu',18))
    i,j = ix.cuda()
    d2 = torch.cat([((x[a].double()-x[b].double())/127.5).square().flatten(1).sum(1)
                    for a,b in zip(i.split(512),j.split(512))]).cpu().numpy()
    np.savez(out/'pairs.npz', indices=ix.numpy(), d2=d2)
    def power(s):
        return np.exp(-d2/(4*s*s)).mean()
    result = dict(d2_quantiles=np.quantile(d2,[0,.05,.5,.95,1]).tolist())
    assert (d2==0).mean()<10/138
    for key, target in [('hi',.8),('lo',10/138),('retry',.2)]:
        l,r = 0.,1.
        while power(r)<target: r*=2
        for _ in range(45):
            m=(l+r)/2
            if power(m)<target: l=m
            else: r=m
        result[key]=r
        result[key+'_residual']=float(power(r)-target)
        assert abs(result[key+'_residual'])<1e-12
    assert 0<result['lo']<result['retry']<result['hi']
    return result

class Step:
    """Capture only fixed-shape CF objective and its exact autograd backward.
    Data/normal draws, error checks, clipping and optimizer stay outside."""
    def __init__(self, model, x, capture=True, *, batch_size=128):
        self.model, self.x = model, x
        self.rx, self.rt = generator('cuda',19), generator('cuda',20)
        self.opt = torch.optim.Adam(model.parameters(),lr=.0002,betas=(.9,.99),eps=1e-8,fused=True)
        self.batch = torch.zeros(batch_size,3072,device='cuda')
        self.t = torch.zeros(256,3072,device='cuda')
        self.graph = None
        if capture:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3): self.backward()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream): self.backward()

    def backward(self):
        self.opt.zero_grad(set_to_none=True)
        self.pred = self.model.cf(self.t)
        self.target = ecf(self.batch,self.t)
        self.loss = (self.pred-self.target).abs().square().mean()
        self.loss.backward()

    def update(self,sigma):
        ix=torch.randint(len(self.x),(len(self.batch),),device='cuda',generator=self.rx)
        self.indices=ix
        self.batch.copy_(norm(self.x[ix]).flatten(1))
        self.t.normal_(generator=self.rt).div_(math.sqrt(2)*sigma)
        if self.graph is None: self.backward()
        else: self.graph.replay()
        self.grad=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
        self.opt.step()

    def state(self):
        return dict(model=self.model.state_dict(),adam=self.opt.state_dict(),
                    x_rng=self.rx.get_state(), t_rng=self.rt.get_state(),
                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())

    def restore(self,state):
        if 'config' in state:
            assert state['config']['batch'] == len(self.batch)
            assert state['config']['freq'] == len(self.t)
        self.model.load_state_dict(state['model'])
        self.opt.load_state_dict(state['adam'])
        self.rx.set_state(state['x_rng'])
        self.rt.set_state(state['t_rng'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])

@torch.no_grad()
def preview(model):
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(117)
        return model.sample(64)

@torch.no_grad()
def logrow(engine,step,sigma):
    row=dict(step=step, sigma=sigma, lr=.0002)
    if step:
        amp=engine.pred.abs()
        row.update(loss=engine.loss.item(),grad_norm=engine.grad.item(),
                   pred_power=amp.square().mean().item(),
                   data_power=engine.target.abs().square().mean().item(),
                   below_1e_4=(amp<1e-4).float().mean().item())
    for j,block in enumerate(engine.model.layers,1):
        p=block.probability().cpu().numpy()
        row[f'p{j}']=float(p.mean())
        for q in [5,50,95]: row[f'p{j}_q{q}']=float(np.percentile(p,q))
        if step:
            # Recover the unscaled logit gradient norm from the common clip factor.
            row[f'logit_grad{j}']=0. if block.logit is None else block.logit.grad.norm().item()*max(1.,row['grad_norm']+1e-6)
    return row

def save(payload,path):
    tmp=path.with_suffix('.tmp')
    torch.save(payload,tmp)
    tmp.replace(path)

def train(args):
    setup()
    if not 1 <= args.stop <= 10000:
        raise ValueError('--stop must be a cumulative update count between 1 and 10000')
    out=Path(args.out or 'runs/'+args.variant)
    out.mkdir(parents=True,exist_ok=False)
    x,valid=load('train'),norm(load('val'))
    assert len(valid)==2000 and len(x) in (162770,20000)
    drop,extra=VARIANTS[args.variant]
    grouped = args.variant == 'G'
    if grouped:
        from .grouped_cnn import Generator as GroupedGenerator, inventory
        model = GroupedGenerator(drop, extra).cuda()
    else:
        model=Generator(drop,extra).cuda()
    with torch.no_grad():
        model.rgb.bias.copy_(x.sum((0,2,3),dtype=torch.float64)/(len(x)*1024*127.5)-1)
    cal=calibrate(x,out)
    hi,lo=cal['hi'],cal['lo']
    bank=validation_bank(valid,hi,lo,'cuda',17)
    end=cal['retry'] if args.variant=='R' else lo
    cfg=dict(variant=args.variant,drop=drop,extra=extra,calibration=cal,
             steps=10000,anneal=8000,train_lo=end,lr=.0002,betas=[.9,.99],eps=1e-8,
             batch=128,freq=256,seeds=dict(init=17,pairs=18,images=19,directions=20,validation=67,preview=117),
             command=sys.argv,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
             params=sum(p.numel() for p in model.parameters()),rgb_init=model.rgb.bias.tolist(),
             manifests=json.loads((DATA/'audit.json').read_text(encoding='utf8'))['files'],
             capture=not args.eager)
    if grouped:
        from prepare import sha256file
        baseline = json.loads(Path('runs/A/config.json').read_text())
        for key in ('manifests', 'calibration', 'seeds', 'rgb_init', 'steps', 'anneal',
                    'lr', 'betas', 'eps', 'batch', 'freq', 'drop', 'extra', 'train_lo'):
            assert cfg[key] == baseline[key], key
        for split, count in [('train',162770), ('val',2000), ('test',10000), ('reference',10000)]:
            spec = cfg['manifests'][split]
            assert spec['shape'] == [count,3,32,32]
            assert sha256file(DATA/f'{split}.npy') == spec['npy_sha256']
            assert sha256file(DATA/f'{split}.txt') == spec['manifest_sha256']
        cfg.update(inventory=inventory(model), readout_init=model.readout(), clip=1.,
                   sample_seed=217, tf32=False, deterministic=True)
        print(json.dumps(cfg['inventory'], indent=2), flush=True)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    print(args.variant,cal,model.rgb.bias,flush=True)
    engine=Step(model,x,not args.eager)
    start_step,best,best_step,offset=0,math.inf,None,0.
    if args.resume:
        prev=torch.load(args.resume,map_location='cpu',weights_only=True)
        for key in ('variant','manifests','calibration','steps','anneal','seeds',
                    'drop','extra','train_lo','params','batch','freq','betas','lr','eps'):
            assert prev['config'][key]==cfg[key]
        engine.restore(prev)
        start_step,best,best_step,offset=prev['step'],prev['best'],prev['best_step'],prev['elapsed_sec']
        if args.stop<=start_step:
            raise ValueError('Resume target must exceed completed updates')
        if best_step:
            import shutil
            bestfile=Path(args.resume).parent/'best.pt'
            assert torch.load(bestfile,map_location='cpu',weights_only=True)['step']==best_step
            shutil.copyfile(bestfile,out/'best.pt')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with (out/'metrics.csv').open('w',newline='') as file:
        writer=None
        for k in range(start_step, min(args.stop,10000)+1):
            sigma=hi*(end/hi)**(min(max(0,k-1)/7999,1.)) if k<8000 else end
            if k>start_step: engine.update(sigma)
            if k%100 and k not in (start_step,args.stop): continue
            row=logrow(engine,k if k>start_step else 0,sigma)
            row['step']=k
            if grouped:
                updated = k > start_step
                row['pred_abs'] = engine.pred.abs().mean().item() if updated else ''
                row['data_abs'] = engine.target.abs().mean().item() if updated else ''
                for name, param in model.named_parameters():
                    row['grad_'+name] = (param.grad.norm().item()*max(1.,row['grad_norm']+1e-6)
                                         if updated else '')
                if updated and (not math.isfinite(row['loss']) or
                                not all(math.isfinite(v) for v in row.values())):
                    raise FloatingPointError(row)
            if k%500==0 or k in (100,start_step,args.stop):
                ims=preview(model)
                grid(pixels(ims),out/f'grid_{k:06d}.png')
                row.update(outside=(ims.abs()>1).float().mean().item(),variance=ims.var(0).mean().item())
            if k%500==0 or k in (start_step,args.stop):
                with torch.no_grad():
                    val=[(model.cf(t)-target).abs().square().mean().item() for t,target in bank]
                score=sum(val)/3
                if not math.isfinite(score):
                    raise FloatingPointError(val)
                row.update(zip(['coarse','mid','fine','mean'],val+[score]))
                if k and k%500==0 and score<best: best,best_step=score,k
                print(k,'CF',np.round(val,6),'mean',round(score,6),'best',best_step,'sec',round(time.perf_counter()-start,2),flush=True)
                payload=dict(**engine.state(),config=cfg,step=k,best=best,best_step=best_step,
                             validation=val,elapsed_sec=offset+time.perf_counter()-start)
                if grouped:
                    payload['readout'] = model.readout()
                if k==best_step: save(payload,out/'best.pt')
                save(payload,out/'last.pt')
            row.update(elapsed_sec=offset+time.perf_counter()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
            if writer is None:
                keys=list(row)+['loss','grad_norm','pred_power','data_power','below_1e_4']+[f'logit_grad{i}' for i in range(1,5)]
                writer=csv.DictWriter(file,list(dict.fromkeys(keys)))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
    torch.cuda.synchronize()
    print('Wall seconds',time.perf_counter()-start,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('variant',choices=VARIANTS)
    parser.add_argument('--out')
    parser.add_argument('--stop',type=int,default=10000)
    parser.add_argument('--resume')
    parser.add_argument('--eager',action='store_true')
    train(parser.parse_args())
