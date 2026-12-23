"""Fresh process: never loads training or test data."""
import argparse, hashlib, time
from .train import setup, Generator, grid, preview, pixels, torch, np, Path, Image, json

def read_model(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    c=state['config']
    if c.get('variant') in ('K', 'J'):
        from .count_cnn import Generator as CountGenerator
        model=CountGenerator(c['variant'])
    elif c.get('variant') == 'G':
        from .grouped_cnn import Generator as GroupedGenerator
        model=GroupedGenerator(c['drop'],c['extra'])
    elif 'drop' in c:
        model=Generator(c['drop'],c['extra'])
    else:
        from dcgan import Generator as DCGAN
        model=DCGAN()
    model.load_state_dict(state['model'])
    return model.cuda().eval(), state

@torch.no_grad()
def generate(path, out=None, seed=217, n=10000):
    model,state=read_model(path)
    out=out or path.with_suffix('')
    out.mkdir(exist_ok=False,parents=True)
    fixed=preview(model)
    grid(pixels(fixed),out/'fixed.png')
    original=path.parent/f"grid_{state['step']:06d}.png"
    if original.exists():
        np.testing.assert_array_equal(np.asarray(Image.open(original)),np.asarray(Image.open(out/'fixed.png')))
    torch.manual_seed(seed+100)
    grid(pixels(model.sample(64)),out/'fresh.png')
    batch=getattr(model, 'sample_batch', 128)
    for _ in range(8): model.sample(batch)
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    begin=time.perf_counter()
    x=torch.cat([model.sample(min(batch,n-i)) for i in range(0,n,batch)])
    torch.cuda.synchronize()
    sec=time.perf_counter()-begin
    assert x.isfinite().all()
    u=pixels(x)
    np.save(out/'images.npy',u)
    np.save(out/'raw.npy',x[:256].cpu().numpy())
    (out/'png').mkdir()
    for i,img in enumerate(u[:256]):
        Image.fromarray(img.transpose(1,2,0)).save(out/'png'/f'{i:04d}.png')
    grid(u,out/'first.png')
    flat=x.transpose(0,1).flatten(1)
    stats=dict(step=state['step'],path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               seed=seed,fixed_seed=117,fresh_seed=seed+100,n=n,batch=batch,seconds=sec,images_sec=n/sec,
               rgb_min=flat.amin(1).tolist(),rgb_max=flat.amax(1).tolist(),outside=(x.abs()>1).float().mean().item(),
               raw_var=x.var(0).mean().item(),validation=state.get('validation'),preview_match=original.exists())
    print(out,stats,flush=True)
    (out/'samples.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoints',nargs='+',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--seed',type=int,default=217)
    p.add_argument('--n',type=int,default=10000)
    a=p.parse_args()
    assert a.n>=256 and (a.out is None or len(a.checkpoints)==1)
    setup()
    for path in a.checkpoints: generate(path,a.out,a.seed,a.n)
