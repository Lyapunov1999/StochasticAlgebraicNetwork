"""Independent numerical checks, including graph replay and restored Adam."""
import tempfile
import torch
from cf_random_sum_cnn import Generator as Original, cis, ecf
from .train import Generator, Step, setup, preview, save, Path, json

def checks():
    setup()
    m=Generator().cuda().eval()
    assert sum(p.numel() for p in m.parameters())==11379
    with torch.no_grad():
        x=torch.randn(2,256,4,4,device='cuda',dtype=torch.double)
        m.double()
        err=[]
        for b in [*m.layers,m.rgb]:
            if b is m.rgb:
                y=b(x)-b.bias[None,:,None,None]
                t=torch.randn_like(y)
                u=torch.nn.functional.conv_transpose2d(t,b.weight,padding=1)
            else:
                y=b.affine(x)-b.conv.bias[None,:,None,None]
                t=torch.randn_like(y)
                u=b.adjoint(t)
            err.append(abs(((y*t).sum()-(u*x).sum()).item()))
            x=y
        assert max(err)<1e-10 and x.shape==(2,3,32,32)
        g=Generator(0,0).cuda().eval()
        z=torch.randn(8,16,dtype=torch.complex64,device='cuda')
        b=g.layers[-1]
        b.drop=.05
        torch.testing.assert_close(b.activate_cf(z),.05+.95*z)
        b.drop=0
        b.logit=torch.nn.Parameter(torch.full((16,),torch.inf,device='cuda'))
        torch.testing.assert_close(b.activate_cf(z),z*z)
        gate=Generator(.05,0).cuda().eval().layers[1]
        gate.conv.weight.zero_()
        gate.conv.bias.fill_(1)
        mask=gate.sample_pairs(torch.zeros(128,128,4,4,device='cuda'))
        assert mask.min()==0 and mask.max()==1 and mask.var((2,3)).max()==0
    t=torch.randn(8,3072,device='cuda',dtype=torch.double)*.13
    target=ecf(torch.randn(100,3072,device='cuda',dtype=torch.double)*.2,t)
    def f(): return (m.cf(t)-target).abs().square().mean()
    f().backward()
    diff={}
    with torch.no_grad():
        for name,p in m.named_parameters():
            d=torch.randn_like(p)
            d/=d.norm()
            h=1e-5
            a=(p.grad*d).sum()
            assert p.grad.isfinite().all() and p.grad.norm()>0
            orig=p.clone()
            p.copy_(orig+h*d)
            up=f()
            p.copy_(orig-h*d)
            down=f()
            p.copy_(orig)
            fd=(up-down)/(2*h)
            torch.testing.assert_close(a,fd,atol=1e-8,rtol=2e-5)
            diff[name]=[a.item(),fd.item()]
    m.float()
    g=Generator(0,0).cuda()
    noise=torch.zeros(6,256,4,4,device='cuda',requires_grad=True)
    x=g.mu+noise*g.log_sd.exp()
    for b in g.layers: x=b.affine(x)
    x=g.rgb(x)
    t=torch.randn_like(x)*.09
    phase=(x*t).flatten(1).sum(1)
    v=torch.autograd.grad(phase.sum(),noise)[0]
    expected=cis(phase)*torch.exp(-.5*v.square().flatten(1).sum(1))
    lin=(g.cf(t)-expected).abs().max().item()
    assert lin<3e-4
    with torch.no_grad():
        t=torch.randn(48,3,32,32,device='cuda')*.1
        t[:16,:,:,8:]=0
        t[:16]*=2
        t[16:32]*=1.6
        p=m.cf(t)
        assert torch.equal(p,m.cf(t)) and p.abs().max()<=1.0001
        torch.testing.assert_close(m.cf(-t),p.conj(),atol=3e-5,rtol=3e-5)
        torch.testing.assert_close(m.cf(t[:1]*0),torch.ones_like(p[:1]),atol=3e-4,rtol=0)
        est=sum(ecf(m.sample(64),t) for _ in range(128))/128
        rmse=(est-p).abs().square().mean().sqrt().item()
        theory=((1-p.abs().square()).mean()/8192).sqrt().item()
        assert rmse<3*theory
    x=torch.randint(256,(256,3,32,32),device='cuda',dtype=torch.uint8)
    o=Original().cuda()
    o.load_state_dict(m.state_dict())
    ref=Step(o,x,False)
    e=Step(m,x)
    for s in [30.,15.]:
        e.update(s)
        ref.update(s)
        torch.testing.assert_close(e.pred,ref.pred,atol=3e-5,rtol=3e-5)
        for a,b in zip(e.model.parameters(),ref.model.parameters()):
            torch.testing.assert_close(a.grad,b.grad,atol=1e-5,rtol=1e-4)
    with tempfile.TemporaryDirectory(dir='runs') as tmp:
        path=Path(tmp)/'state.pt'
        save(e.state(),path)
        e.update(12.)
        sample=preview(m)
        r=Step(Generator().cuda(),x)
        r.restore(torch.load(path,map_location='cpu',weights_only=True))
        r.update(12.)
        assert torch.equal(e.t,r.t) and torch.equal(e.batch,r.batch)
        torch.testing.assert_close(e.loss,r.loss,atol=0,rtol=0)
        for a,b in zip(m.parameters(),r.model.parameters()):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
        assert torch.equal(sample,preview(r.model))
    print(json.dumps(dict(adjoint_errors=err,affine_max=lin,rmse=rmse,theory=theory,
                          amplitude=[p.abs().min().item(),p.abs().max().item()],
                          derivatives=diff,resume_exact=True,prototype_agreement=True),indent=2))

if __name__=='__main__': checks()
