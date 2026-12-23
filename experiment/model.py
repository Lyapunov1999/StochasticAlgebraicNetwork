"""Same random graph; zero-safe products without data-dependent prod backward."""
import torch
from torch.nn import functional as F
from cf_random_sum_cnn import Generator as Prototype, cis

def product(x):
    # Last dimension is 16. Product rule via multiply only, including at zeros.
    while x.size(-1)>1:
        x=x[...,0::2]*x[...,1::2]
    return x.squeeze(-1)

class Generator(Prototype):
    def cf(self,t):
        t=t.reshape(-1,3,32,32)
        u=F.conv_transpose2d(t,self.rgb.weight,padding=1)
        stack=[]
        for layer in reversed(self.layers):
            stack.append(u)
            u=layer.adjoint(u)
        h=cis(u*self.mu)*torch.exp(-.5*(u*self.log_sd.exp()).square())
        for layer,v in zip(self.layers,reversed(stack)):
            pair=h[:,0::2]*h[:,1::2]
            if layer.first:
                z=pair*cis(v*layer.conv.bias[None,:,None,None])
                h=product(layer.activate_cf(z).flatten(2))
            else:
                z=pair*cis(v.sum((2,3))*layer.conv.bias)
                h=layer.activate_cf(z)
        return cis((t.sum((2,3))*self.rgb.bias).sum(1))*product(h)
