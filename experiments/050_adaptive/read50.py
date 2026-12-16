"""Spatial/step solver applied to finite counts. Local score of the Poisson linearization
S_k(d)=S_k(0)-F_k d. The network only sees observed score maps and zero-state sensitivity,
not sample truth or unobserved hardware. Three learned iterations; same calibration for all arms."""
from frames import *
from torch import nn
from copy import deepcopy
dev='cuda'
modes=['head','unroll','gain','orth']
def dataset(s):
    base=R/'data'/('read_'+s)
    vals={k:[] for k in ['score','info','d','r','weak','theta']}
    for i in range(ns[s]):
        file=base/f'{i:03d}.npz'
        while not file.exists():time.sleep(3)
        if i==len(range(ns[s]))-1:time.sleep(.5)
        with np.load(file) as a:
            for k in vals:vals[k].append(a[k])
    def tensor(k):return t.tensor(np.stack(vals[k]),device=dev,dtype=t.float32)
    u=tensor('score').flatten(0,2) # G,2,N,V,S,2,6,6
    y=tensor('d').repeat(1,2,1).flatten(0,1)
    h=tensor('info');g=t.arange(len(h),device=dev).repeat_interleave(1024)
    # Retain spatial arrangement and DC + first, second and third stepping harmonics of local score.
    a=2*math.pi*t.arange(11,device=dev)/11
    Q=t.stack([t.ones_like(a)]+[f(a*k)*math.sqrt(2) for k in (1,2,3) for f in (t.cos,t.sin)],0)
    def compress(x):
        return t.einsum('ks,bvscij->bvkcij',Q,x).contiguous()
    hh=compress(h)
    assert t.isfinite(u).all()
    x=t.cat([compress(a) for a in u.split(4096)])
    f=h.sum((1,2,4,5));M=f[:,[0,1,1,2]].view(len(h),2,2)
    inv=t.linalg.inv(M)
    z=u.sum((1,2,4,5))
    phys=t.bmm(inv[g],z.unsqueeze(-1)).squeeze(-1)
    assert t.allclose(z,x[:,:,0].sum((1,3,4)),atol=.0002)
    print('load',s,len(x),float((phys-y).square().sum(1).mean().sqrt()),flush=True)
    return x,hh,g,phys,y,f,inv
def score(H,d):
    # V=2,K=7,C=3, blocks=6x6
    a,b,c=H.unbind(3);u,v=d.T[:,:,None,None,None,None]
    return t.stack([a*u+b*v,b*u+c*v],3)
class Unroll(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        if mode=='head':
            self.head=nn.Sequential(nn.Linear(5,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,2))
        else:
            # local GN updates conditioned on projected residuals, information and detector sensitivity.
            self.space=nn.Sequential(nn.Conv2d(35,24,1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,12,3,padding=1),nn.SiLU())
            self.pool=nn.Sequential(nn.Flatten(),nn.Linear(864,48),nn.SiLU())
            size=48+3+(0 if mode=='orth' else 4)
            self.update=nn.ModuleList([nn.Sequential(nn.Linear(size,48),nn.SiLU(),nn.Linear(48,2)) for _ in range(3)])
    def forward(self,x,H,phys,f):
        if self.mode=='head':return phys+4*self.head(t.cat([phys/10,f*12],1))
        d=phys
        for k,net in enumerate(self.update):
            residual=x-score(H,d)
            r=t.cat([residual*14,H*240],3).flatten(0,1).flatten(1,2)
            s=self.space(r)
            enc=self.pool(s.view(len(x),-1))
            h=[enc,f*12]
            if self.mode!='orth':h+=[d/12,phys/12]
            # Half step to local GN minimizer plus a learned correction.
            d=.5*(phys+d)+3*net(t.cat(h,1))
        return d
def loss(yhat,y,gain):
    e=yhat-y
    base=e.square().sum(1).mean()
    if not gain:return base
    # Penalize signed vector bias vs the true direction, within magnitude strata (training only).
    r=y.norm(dim=1)
    ix=(r/4).long().clamp_max(5)
    mask=nn.functional.one_hot(ix,6).float()*(r>0)[:,None]
    along=(e*y).sum(1)/r.clamp_min(.1)
    bias=mask.T@along/mask.sum(0).clamp_min(1)
    return base+14*bias.square().mean()+3*e.mean(0).square().sum()
def batch(data,ix):
    x,h,g,p,y,f,_=data
    return x[ix],h[g[ix]],p[ix],f[g[ix]]
@t.no_grad()
def infer(net,data):
    return t.cat([net(*batch(data,i)) for i in t.arange(len(data[0]),device=dev).split(1024)])
def fit(mode,seed,tr,va):
    tic=time.time();t.manual_seed(seed)
    net=Unroll(mode).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.003,weight_decay=.002,fused=True)
    best=1e9;curve=[]
    for it in range(1000):
        idx=t.randint(len(tr[0]),(512,),device=dev)
        pred=net(*batch(tr,idx))
        target=tr[4][idx]
        cost=loss(pred,target,mode=='gain')
        opt.param_groups[0]['lr']=.00012+.0025*(1+math.cos(it*math.pi/1000))/2
        opt.zero_grad(set_to_none=True);cost.backward();nn.utils.clip_grad_norm_(net.parameters(),4.);opt.step()
        if it%100==99:
            p=infer(net,va)
            v=loss(p,va[4],mode=='gain').item()
            rm=((p-va[4]).square().sum(1).mean().sqrt()).item()
            curve.append([it+1,v,rm])
            if v<best:best=v;w=deepcopy(net.state_dict())
            if it%500==499:print('read',mode,seed,it+1,v,rm,'sec',round(time.time()-tic,1))
    t.save(w,R/f'weights/read_{mode}_{seed}.pt')
    put(R/f'metrics/read_{mode}_{seed}.json',curve)
def train():
    va=dataset('val');tr=dataset('train')
    for seed in [501,502,503]:
        for mode in modes:
            if not (R/f'weights/read_{mode}_{seed}.pt').exists():fit(mode,seed,tr,va)
if __name__=='__main__':init();train()
