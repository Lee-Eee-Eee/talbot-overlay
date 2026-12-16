"""Budgeted design. All torch variables E except y are available BEFORE the first query.
No train updates at deployment. Scores are log weak-axis standard-deviation bounds in nm.
"""
from world import *
from torch import nn
import torch.nn.functional as fn
from copy import deepcopy
dev='cuda'
def tensor(a):return t.as_tensor(a,device=dev,dtype=t.float32)
def bank(split):
    f=np.load('data/'+split+'.npz')
    return (t.as_tensor(f['X'],device=dev),tensor(f['ctx']),tensor(np.load(f'data/P_{split}.npy')).log().clamp(-2,4),
            tensor(f['Y'][...,0]).flatten(1).log())
def mlp(w,h,o):return nn.Sequential(nn.Linear(w,h),nn.SiLU(),nn.Linear(h,o))
def mask_feat():
    x=tensor(T)-.25
    return t.cat([a.flatten(1) for a in [x,t.fft.fft2(x,norm='ortho').abs()]+[x*t.roll(x,(j,k),(1,2)) for j,k in [(1,0),(0,1),(1,1),(1,-1)]]],1)
class ConditionalTower(nn.Module):
    def __init__(self,C):
        super().__init__();self.register_buffer('cen',C.mean(0));self.register_buffer('sd',C.std(0));self.register_buffer('X',mask_feat(),persistent=False)
        self.top=mlp(216,112,32);self.bot=mlp(216,112,32)
        arm=tensor(arms);self.register_buffer('arm',(arm-arm.mean(0))/arm.std(0))
        self.ctx=mlp(len(fields)+3,80,48)
        self.predict=nn.Sequential(nn.Linear(32*3+48+2,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,ix,c,ref):
        n=len(ix);A=self.top(self.X[ix[:,:,0]]);B=self.bot(self.X[ix[:,:,1]])
        h=t.cat([A,B,A*B],-1)[:,None].expand(-1,8,-1,-1)
        u=self.ctx(t.cat([((c-self.cen)/self.sd)[:,None].expand(-1,8,-1),self.arm.expand(n,-1,-1)],-1))
        p=t.cat([h,u[:,:,None].expand(-1,-1,32,-1),ref],-1)
        z=self.predict(p).squeeze(-1)+ref[...,0]
        return z.flatten(1)
def picks(y,z,n=20):
    return y.gather(1,z.argsort(1)[:,:n]).amin(1)
def train_rank(train,val,seed):
    t.manual_seed(seed);model=ConditionalTower(train[1]).cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.003,weight_decay=.002,fused=True)
    best=1.e9
    for ep in range(60):
        opt.param_groups[0]['lr']=.00015+.00285*(1+math.cos(math.pi*ep/60))/2
        for ix in t.randperm(len(train[0]),device=dev).split(96):
            a,c,r,y=[v[ix] for v in train]
            pred=model(a,c,r)
            loss=fn.smooth_l1_loss(pred,y,beta=.20)+.25*(-fn.log_softmax(-pred/.14,1)*fn.softmax(-y/.14,1)).sum(1).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if ep%3==2:
            with t.no_grad():
                pred=model(*val[:3]);y=val[3]
                err=(picks(y,pred)-y.amin(1)).mean()+.02*(pred-y).abs().mean()
                if err.item()<best:best=err.item();weights=deepcopy(model.state_dict())
    print('rank',seed,best)
    t.save(weights,f'weights/rank{seed}.pt')
    model.load_state_dict(weights);return model.eval()
@t.no_grad()
def embed(data,model):
    ix,c,ref,y=data
    static=t.cat([model(ix[g],c[g],ref[g]) for g in t.arange(len(c),device=dev).split(128)])
    def norm(m):return (m-m.amin(1,keepdim=True)).clamp(0,2)
    # shared geometric descriptors for comparing historical errors with new candidates
    A,B=tensor(T)[ix].unbind(2)
    geom=t.stack([(u-t.roll(u,k,j)).abs().mean((-1,-2)) for u in (A,B) for j in (2,3) for k in (1,2)]+[(A*t.roll(B,(j,k),(2,3))).mean((-1,-2)) for j in range(-1,2) for k in range(-1,2)],-1)
    geo=geom[:,None].expand(-1,8,-1,-1).flatten(1,2)
    arm=model.arm[:,None,:].expand(8,32,-1).reshape(1,256,3).expand(len(c),-1,-1)
    ctl=((c-model.cen)/model.sd)[:,None].expand(-1,256,-1)
    z=t.cat([static[...,None],norm(static)[...,None],ref.flatten(1,2),arm,geo*3,ctl],-1)
    return z,y
def gather(z,idx):return z.gather(1,idx[:,:,None].expand(-1,-1,z.shape[-1]))
class Policy(nn.Module):
    """Two head cross-attention. Each query is a candidate. Keys/values carry only revealed outcomes.
    The additive prior anchors the first action; heads predict residual, confidence and action correction."""
    def __init__(self,d):
        super().__init__()
        self.encoder=mlp(d,64,48);self.kv=mlp(16+2,48,32)
        self.pred=nn.Sequential(nn.Linear(16+16+3,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,3))
    def encode(self,z):return self.encoder(z).chunk(3,-1)
    def decision(self,z,encoded,idx,seen,blind=False):
        n,m=z.shape[:2];h=idx.shape[1]
        q,k,f=encoded
        if h:
            base=gather(z[:,:,:1],idx).squeeze(-1)
            val=base if blind else seen
            residual=(val-base).clamp(-1,1)
            K,V=self.kv(t.cat([gather(k,idx),residual[:,:,None]*5,(val-z[:,:1,0])[:,:,None].clamp(-2,2)],-1)).chunk(2,-1)
            def heads(a):return a.reshape(n,-1,2,8).transpose(1,2)
            ctx=fn.scaled_dot_product_attention(heads(q),heads(K),heads(V)).transpose(1,2).reshape(n,m,16)
            gap=(val.amin(1,keepdim=True)-z[...,0]).clamp(-1,1)
        else:ctx=t.zeros_like(q);gap=-z[...,1]
        step=t.full_like(gap,h/20)
        a=self.pred(t.cat([f,ctx,t.stack([gap,step,z[...,1]],-1)],-1))
        mu=z[...,0]+.32*a[...,0].tanh()
        logstd=a[...,1].clamp(-3,2)-2
        # residual action head; it shares features with the probabilistic regressor
        logits=-(mu-z[:,:1,0])/.058+2.5*a[...,2].tanh()
        return logits,mu,logstd
def aux(mu,std,y):
    return (((mu-y.clamp(max=4))**2)*(-2*std).exp()*.5+std).mean()
def policy_roll(net,z,y,blind=False,learn=False):
    b=len(z);enc=net.encode(z);idx=t.empty((b,0),device=dev,dtype=t.long);obs=z[:,0,:0]
    mask=t.zeros_like(y,dtype=t.bool)
    logs=[];ent=[];predloss=[]
    for it in range(20):
        logits,mu,sd=net.decision(z,enc,idx,obs,blind)
        logits=logits.masked_fill(mask,-1e6)
        if learn:
            lp=fn.log_softmax(logits,1);i=(lp-t.empty_like(lp).exponential_().log()).argmax(1,keepdim=True)
            logs.append(lp.gather(1,i));ent.append(-(lp*lp.exp()).sum(1))
            predloss.append(aux(mu,sd,y))
        else:i=logits.argmax(1,keepdim=True)
        idx=t.cat([idx,i],1);obs=t.cat([obs,y.gather(1,i)],1)
        mask=mask.scatter(1,i,True)
    if not learn:return idx
    # Undiscounted terminal log regret; 4 samples of each context, leave-one-out reward baseline
    R=-obs.amin(1).view(-1,4)
    adv=((R-R.mean(1,keepdim=True))*4/3).flatten().detach()
    rl=-(adv*t.cat(logs,1).sum(1)).mean()*10
    return rl-.002*t.stack(ent).mean()+.08*t.stack(predloss).mean(),adv.abs().mean()
def meanreg(net,z,y):
    with t.no_grad():
        ids=policy_roll(net,z,y)
        return (y.gather(1,ids).amin(1)-y.amin(1)).mean().item()
def train_pi(train,val,seed):
    t.manual_seed(seed+6000)
    z,y=train;net=Policy(z.shape[-1]).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.003,fused=True)
    # Supervised pretraining from partial histories. Only training states have a dense auxiliary label.
    for it in range(840):
        ix=t.randint(len(z),(128,),device=dev);a,b=z[ix],y[ix]
        h=it%20
        ids=(a[...,0]+t.randn_like(b)*(.12 if it%3 else .5)).argsort(1)[:,:h]
        _,mu,sd=net.decision(a,net.encode(a),ids,b.gather(1,ids))
        loss=aux(mu,sd,b)
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
    t.save(net.state_dict(),f'weights/pre{seed}.pt')
    print('pre',seed,meanreg(net,*val))
    best=1e5;track=[];tic=time.time()
    opt=t.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001,fused=True)
    for it in range(420):
        i=t.randint(len(z),(32,),device=dev).repeat_interleave(4)
        loss,m=policy_roll(net,z[i],y[i],learn=True)
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if it%35==34:
            v=meanreg(net,*val);track.append([it+1,v,float(m)])
            if v<best:best=v;weights=deepcopy(net.state_dict())
            print('policy',seed,it+1,'val regret',round(v,6),'adv',round(m.item(),6),'sec',round(time.time()-tic,1))
    t.save(weights,f'weights/pi{seed}.pt')
    put(R/f'metrics/train{seed}.json',track)
def waitsplit(k):
    p=Path(f'data/P_{k}.npy')
    while not p.exists():time.sleep(4)
    time.sleep(.5)
    return bank(k)
if __name__=='__main__':
    init();val=waitsplit('val');train=waitsplit('train')
    for seed in [501,502,503]:
        tic=time.time()
        model=train_rank(train,val,seed)
        print('ranker trained sec',time.time()-tic)
        train_pi(embed(train,model),embed(val,model),seed)
