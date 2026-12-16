"""Frozen paired test, after final model training. Covariance based on common hardware and geometry."""
from select50 import *
def gp(z,y):
    B,N=y.shape
    geom=z[:,:,7:24]
    ind=t.arange(N,device=dev)
    # Fixed positive Gram, updated analytically after each expensive query.
    cov=(.25+.38*(ind[:,None]//32==ind[None,:]//32)+.12*(ind[:,None]%32==ind[None,:]%32)+.25*t.exp(-t.cdist(geom,geom).square()/3))*.16**2
    loc=z[:,:,0].clone();ids=[];mask=t.zeros_like(loc,dtype=t.bool)
    for j in range(20):
        sd=cov.diagonal(dim1=-2,dim2=-1).clamp_min(1e-8).sqrt()
        if j:
            d=best-loc;v=d/sd;acq=d*t.special.ndtr(v)+sd*t.exp(-.5*v**2)*.39894228
            crit=t.where(acq.masked_fill(mask,-1).amax(1,keepdims=True)>1e-10,-acq,loc)
        else:crit=loc
        col=crit.masked_fill(mask,1e9).argmin(1,keepdim=True)
        ans=y.gather(1,col)
        best=t.minimum(ans,best) if j else ans
        k=cov.gather(1,col[:,:,None].expand(-1,-1,N)).squeeze(1)
        weight=k/(k.gather(1,col)+.035**2)
        loc+=weight*(ans-loc.gather(1,col))
        cov-=weight[:,:,None]*k[:,None,:]
        mask.scatter_(1,col,True);ids.append(col)
    return t.cat(ids,1)
def boot(g,ix):
    return [float(g.mean()),*np.quantile(g[ix].mean(1),[.025,.975]).tolist()]
@t.no_grad()
def report(split,seeds,version):
    b=bank(split);y=b[3];m=len(y);n=len(seeds);rng=np.random.default_rng(505050)
    ix=rng.integers(0,m,(3000,m));base=t.arange(m,device=dev)
    choices={};theory=b[2][:,:,:,0].flatten(1)
    for seed in seeds:
        model=ConditionalTower(b[1]).cuda()
        model.load_state_dict(t.load(f'weights/rank{seed}.pt',weights_only=True));model.eval()
        z,y=embed(b,model)
        net=Policy(z.shape[-1]).cuda()
        def add(k,q):
            assert q.shape==(m,20)
            assert (q.sort(1).values.diff(1)>0).all()
            choices.setdefault(k,[]).append(q.cpu().numpy())
        t.manual_seed(seed)
        add('random',t.rand_like(y).argsort(1)[:,:20])
        add('physics',theory.argsort(1)[:,:20])
        add('quota',t.stack([z[:,:128,0].argsort(1)[:,:10],128+z[:,128:,0].argsort(1)[:,:10]],2).flatten(1))
        add('static',z[...,0].argsort(1)[:,:20]);add('gp',gp(z,y))
        for state in ['pre','pi']:
            net.load_state_dict(t.load(f'weights/{state}{seed}.pt',weights_only=True));net.eval()
            q=policy_roll(net,z,y)
            add(state,q)
            if state=='pi':
                add('blind',policy_roll(net,z,y,True))
                for j in (0,4,12,19):
                    ymask=t.full_like(y,3.14)
                    ymask.scatter_(1,q[:,:j],y.gather(1,q[:,:j]))
                    assert t.equal(q[:,:j+1],policy_roll(net,z,ymask)[:,:j+1])
    target=y.exp().cpu().numpy()
    zall={};winners={};trace={}
    for name,indices in choices.items():
        ids=np.array(indices);vals=np.take_along_axis(target[None],ids,2)
        win=np.take_along_axis(ids,vals.argmin(2,keepdims=True),2)[:,:,0]
        winners[name]=win
        curve=np.minimum.accumulate(vals,axis=2)
        gaps=(curve/target.min(1)[None,:,None]-1)*100
        g=gaps[:,:,-1].mean(0)
        zall[name]=dict(gap=boot(g,ix),per_seed=gaps[:,:,-1].mean(1),mean_nm=curve[:,:,-1].mean().item(),
            hit_pct=100*(gaps[:,:,-1]<1e-5).mean().item(),p90=float(np.percentile(gaps[:,:,-1],90)),curve=gaps.mean((0,1)),pitch6=float((ids>=128).mean()*20))
        trace[name]=g
    for name in choices:
        zall[name]['pi_improvement_pp']=boot(trace[name]-trace['pi'],ix)
        print(split,name,'gap',np.round(zall[name]['gap'],3),'vs RL',np.round(zall[name]['pi_improvement_pp'],3))
    data=dict(split=split,seed=seeds,n=m,exhaustive=target.min(1).mean().item(),best_arms=np.bincount(target.argmin(1)//32,minlength=8),results=zall)
    put(R/f'metrics/{split}_search{version}.json',data)
    np.savez_compressed(f'metrics/{split}_paths{version}.npz',scores=target,**choices)
    np.savez(f'metrics/{split}_winners{version}.npz',**winners)
if __name__=='__main__':
    init()
    for k in [501,502,503]:
        while not (Path('weights')/f'pi{k}.pt').exists():time.sleep(5)
    for split in ['held','shift']:
        while not Path('data/P_'+split+'.npy').exists():time.sleep(5)
        report(split,[501,502,503],'')
