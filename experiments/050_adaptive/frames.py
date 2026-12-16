"""Independent nonperiodic detector-scale solver for the readout.
Each local score is a sum over detector pixels of the whitened residual times the nuisance-projected wave Jacobian.
At inference the local affine model has exact score maps S(d)=S(0)-H d, without narrowing to a fitted phase or visibility.
"""
from world import *
from layouts import layout
radii=np.array([0,1.2,2,4,8,12,16,19])
ns=dict(train=256,val=32,held=48,shift=48)
def project(cal):
    cal=cal.double()
    mu=cal[0].reshape(2,11,-1)
    jac=((cal[2:9:2]-cal[1:9:2])/12).reshape(4,2,11,-1).permute(1,0,2,3)
    jac=(jac-mu[:,None]*jac.sum(-1,keepdim=True)/mu[:,None].sum(-1,keepdim=True))/mu[:,None].sqrt()
    u,c=jac.flatten(2).split(2,1)
    H=u-(u@c.mT)@t.linalg.pinv(c@c.mT)@c
    eff=H.view(2,2,11,72,72).permute(0,2,1,3,4).float()
    info=block(t.stack([eff[:,:,0]**2,eff[:,:,0]*eff[:,:,1],eff[:,:,1]**2],2))
    F=(H@H.mT).sum(0); ev=t.linalg.eigvalsh(F)
    assert ev.min()>1e-7
    return mu.reshape(2,11,72,72).float(),eff,info,ev.rsqrt().cpu().numpy()
def block(x):
    return x.unflatten(-2,(6,12)).unflatten(-1,(6,12)).sum((-1,-3))
def local(x,ref,mu,eff):
    r=(x-x.sum((-1,-2),keepdim=True)*ref/ref.sum((-1,-2),keepdim=True))/mu.sqrt()
    return block(r.unsqueeze(-3)*eff)
def data(split,k,custom=None):
    test=split!='train';shift=split=='shift'
    seed=500000+list(ns).index(split)*10000+k if custom is None else custom[0]
    rng=np.random.default_rng(seed)
    t.manual_seed(seed)
    u=rng.uniform;n=512
    if custom is None:
        sp=System(energy=int(rng.choice([24,32] if shift else [26,27,28,29,30])),
             pitch=6.,si=u(150,400),top=u(.8,1.3),bot=u(.8,1.3),gap=u(1,6),air=u(300,1600),
             edge=u(.045,.081),blur=u(.58,1.03) if not shift else u(.85,1.17),
             angular=u(.05,.21),origin=u(-.35,.35),bias=u(-.02,.02),distance_ratio=u(.92,1.08),
             photons=float(rng.choice([60000,80000,120000])),g1_h=pi_height*u(.92,1.06),g2_h=u(85,115))
        tag='rect_8155_10289'
    else:_,sp,tag=custom
    rect=layout(tag)
    model=Finite(sp,s=8,m=7,pad=96)
    # Nominal model for calibration gradients. Separate, noisy zero reference measured on the actual instrument.
    cal=model.batch(rect,cal_points())
    mu,eff,info,weak=project(cal)
    spec={} if not shift else dict(energies=[sp.energy-2,sp.energy,sp.energy+2],weights=[.23,.54,.23])
    real=Finite(sp,s=12,m=11,pad=120) if shift else model
    refmean=real.batch(rect,dict(d=np.zeros((1,2))),**spec)[0]
    ref=t.poisson(refmean*16)/16
    if test:
        r=np.repeat(radii,64);theta=np.tile(np.repeat(np.arange(16)*np.pi/8,4),len(radii))
    else:
        r=u(0,26,n);r[0:32]=0;theta=u(0,2*np.pi,n)
    d=np.stack([r*np.cos(theta),r*np.sin(theta)],1)
    def noise(f):return rng.normal(0,f,size=n)
    cond=dict(d=d,t=u(-18,18,(n,2,2)),top=sp.top+noise(.006),bot=sp.bot+noise(.006),
         cd_u=noise(.006),cd_l=noise(.006),blur=sp.blur+noise(.005),edge=sp.edge+noise(.002),
         jitter=rng.normal(0,.0015,(n,2,11)))
    parts=[]
    for start in range(0,n,12 if shift else 32):
        take=slice(start,start+(12 if shift else 32))
        y=real.batch(rect,{h:v[take] for h,v in cond.items()},**spec)
        raw=t.poisson(y[None].expand(2,-1,-1,-1,-1,-1))
        parts.append(local(raw,ref,mu,eff))
    scores=t.cat(parts,1)
    assert t.isfinite(scores).all()
    return dict(score=scores.cpu().numpy(),info=info.cpu().numpy(),weak=weak,d=d,r=r,theta=theta,ctx=context(sp),
                sample=raw[0,0].int().cpu().numpy(),ref=ref.cpu().numpy(),tag=tag,seed=seed)
def run(s):
    start=time.time();folder=R/'data'/('read_'+s);folder.mkdir(exist_ok=True)
    for k in range(ns[s]):
        f=folder/f'{k:03d}.npz'
        if f.exists():continue
        row=data(s,k)
        np.savez(f,**row)
        if k%8==7 or k==0 or k==ns[s]-1:print(s,k+1,'sec',round(time.time()-start,1),'weak',row['weak'],'GB',t.cuda.max_memory_allocated()/1e9,flush=True)
if __name__=='__main__':
    init()
    with t.inference_mode():
        for s in sys.argv[1:]:run(s)
