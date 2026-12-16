"""Wave-optical episodic design benchmark, 12 µm periodic window, two crossed scans.
Only nominal conditions, candidate descriptors and queried weak-axis scores enter the decision.
"""
import sys,os
from pathlib import Path
R=Path.cwd()
up=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(up/'experiments/028_inverse_design'))
from cell_gpu import *
from layouts import tiles,decode
from finite import Finite,cal_points,physical_info
import itertools
T=tiles().astype('f4')
S=np.load(out/'family_split.npz')
arms=list(itertools.product([4,6],[.80,1.05],[65,115]))
counts=dict(train=4096,val=384,held=512,shift=512)
def init():
    setup('cuda');t.cuda.set_per_process_memory_fraction(.39)
    t.backends.cudnn.allow_tf32=False
    print(t.__version__, t.cuda.get_device_name(),pi_height,flush=True)
def library(s):
    ids=S[{'held':'test','shift':'test'}.get(s,s)]
    tt=T[ids]; lookup={a.tobytes():k for k,a in zip(ids,tt)}; pairs=[]
    for k,a in zip(ids,tt):
        for dx,dy in [(1,1),(1,-1),(-1,1),(-1,-1)]:
            v=lookup.get(np.roll(a,(dx,dy),(0,1)).tobytes())
            if v is not None:pairs.append((k,v))
    return ids,np.array(pairs)
def population(i,L):
    ids,d=L
    p=np.vstack([i.choice(ids,(16,2)),d[i.choice(len(d),16,replace=False)]])
    while len(np.unique(p,axis=0))!=32:p=np.vstack([i.choice(ids,(16,2)),d[i.choice(len(d),16,replace=False)]])
    return p[i.permutation(32)]
def spec(seed,shift=False,hidden=False):
    r=np.random.default_rng(seed);u=r.uniform
    k=int(r.choice([21,22,34,35] if shift else np.arange(23,34)))
    nom=System(energy=k,si=u(120,430),top=u(.58,1.62),bot=u(.58,1.62),gap=u(.8,7),air=u(80,4500),edge=u(.035,.10),blur=u(.5,1.32) if not shift else u(.9,1.58),angular=u(.04,.33),origin=u(-1.,1.),bias=u(-.04,.04),distance_ratio=u(.74,1.26),photons=float(r.choice([40000,80000,160000])))
    # Realized errors are shared across all candidate designs of the same wafer/instrument.
    actual=replace(nom,top=nom.top*u(.92,1.08),bot=nom.bot*u(.92,1.08),edge=nom.edge*u(.9,1.1),blur=nom.blur*u(.86,1.14),origin=nom.origin+u(-.15,.15),angular=nom.angular*u(.75,1.25),energy=k+int(r.choice([-1,0,1])),distance_ratio=nom.distance_ratio*u(.95,1.05),g1_h=nom.g1_h*u(.95,1.05),g2_h=100*u(.93,1.07))
    return nom,actual
def equip(b,a):
    p,h,g=arms[a]
    return replace(b,pitch=p,g1_h=b.g1_h*h,g2_h=b.g2_h*g/100,angular=b.angular*(p/6)**2)
fields='energy si top bot gap air edge blur angular origin bias distance_ratio photons'.split()
def context(b):return [getattr(b,f) for f in fields]
def build(split):
    rng=np.random.default_rng([5000,list(counts).index(split)]);N=counts[split]
    times=time.time()
    L=library(split)
    print('library',split,len(L[0]),len(L[1]),N)
    masks=t.tensor(T,device='cuda')
    seeds=np.arange(N)+100000*(1+list(counts).index(split))
    ps=np.stack([population(rng,L) for _ in seeds]);px=t.tensor(ps,device='cuda')
    records=[];obs=[];real=[]
    for i,sd in enumerate(seeds):
        nom,actual=spec(int(sd),split=='shift')
        X=masks[px[i]];y=[]
        for a in range(8):
            op=BatchCell(equip(actual,a),s=8,m=7,fp=t.float32)
            y.append(op.evaluate(X))
        records.append(t.stack(y)); obs.append(context(nom));real.append(context(actual))
        if i%256==255 or i==3 or i==N-1:
            score=t.stack(records)
            assert t.isfinite(score).all()
            print(split,i+1,'elapsed',round(time.time()-times,1),'grid',tuple(score.shape),'gpuGB',round(t.cuda.max_memory_allocated()/1.e9,2),flush=True)
    y=t.stack(records).cpu().numpy()
    np.savez(R/f'data/{split}.npz',Y=y,X=ps,seeds=seeds,ctx=np.array(obs),asbuilt=np.array(real))
    print('done',split,y.shape,np.bincount(y[...,0].min(-1).argmin(1),minlength=8))
if __name__=='__main__':
    init()
    with t.inference_mode():
        for key in sys.argv[1:]:build(key)
