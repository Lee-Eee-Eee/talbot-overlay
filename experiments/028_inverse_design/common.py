"""Shared units: lengths in micrometres, reported shifts in nm, positive x right and positive y up.
Array row index INCREASES with physical y. Display with origin='lower'.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='2'
from pathlib import Path
from dataclasses import dataclass,asdict,replace
import csv,json,math,hashlib,sys,time
import numpy as np
from scipy.special import ndtr
here=Path(__file__).resolve().parent
root=here.parents[1]
out=root/'results'/here.name
out.mkdir(exist_ok=True,parents=True)
def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def put(path,obj):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist()),encoding='utf8')
    tmp.replace(path)
def rows(file):
    with Path(file).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(file,data):
    tmp=Path(str(file)+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    tmp.replace(file)
def digest(f):
    with Path(f).open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
table=load(here/'constants.json')
def wl(kev):return .001239841984332/kev
def alpha(material,e):
    """Log complex transmission per um. n=1-delta+i beta."""
    n=complex(*table['index'][str(float(e))][material])
    return 2j*math.pi*(n-1)/wl(e)
pi_height=-math.pi/alpha('Si',28).imag
@dataclass(frozen=True)
class System:
    pitch:float=6.
    energy:float=28.
    gap:float=2.
    air:float=1000. # distance from lower mask to G1, in um
    si:float=250.
    top:float=1.
    bot:float=.95
    edge:float=.055 # rms transition width in amplitude; a modeling assumption
    blur:float=.8
    angular:float=.10 # equivalent rms lateral blur in um upstream of G2
    origin:float=0. # offset of G1, G2 moves relative to G1
    bias:float=0. # G2 mechanical zero relative to G1
    g1_h:float=pi_height
    g2_h:float=100.
    distance_ratio:float=1.
    photons:float=80000.
    eff:float=.5
    steps:int=11
    @property
    def z(self):return self.pitch**2/(8*wl(28))*self.distance_ratio
    @property
    def au(self):return abs(np.exp(self.g2_h*alpha("Au",self.energy)))**2
    @property
    def g1bar(self):return np.exp(self.g1_h*alpha("Si",self.energy))
    def factors(self):
        e=self.energy
        host=alpha('SiO2',e)
        replace_cu=alpha('Cu',e)-host
        bulk=np.exp(self.si*alpha('Si',e)+(2+self.top+self.bot)*host)
        return bulk,np.expm1(replace_cu*self.top),np.expm1(replace_cu*self.bot)
def pupil(q,p,h):
    """Sample-averaged rectangular aperture at centers q; clear interval centered at zero."""
    return np.clip(.5+(p/4-np.abs((q+p/2)%p-p/2))/h,0.,1.)
def design_diagnostics(mask):
    """A 12 um period makes the continuous 12 x 12 window integral invariant under shift.
    Also check each outer boundary with vacuum to disallow isolated corner contacts.
    """
    a=np.asarray(mask,dtype=np.int8)
    assert a.shape==(2,24,24) and np.isin(a,[0,1]).all()
    c=checker(a)
    return dict(top=int(a[0].sum()),bottom=int(a[1].sum()),max_density=float(a.sum((1,2)).max()/576),
                point_contacts=int(c.sum()),min_grid_um=.5)
def checker(m):
    x=np.roll(m,-1,-1);y=np.roll(m,-1,-2);u=np.roll(y,-1,-1)
    return ((m==u)&(x==y)&(x!=m))
def binary(logits,sites=192,retry=0):
    """Project onto exact Cu fill. Resolve diagonal contacts without changing the area."""
    a=np.zeros_like(logits,dtype=np.uint8)
    for j,l in enumerate(logits):
        m=a[j];m.flat[np.argsort(-l.ravel(),kind='stable')[:sites]]=1
        for it in range(600):
            q=checker(m)
            if not q.any():break
            iy,ix=np.argwhere(q)[0]
            candidates=np.array([[iy,ix],[iy,(ix+1)%24],[(iy+1)%24,ix],[(iy+1)%24,(ix+1)%24]])
            # First remove the weaker of the two offending vertices, then deposit elsewhere.
            # Check the number of diagonal contacts in the four squares touched by each flip.
            def options():
                # Count checkerboards after flipping center, for four surrounding 2x2 patches.
                total=np.zeros_like(m)
                for dy in [-1,1]:
                    for dx in [-1,1]:
                        X=np.roll(m,dx,1);Y=np.roll(m,dy,0);D=np.roll(Y,dx,1)
                        total+=((D!=m)&(X==Y)&(X==m))
                return total
            post=options()
            best=None
            for y,x in candidates:
                local=q[np.ix_([y,(y-1)%24],[x,(x-1)%24])].sum()
                if post[y,x]>=local:continue
                allow=(m!=m[y,x])&(post==0)
                allow[np.ix_([(y-1)%24,y,(y+1)%24],[(x-1)%24,x,(x+1)%24])]=False
                idx=np.flatnonzero(allow)
                if len(idx)==0:continue
                sign=1 if m[y,x] else -1
                k=idx[np.argmax(sign*l.flat[idx])]
                loss=sign*(l[y,x]-l.flat[k])
                if best is None or loss<best[0]:best=(loss,y,x,k)
            if best is None:
                # A checkerboard can share vertices with its neighbours. Resolve a cluster
                # by reprojecting a small perturbation of the logits.
                if retry>12:raise RuntimeError('cannot repair mask')
                rng=np.random.default_rng([j,it,2888,retry])
                return binary(logits+rng.normal(0,.045*max(.1,np.std(logits)),logits.shape),sites,retry+1)
            _,y,x,k=best
            m[y,x]=1-m[y,x];m.flat[k]=1-m.flat[k]
        assert m.sum()==sites and not checker(m).any()
    return a
def measures(F):
    cov=np.linalg.inv(F)
    ev=np.linalg.eigvalsh(cov)
    return dict(weak=float(np.sqrt(ev[-1])),strong=float(np.sqrt(ev[0])),
                rms=float(np.sqrt(ev.sum())),condition=float(ev[-1]/ev[0]))
