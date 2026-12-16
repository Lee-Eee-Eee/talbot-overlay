"""Batch implementation of the periodic forward and sensitivity model for the routing-library search."""
from periodic import *
def setup(device='cuda'):
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    if device.startswith('cuda'):
        gpu=t.cuda.get_device_properties(0)
        print(gpu.name,t.__version__,flush=True)
        t.cuda.set_per_process_memory_fraction(.49)
class BatchCell:
    def __init__(self,sp=System(),s=8,m=7,device='cuda',fp=t.float32):
        self.cell=q=Cell(sp,s,m,fp)
        self.n=q.n
        for field in ['h','idx','der','grating','source','left','right']:
            setattr(self,field,getattr(q,field).to(device))
        self.prop=[v.to(device) for v in q.prop]
        self.device=device
        self.ridge=t.eye(2,dtype=fp,device=device)*1.e-10
    def prepare(self,layers,d=None):
        # Codebook may be 6x6 (2um), 12x12 (1um) or 24x24 (0.5um).
        ratio=24//layers.shape[-1]
        if ratio>1:layers=layers.repeat_interleave(ratio,-1).repeat_interleave(ratio,-2)
        f=t.fft.fft2(layers).index_select(-1,self.idx).index_select(-2,self.idx)*self.h
        if d is not None:
            f=f*t.exp(d[...,0,None,None]*self.der[0]+d[...,1,None,None]*self.der[1])
        return f
    def signal(self,layers,d=None):
        q=self.cell
        B=len(layers)
        a,b=self.prepare(layers,d).unbind(1)
        P,Q,Z=self.prop
        A=t.fft.ifft2(t.cat([a[:,None],a[:,None]*self.der],1)*P)*q.ca
        C=t.fft.ifft2(t.cat([b[:,None],b[:,None]*self.der],1))*q.cb
        upper=1+A[:,:1];lower=1+C[:,:1]
        f=t.cat([upper*lower,A[:,1:]*lower,upper*C[:,1:]],1)*q.bulk
        f=t.fft.ifft2(t.fft.fft2(f)*Q)
        trans=t.stack([f,f.transpose(-1,-2)],1)*self.grating
        g=t.fft.ifft2(t.fft.fft2(trans)*Z)
        c=t.cat([g[:,:,:1].abs().square(),2*(g[:,:,:1].conj()*g[:,:,1:]).real],2)
        if q.spec.angular>0:c=t.fft.irfft2(t.fft.rfft2(c)*self.source[...,:self.n//2+1],s=(self.n,self.n))
        # Two separable gaussian-pixel integrations, G2 aperture included in right.
        h=(self.left@c.flatten(0,2))@self.right
        return h.reshape(B,2,5,12,q.spec.steps,12).transpose(3,4)*q.K
    def info(self,layers,d=None):
        y=self.signal(layers,d).flatten(-2)
        mu=y[:,:,:1].clamp_min(1e-5)
        J=t.cat([y[:,:,1:3],y[:,:,1:3]+y[:,:,3:]],2)
        J=(J-mu*J.sum(-1,keepdim=True)/mu.sum(-1,keepdim=True))*mu.rsqrt()
        J=J.flatten(-2)
        F=(J@J.transpose(-1,-2))*16
        A,B,C=F[:,:,:2,:2],F[:,:,:2,2:],F[:,:,2:,2:]
        # analytic inverse for 2x2
        inv=t.stack([C[...,1,1],-C[...,0,1],-C[...,1,0],C[...,0,0]],-1).reshape_as(C)
        det=C[...,0,0]*C[...,1,1]-C[...,0,1]*C[...,1,0]
        S=(A-B@(inv/det.clamp_min(1e-18)[...,None,None])@B.transpose(-1,-2)).sum(1)
        return S
    def evaluate(self,layers,d=None):
        G=self.info(layers,d)
        X,Y,Z=G[:,0,0],G[:,1,1],(G[:,0,1]+G[:,1,0])*.5
        axis=((X-Y)**2+4*Z**2).sqrt()
        return t.stack([((X+Y-axis)*.5).clamp_min(1.e-10).rsqrt(),((X+Y+axis)*.5).clamp_min(1.e-10).rsqrt(),X,Y,Z],1)
def batch_eval(tiles,idx,model,bs=192,offsets=None):
    a=[]
    for i in range(0,len(idx),bs):
        ids=idx[i:i+bs]
        d=None if offsets is None else offsets[i:i+bs]
        a.append(model.evaluate(tiles[ids],d))
    return t.cat(a,0)
def benchmark():
    setup()
    A=np.load(out/'rect_tiles.npy')
    ix=np.random.default_rng(2829).integers(0,len(A),(3072,2))
    layers=t.tensor(A[ix[:8]].repeat(4,-1).repeat(4,-2),dtype=t.double)
    for pitch in [4,6]:
        sp=System(pitch=pitch)
        model=BatchCell(sp)
        X=Cell(sp,fp=t.double)
        y1=t.stack([X.fields(x) for x in layers]).numpy()
        y2=model.signal(layers.to('cuda',t.float)).cpu().numpy()
        g1=t.stack([X.information(x) for x in layers]).numpy()
        g2=model.info(layers.to('cuda',t.float)).cpu().numpy()
        err=float(np.max(abs(y1-y2)[:,:,:1]/y1[:,:,:1]))
        jacerr=float(np.linalg.norm(y1[:,:,1:]-y2[:,:,1:])/np.linalg.norm(y1[:,:,1:]))
        infoerr=float(np.max(np.abs(np.linalg.eigvalsh(g2)/np.linalg.eigvalsh(g1)-1)))
        print('GPU vs CPU errors',err,jacerr,infoerr,flush=True)
        assert err<1.e-4 and jacerr<1.e-4 and infoerr<1.e-3
        tiles=t.tensor(A,dtype=t.float,device='cuda')
        ids=t.tensor(ix,device='cuda')
        y=batch_eval(tiles,ids[:384],model);t.cuda.synchronize()
        ts=time.time()
        y=batch_eval(tiles,ids,model);t.cuda.synchronize()
        print('throughput',len(ids)/(time.time()-ts),'pairs/s','quantiles',np.quantile(y.cpu().numpy()[:,0],[0,.5,.98,1]),'peak GB',t.cuda.max_memory_allocated()/1e9,flush=True)
    put(out/'gpu_check.json',dict(cpu_gpu_rel_counts=err,rel_jac=jacerr,rel_F=infoerr,device=t.cuda.get_device_name(0)))
def labels(n=262144):
    setup()
    A=np.load(out/'rect_tiles.npy')
    indices=np.random.default_rng(28202).permutation(len(A))
    tiles=t.tensor(A,device='cuda',dtype=t.float32)
    split=dict(train=indices[:14290],val=indices[14290:16077],test=indices[16077:])
    assert len(set.intersection(set(split['train']),set(split['val'])))==0
    np.savez(out/'routing_split.npz',**split)
    for key,L in split.items():
        k=n if key=='train' else 16384
        rng=np.random.default_rng([28203,len(L)])
        idx=rng.choice(len(L)**2,k,replace=False)
        ids=np.stack([L[idx//len(L)],L[idx%len(L)]],1)
        for p in [4,6]:
            model=BatchCell(System(pitch=p));path=out/f'routing_{key}_{p}.npz'
            if path.exists():
                assert len(np.load(path)['x'])==k
                continue
            t0=time.time()
            vals=[]
            for first in range(0,k,16384):
                ix=t.tensor(ids[first:first+16384],device='cuda')
                y=batch_eval(tiles,ix,model,192).cpu().numpy()
                assert np.isfinite(y).all() and (y[:,0]>0).all()
                vals.append(y)
                print(key,p,first+len(y),round(time.time()-t0,2),round(float(np.median(y[:,0])),3),'nm',flush=True)
            np.savez(path,x=ids.astype('i4'),y=np.concatenate(vals))
if __name__=='__main__':
    if sys.argv[1]=='bench':benchmark()
    elif sys.argv[1]=='labels':labels(*map(int,sys.argv[2:]))
