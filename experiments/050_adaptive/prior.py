"""Reusable G1/G2 response dictionaries at a fixed, 28 keV reference (no query of test hardware)."""
from world import *
def dictionary(sp):
    eye=t.eye(36,dtype=t.double,device='cuda').view(36,6,6)
    z=t.zeros_like(eye)
    op=BatchCell(sp,fp=t.double)
    base=op.signal(t.stack([z[:1],z[:1]],1)).flatten(-2)[0,:,:1]
    def side(u):
        which=t.stack(([eye,z],[z,eye])[u],1)
        v=((op.signal(which)-op.signal(-which))*.5).flatten(-2)
        d=v[:,:,1+2*u:3+2*u]
        d=(d-base*d.sum(-1,keepdim=True)/base.sum(-1,keepdim=True))/base.sqrt()
        return 4*d.flatten(-2).permute(1,2,0,3)
    L=t.stack([side(0),side(1)],1).flatten(1,3)
    return L@L.mT
def prior(G,ix,tiles):
    x=tiles[ix].reshape(-1,2,36)
    # The 4 derivatives (two layers by two coordinates) projected through the Gram matrix.
    x=x.repeat_interleave(2,dim=1)
    f=t.einsum('bik,vikjl,bjl->bvij',x,G.reshape(2,4,36,4,36),x)
    a=f[:,:,:2,:2];b=f[:,:,:2,2:]+a # build common shift
    c=b+b.mT-a+f[:,:,2:,2:]
    val=(a-b@t.linalg.pinv(c,hermitian=True,rtol=1.e-9)@b.mT).sum(1)
    return t.linalg.eigvalsh(val).clamp_min(1.e-8).rsqrt()
def run(s,D):
    arch=np.load('data/'+s+'.npz');X=arch['X']
    x=t.tensor(X,device='cuda');mask=t.tensor(T,dtype=t.double,device='cuda')
    leg=[]
    for g in D:
        leg.append(t.cat([prior(g,w,mask) for w in x.split(128)]).view(*X.shape[:2],2))
    y=t.stack(leg,1).float().cpu().numpy()
    assert np.isfinite(y).all()
    np.save(f'data/P_{s}.npy',y)
    print(s,y.shape,np.median(y),flush=True)
if __name__=='__main__':
    init()
    with t.inference_mode():
        D=t.stack([dictionary(equip(System(),k)) for k in range(8)])
        t.save(D,'weights/dict.pt')
        for s in sys.argv[1:]:
            while not Path('data/'+s+'.npz').exists():time.sleep(3)
            time.sleep(1)
            run(s,D)
