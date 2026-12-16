"""Differentiable design model for the interior of 16 repeated 12 um cells.
The finite-window validator is implemented independently in finite.py.
"""
from common import *
import torch as t
t.set_num_threads(2)
t.set_num_interop_threads(1)

class Cell:
    def __init__(self,spec=System(),s=8,m=7,fp=t.float32):
        self.spec=sp=spec
        self.s=s;self.n=n=12*s
        self.fp=fp
        def real(x):return t.as_tensor(x,dtype=fp)
        def comp(x):return t.as_tensor(x,dtype=t.complex64 if fp==t.float32 else t.complex128)
        # Discrete mask cells at (i+.5)/2. Integrate each rectangle analytically.
        k=np.rint(np.fft.fftfreq(n)*n);f=k/12.
        f2=f[None,:]**2+f[:,None]**2
        self.idx=t.as_tensor(k.astype('i8')%24)
        v=(n/24)*np.sinc(k/24)*np.exp(1j*np.pi*k*(1/n-1/24)-2*(np.pi*sp.edge*f)**2)
        v[abs(k)==n//2]=0
        self.h=comp(v[:,None]*v[None,:])
        self.der=comp(-2j*np.pi*.001*np.stack([np.broadcast_to(f,(n,n)),np.broadcast_to(f[:,None],(n,n))]))
        self.prop=[comp(np.exp(-1j*np.pi*wl(sp.energy)*dist*f2)) for dist in [sp.gap,sp.air,sp.z]]
        self.source=real(np.exp(-2*(np.pi*sp.angular)**2*f2))
        x=(np.arange(n)+.5)/s
        bars=.5+sum(np.sinc(r*.5)*np.cos(r*2*np.pi*(x-sp.origin)/sp.pitch) for r in range(1,m+1))
        self.grating=comp(1+(sp.g1bar-1)*bars)
        step=sp.pitch/2
        A=pupil(x-sp.origin-sp.bias-step*np.arange(sp.steps)[:,None]/sp.steps,step,1/s)
        A=sp.au+(1-sp.au)*A
        coord=np.arange(12)[:,None]+.5
        P=sum(ndtr((coord+.5-x+shift)/sp.blur)-ndtr((coord-.5-x+shift)/sp.blur) for shift in [-12,0,12])/s
        self.left=real(P)
        self.right=real((A[:,None,:]*P).reshape(-1,n).T)
        self.K=sp.photons*sp.eff*.5/sp.steps
        self.bulk,self.ca,self.cb=sp.factors()
    def spectrum(self,layers):
        b=t.fft.fft2(layers)
        return b.index_select(1,self.idx).index_select(2,self.idx)*self.h
    def fields(self,layers,d=None):
        a,b=self.spectrum(layers)
        if d is not None:
            a=a*t.exp(self.der[0]*(d[0]+d[2])+self.der[1]*(d[1]+d[3]))
            b=b*t.exp(self.der[0]*d[2]+self.der[1]*d[3])
        # Exact directional derivatives of the smooth transmitted amplitude w.r.t. nm.
        P,Q,Z=self.prop
        A=t.fft.ifft2(t.cat([a[None],a*self.der])*P)*self.ca
        B=t.fft.ifft2(t.cat([b[None],b*self.der]))*self.cb
        upper=1+A[0];lower=1+B[0]
        f=t.cat([(upper*lower)[None],A[1:]*lower,upper*B[1:]])*self.bulk
        f=t.fft.ifft2(t.fft.fft2(f)*Q)
        trans=t.stack([f,f.transpose(-1,-2)])*self.grating
        g=t.fft.ifft2(t.fft.fft2(trans)*Z)
        c=t.cat([g[:,:1].abs().square(),2*(g[:,:1].conj()*g[:,1:]).real],1)
        if self.spec.angular>0:c=t.fft.ifft2(t.fft.fft2(c)*self.source).real
        y=((self.left@c)@self.right).reshape(2,5,12,self.spec.steps,12).transpose(2,3)*self.K
        return y
    def information(self,layers,d=None):
        y=self.fields(layers,d).flatten(-2)
        mu=y[:,:1].clamp_min(1e-5)
        J=t.cat([y[:,1:3],y[:,1:3]+y[:,3:]],1)
        # Project out an independent unknown illumination amplitude for every frame.
        J=(J-mu*J.sum(-1,keepdim=True)/mu.sum(-1,keepdim=True))/mu.sqrt()
        J=J.flatten(-2)
        F=(J@J.transpose(-1,-2))*16.
        # Two arbitrary translations per view; only the layer shift is shared.
        A,B,C=F[:,:2,:2],F[:,:2,2:],F[:,2:,2:]
        return (A-B@t.linalg.solve(C+t.eye(2,dtype=self.fp)*1e-10,B.transpose(-1,-2))).sum(0)
    def evaluate(self,mask,d=None):
        a=t.as_tensor(mask,dtype=self.fp)
        return measures(self.information(a,d).detach().numpy())
def loss(F):
    # trace(F^-1) penalizes anisotropy and noise in both coordinates. Smooth even at equal eigenvalues.
    v=F[0,0]+F[1,1]
    det=F[0,0]*F[1,1]-F[0,1]*F[1,0]
    return t.log(v.clamp_min(1e-12))-t.log(det.clamp_min(1e-16))
def checks():
    a=np.random.default_rng(875).normal(size=(2,24,24))
    mask=binary(a)
    q=Cell(fp=t.float64)
    x=t.tensor(a,dtype=t.float64,requires_grad=True)
    y=loss(q.information(x.sigmoid()))
    y.backward()
    u=t.tensor(np.random.default_rng(17).normal(size=a.shape),dtype=t.float64)
    slope=float((u*x.grad).sum())
    with t.no_grad():
        fd=float((loss(q.information((x+1e-5*u).sigmoid()))-loss(q.information((x-1e-5*u).sigmoid())))/2e-5)
        assert abs(slope-fd)<1e-6*abs(slope)+1e-8
        x=t.tensor(mask,dtype=t.float64)
        h=1.e-2
        jp=q.fields(x,[h,0,0,0])[:,0]
        jm=q.fields(x,[-h,0,0,0])[:,0]
        J=q.fields(x)[:,1]
        rel=float(t.linalg.vector_norm((jp-jm)/(2*h)-J)/t.linalg.vector_norm(J))
        assert rel<1.e-6
        a=q.fields(x)
        assert a[:,0].min()>0
        r=dict(analytic=slope,difference=fd,jacobian_relerror=rel,geom=design_diagnostics(mask),
               min_mu=float(a[:,0].min()),metrics=q.evaluate(mask))
        put(out/'gradient_check.json',r)
        print(r)
if __name__=='__main__':checks()
