"""Finite nonperiodic test fields: independent rectangle integration and full-plane Fresnel propagation.
This module deliberately does not import the periodic design solver. It accepts GDS rectangle coordinates.
Integrate a step over the phase grating and the analyzer mask; no grating-order demodulation in inference.
"""
from layouts import *
import torch as t
from scipy.special import erf
from scipy import fft
t.set_num_threads(2)
t.backends.cuda.matmul.allow_tf32=False
t.backends.cudnn.allow_tf32=False

def coeff(sp):
    return dict(wavelength=wl(sp.energy),si=alpha('Si',sp.energy),ox=alpha('SiO2',sp.energy),cu=alpha('Cu',sp.energy),
               g1=sp.g1bar,au=sp.au)
def cpu(tag,sp=System(),s=8,m=7,pad=96,d=(0.,0.),stage=(0.,0.),view=0,size=72):
    """Independent NumPy double precision implementation for unit checks."""
    x=(np.arange(pad*s)+.5)/s-pad/2
    nu=fft.fftfreq(len(x),1/s)
    ksq=nu[:,None]**2+nu[None,:]**2
    def prop(a,z):
        return fft.ifft2(fft.fft2(a,workers=2)*np.exp(-1j*np.pi*wl(sp.energy)*z*ksq),workers=2)
    def occ(r,shift):
        def segment(j):
            y=x[:,None]-shift[j]/1000
            return ndtr((y-r[:,j])/sp.edge)-ndtr((y-r[:,j+2])/sp.edge)
        return segment(1)@segment(0).T
    upper,lower=layout(tag)
    a,b,c=sp.factors()
    u=prop(1+b*occ(upper,np.add(d,stage)),sp.gap)*(1+c*occ(lower,stage))*a
    u=prop(u,sp.air)
    if view:u=u.T
    grating=sum(np.sinc(q*.5)*np.cos(q*2*np.pi*(x-sp.origin)/sp.pitch) for q in range(1,m+1))+.5
    image=abs(prop(u*(1+grating*(sp.g1bar-1)),sp.z))**2
    I=fft.ifft2(fft.fft2(image)*np.exp(-2*(np.pi*sp.angular)**2*ksq)).real
    D=(np.arange(size)+.5-size/2)[:,None]
    detector=(ndtr((D+.5-x)/sp.blur)-ndtr((D-.5-x)/sp.blur))/s
    # integrate G2 by clipping against supports of clear stripes.
    p=sp.pitch/2
    out=[]
    for j in range(sp.steps):
        off=sp.origin+sp.bias+j*p/sp.steps
        center=np.rint((x-off)/p)*p+off
        g=(np.minimum(x+.5/s,center+p/4)-np.maximum(x-.5/s,center-p/4)).clip(0)*s
        val=(detector@I*(g+(1-g)*sp.au))@detector.T
        out.append(val if view==0 else val.T)
    return np.stack(out)*sp.photons*sp.eff/(2*sp.steps)
def physical_info(a):
    """Input 9 x 2 x 11 x H x W expected counts (zero, +-dx, +-dy, +-tx, +-ty); +/-6 nm."""
    y=np.asarray(a,dtype='f8')
    mu=y[0].reshape(2,11,-1)
    jac=((y[2:9:2]-y[1:9:2])/12).reshape(4,2,11,-1).transpose(1,0,2,3)
    jac=jac-mu[:,None]*(jac.sum(-1,keepdims=True)/mu[:,None].sum(-1,keepdims=True))
    J=(jac/np.sqrt(mu[:,None])).reshape(2,4,-1)
    F=J@J.transpose(0,2,1)
    infos=[]
    for v in [0,1]:
        A=F[v,:2,:2];B=F[v,:2,2:];C=F[v,2:,2:]
        infos.append(A-B@np.linalg.solve(C,B.T))
    return np.stack(infos)
def cal_points(h=6.):
    x=np.vstack([np.zeros(4),np.stack([-np.eye(4),np.eye(4)],1).reshape(8,4)*h])
    return dict(d=x[:,:2],t=np.tile(x[:,None,2:],(1,2,1)))
class Finite:
    """Separable Gaussian-integrated rectangles, frame-wise grating offsets, two shifted acquisitions.
    x increases along columns and y increases along rows in object coordinates.
    Parameters in um except d and t in nm. Each spectrum uses incoherent intensity addition.
    """
    def __init__(self,sp=System(),s=8,m=7,pad=96,device='cuda',size=72,fp=t.float32):
        self.sp=sp;self.s=s;self.n=n=pad*s;self.fp=fp;self.device=device;self.size=size
        self.origins={}
        self.x=self.real((np.arange(n)+.5)/s-pad/2)
        self.det=self.real((np.arange(size)+.5-size/2))
        self.step=self.real(np.arange(sp.steps)*sp.pitch/2/sp.steps)
        nu=fft.fftfreq(n,1/s)
        self.nu2=self.real(nu[:,None]**2+nu[None,:]**2)
        self.cut=m
        self.c=self.real(np.sinc(.5*np.arange(1,m+1)))
        self.phi=self.real(2*np.pi*np.arange(1,m+1)/sp.pitch)
        self.propagators={}
    def real(self,a):return t.as_tensor(a,dtype=self.fp,device=self.device)
    def proj(self,r,shift,blur,cd):
        # Separate x/y integrated Gaussian edges. CD changes the narrow dimension only.
        short=((r[:,:,3]-r[:,:,1])<(r[:,:,2]-r[:,:,0]))
        def axis(j):
            z=self.x[None,:,None]-shift[:,j,None,None]*.001
            edge=1/(math.sqrt(2)*blur[:,None,None])
            half=(short if j else ~short)*cd[:,None]*.5
            a=(z-(r[:,None,:,j]-half[:,None]))*edge
            b=(z-(r[:,None,:,j+2]+half[:,None]))*edge
            return (a.erf_()-b.erf_())*.5
        return t.bmm(axis(1),axis(0).transpose(1,2))
    def propagation(self,e):
        if e not in self.propagators:
            self.propagators[e]=[t.exp((-1j*np.pi*wl(e)*z)*self.nu2) for z in [self.sp.gap,self.sp.air,self.sp.z]]
        return self.propagators[e]
    def batch(self,rects,conditions,energies=None,weights=None):
        """rects is a pair of rectangle arrays [R,4] or [B,R,4]. B determined by conditions['d']."""
        sp=self.sp
        B=len(conditions['d'])
        def param(name,base):
            v=self.real(conditions.get(name,base))
            if v.ndim==0:v=v.expand(B)
            return v
        move=param('d',0)
        stages=param('t',np.zeros((B,2,2)))
        top=param('top',sp.top);bot=param('bot',sp.bot);si=param('si',sp.si)
        cd_u=param('cd_u',0);cd_l=param('cd_l',0)
        edge=param('edge',sp.edge)
        blur=param('blur',sp.blur)
        angular=param('angular',sp.angular)
        origin=param('origin',sp.origin)
        shift=param('bias',sp.bias)
        jitter=param('jitter',np.zeros((B,2,sp.steps)))
        if energies is None:energies=[sp.energy]
        if weights is None:weights=[1.]
        assert len(weights)==len(energies) and abs(sum(weights)-1)<1.e-6
        R=[self.real(q) for q in rects]
        R=[q[None].expand(B,-1,-1) if q.ndim==2 else q for q in R]
        # illumination field, detector, analyzer
        a=(self.x[None,:,None]-origin[:,None,None])*self.phi
        g1=.5+(a.cos()*self.c).sum(-1)
        dx=self.det[None,:,None]-self.x[None,None,:]
        width=(math.sqrt(2)*blur)[:,None,None]
        P=((dx+.5)/width).erf()-((dx-.5)/width).erf()
        P*=.5/self.s
        p=sp.pitch/2
        pre=t.exp((-2*np.pi**2)*angular[:,None,None].square()*self.nu2[None,:,:self.n//2+1])
        field=[]
        for v in range(2):
            a=self.proj(R[0],stages[:,v]+move,edge,cd_u)
            b=self.proj(R[1],stages[:,v],edge,cd_l)
            if v:a=a.transpose(1,2).contiguous();b=b.transpose(1,2).contiguous()
            q=self.x[None,None,:]-origin[:,None,None]-shift[:,None,None]-self.step[None,:,None]-jitter[:,v,:,None]
            aperture=(.5+self.s*(p/4-((q+.5*p).remainder(p)-.5*p).abs())).clamp_(0,1)
            result=0.
            for e,w in zip(energies,weights):
                G,D,Z=self.propagation(float(e))
                cf=coeff(replace(sp,energy=e))
                cx=cf['cu']-cf['ox']
                bulk=t.exp(si*cf['si']+(2+top+bot)*cf['ox'])[:,None,None]
                U=1+a*t.expm1(top*cx)[:,None,None]
                U=t.fft.ifft2(t.fft.fft2(U)*G)*(1+b*t.expm1(bot*cx)[:,None,None])*bulk
                U=t.fft.ifft2(t.fft.fft2(U)*D)*(1+(cf['g1']-1)*g1)[:,None,:]
                U=t.fft.ifft2(t.fft.fft2(U)*Z)
                I=U.real.square()+U.imag.square()
                I=t.fft.irfft2(t.fft.rfft2(I)*pre,s=(self.n,self.n))
                transmission=cf['au']+(1-cf['au'])*aperture
                analyzer=(P[:,None]*transmission[:,:,None]).flatten(1,2)
                y=t.bmm(t.bmm(P,I),analyzer.transpose(1,2))
                z=y.reshape(B,self.size,sp.steps,self.size).transpose(1,2)
                result=result+w*(z if not v else z.transpose(-1,-2))
            field.append(result)
        return t.stack(field,1)*(sp.photons*sp.eff/(2*sp.steps))
    def means(self,tag,conditions,spectrum=None,bs=8):
        rects=layout(tag)
        opts={} if spectrum is None else dict(energies=spectrum[0],weights=spectrum[1])
        ans=[]
        for i in range(0,len(conditions['d']),bs):
            c={k:v[i:i+bs] for k,v in conditions.items()}
            ans.append(self.batch(rects,c,**opts).cpu().numpy())
        return np.concatenate(ans)
def verify(device):
    sp=System(pitch=6)
    tag='rect_963_2341'
    obj=Finite(sp,device=device)
    state=cal_points()
    got=obj.means(tag,state)
    rel=[]
    for i,v in [(0,0),(2,1),(4,1),(7,0)]:
        ref=cpu(tag,sp,d=state['d'][i],stage=state['t'][i,v],view=v)
        rel.append(float(np.max(np.abs(got[i,v]/ref-1))))
    print('relative count discrepancy',rel,'local metrics',measures(physical_info(got).sum(0)))
    assert max(rel)<2.e-5
    put(out/f'finite_check_{device}.json',dict(tag=tag,rel=rel,metrics=measures(physical_info(got).sum(0))))
if __name__=='__main__':verify(sys.argv[1])
