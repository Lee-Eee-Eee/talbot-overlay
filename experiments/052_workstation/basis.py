"""Wave simulator and frozen model inference. No retraining or test labels in inference."""
from pathlib import Path
import sys, json, hashlib, math, os, time
from functools import lru_cache
from dataclasses import replace, asdict
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
A=D/'frozen'
HOME=Path.home()/'xray_overlay'/'talbot-overlay'
FINGERPRINT=hashlib.sha256((A/'sources.json').read_bytes()).hexdigest()
def verify():
    for name,h in json.loads((A/'sources.json').read_text()).items():
        f=ROOT/name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=h:
            raise ValueError(f'训练版本校验失败，请核对 {f.name}')
verify()
base=ROOT/'experiments'/'028_inverse_design'
code=ROOT/'experiments'/'050_adaptive'
sys.path[:0]=[str(base),str(code)]
import cell_gpu, finite
import read50 as rd, select50 as policy, eval_policy, prior, world
from frames import local,project,layout,cal_points,Finite,System
import numpy as np
import torch as t
for mod in (policy,eval_policy,rd): mod.dev='cpu'
for mod in (world,rd,policy,finite,cell_gpu,prior,eval_policy):
    if Path(mod.__file__).resolve().parent not in (base,code):raise ImportError(mod.__file__)
t.set_num_threads(3)
basic='rect_8155_10289'
scale=json.loads((A/'reader_lock.json').read_text())['scale']
def load(name):
    return t.load(A/(name+'.pt'),map_location='cpu',weights_only=True)
def reader_device(split,k):
    r=np.random.default_rng((530000 if split=='shift' else 520000)+k)
    u=r.uniform; shift=split=='shift'
    sp=System(energy=int(r.choice([24,32] if shift else [26,27,28,29,30])),
        pitch=6.,si=u(150,400),top=u(.8,1.3),bot=u(.8,1.3),gap=u(1,6),air=u(300,1600),
        edge=u(.045,.081),blur=u(.58,1.03) if not shift else u(.85,1.17),
        angular=u(.05,.21),origin=u(-.35,.35),bias=u(-.02,.02),distance_ratio=u(.92,1.08),
        photons=float(r.choice([60000,80000,120000])),g1_h=world.pi_height*u(.92,1.06),g2_h=u(85,115))
    return sp,r
def perturb(sp,r,n):
    def noise(f):return r.normal(0,f,size=n)
    return dict(t=r.uniform(-18,18,(n,2,2)),top=sp.top+noise(.006),bot=sp.bot+noise(.006),
        cd_u=noise(.006),cd_l=noise(.006),blur=sp.blur+noise(.005),edge=sp.edge+noise(.002),
        jitter=r.normal(0,.0015,(n,2,11)))
def field(sp,tag,shift,fine=False):
    rect=layout(tag)
    nominal=Finite(sp,s=8,m=7,pad=96,device='cpu')
    cal=nominal.batch(rect,cal_points())
    mu,eff,h,weak=project(cal)
    real=Finite(sp,s=12,m=11,pad=120,device='cpu') if shift or fine else nominal
    spec=dict(energies=[sp.energy-2,sp.energy,sp.energy+2],weights=[.23,.54,.23]) if shift else {}
    zero=real.batch(rect,dict(d=np.zeros((1,2))),**spec)[0] if real is not nominal else cal[0]
    return rect,cal,(mu,eff,h),weak,real,spec,zero
@lru_cache(1)
def readers():
    nets=[]
    for m in ['gain','unroll']:
        for seed in [501,502,503]:
            net=rd.Unroll(m)
            net.load_state_dict(load(f'read_{m}_{seed}'))
            nets.append(net.eval())
    return nets
def infer(raw,ref,st):
    # Only measured counts, independent reference and nominal sensitivity are visible here.
    mu,eff,h=st
    score=local(raw,ref,mu,eff)
    f=h.sum((0,1,3,4)); M=f[[0,1,1,2]].reshape(2,2)
    d=score.sum((1,2,4,5))@t.linalg.inv(M).T
    a=2*math.pi*t.arange(11)/11
    Q=t.stack([t.ones_like(a)]+[g(a*k)*math.sqrt(2) for k in (1,2,3) for g in (t.cos,t.sin)])
    x=t.einsum('ks,bvscij->bvkcij',Q,score).contiguous()
    H=t.einsum('ks,vscij->vkcij',Q,h)[None].expand(len(x),-1,-1,-1,-1,-1)
    nets=t.stack([net(x,H,d,f.expand(len(x),-1)) for net in readers()]).reshape(2,3,len(x),2)
    g,u=nets.mean(1)
    return dict(phys=d,gain=g,unroll=u,recal=u*scale),score,x,H,nets
@lru_cache(1)
def ranker():
    model=policy.ConditionalTower(t.zeros(2,len(world.fields)))
    model.load_state_dict(load('rank501'))
    net=policy.Policy(24+len(world.fields))
    net.load_state_dict(load('pi501'))
    return model.eval(),net.eval(),load('dict')
def search(split,k,strategy,custom=None):
    with np.load(A/(split+'_bank.npz')) as bank:
        pairs=bank['X'][k];seed=int(bank['seeds'][k])
    nom,b=world.spec(seed,split=='shift') if custom is None else (custom,custom)
    model,net,dicts=ranker()
    ix=t.tensor(pairs[None]); T=t.tensor(world.T,dtype=t.double)
    ref=t.stack([prior.prior(G,ix,T) for G in dicts])[None].float().log().clamp(-2,4)
    z,_=policy.embed((ix,policy.tensor([world.context(nom)]),ref,None),model)
    trace=[]; solutions=[]
    class Oracle:
        shape=(1,256)
        def gather(self,dim,col):
            j=int(col.item())
            if dim!=1 or len(trace)>=20 or j in [r['id'] for r in trace]:raise ValueError('选型轨迹无效')
            arm,idx=divmod(j,32)
            sp=world.equip(b,arm)
            a,c=map(int,pairs[idx])
            op=cell_gpu.BatchCell(sp,s=8,m=7,device='cpu',fp=t.float32)
            v=op.evaluate(T[[a,c]][None].float())[0,0]
            trace.append(dict(id=j,pair=[a,c],arm=arm,weak=float(v),prior=float(z[0,j,0].exp()),pitch=sp.pitch))
            solutions.append((sp,f'rect_{a}_{c}'))
            return v.log().view(1,1)
    oracle=Oracle()
    if strategy=='ref8':
        for arm in range(8):
            sp=world.equip(b,arm)
            op=cell_gpu.BatchCell(sp,s=8,m=7,device='cpu',fp=t.float32)
            v=op.evaluate(T[[8155,10289]][None].float())[0,0]
            trace.append(dict(id=arm,pair=[8155,10289],arm=arm,weak=float(v),pitch=sp.pitch))
            solutions.append((sp,basic))
    elif strategy=='gp':eval_policy.gp(z,oracle)
    else:
        enc=net.encode(z)
        ids=t.empty((1,0),dtype=t.long); obs=z[:,0,:0]
        for _ in range(20):
            logits=net.decision(z,enc,ids,obs)[0].scatter(1,ids,-1e6)
            col=logits.argmax(1,keepdim=True)
            obs=t.cat([obs,oracle.gather(1,col)],1);ids=t.cat([ids,col],1)
    j=int(np.argmin([p['weak'] for p in trace]))
    return *solutions[j],dict(queries=trace,winner=j,nominal=asdict(nom),seed=seed)
def demod(y,air):
    def fit(z):
        f=t.fft.rfft(z,dim=1)
        return f[:,0].real,f[:,1]
    a,b=fit(y);c,d=fit(air)
    if (a<=0).any() or (d.abs()<1e-6).any():raise ValueError('零阶或空场一阶响应过低')
    return t.stack([a/c,t.angle(b*d.conj()),(b.abs()/a)/(d.abs()/c)],1)
def air_scan(model,sp,spec):
    # Integrate an open beam separately at each energy. Remove only the uniform Si/oxide attenuation.
    blank=[np.zeros((1,4))]*2
    energies=spec.get('energies',[sp.energy]);weights=spec.get('weights',[1.])
    return sum(model.batch(blank,dict(d=np.zeros((1,2))),energies=[e],weights=[1.])[0]
        *(w/abs(replace(sp,energy=e).factors()[0])**2) for e,w in zip(energies,weights))
def options(body):
    if not isinstance(body,dict):raise ValueError('请求需要 JSON 对象')
    b=dict(split='held',index=0,design='base',dx=8,dy=0,seed=501,dose=1,noise='full',calibrate=False,params={})
    if set(body)-set(b):raise ValueError('未知配置项')
    b.update(body)
    if b['split'] not in ('held','shift') or b['design'] not in ('base','gp','rl','ref8','swap8','cross','same'):
        raise ValueError('请选择已有工况与标记')
    if b['noise'] not in ('full','ideal','poisson') or type(b['calibrate'])!=bool:raise ValueError('噪声配置错误')
    for k,l,h in [('index',0,47 if b['design'] not in ('rl','gp','ref8') else 511),('seed',0,2147483647),('dx',-26,26),('dy',-26,26),('dose',1,8)]:
        if type(b[k]) not in (int,float) or not l<=b[k]<=h or (k in ['index','seed','dose'] and type(b[k])!=int):
            raise ValueError(f'{k} 需在 {l} 到 {h} 之间')
    if math.hypot(b['dx'],b['dy'])>26:raise ValueError('向量长度超出训练范围 26 nm')
    if b['calibrate'] and b['noise']=='ideal':raise ValueError('零位标定需要启用计数噪声')
    ranges=dict(si=(120,430),top=(.55,1.65),bot=(.55,1.65),gap=(.8,7),air=(80,4500),energy=(22,34),edge=(.035,.1),blur=(.5,1.6),angular=(.04,.35),
        origin=(-1,1),bias=(-.05,.05),distance_ratio=(.7,1.3),pitch=(4,6),photons=(40000,160000),g1_h=(24,46),g2_h=(60,125))
    p=b['params']
    if not isinstance(p,dict):raise ValueError('参数格式错误')
    for k,v in p.items():
        if k not in ranges or type(v) not in (int,float) or not ranges[k][0]<=v<=ranges[k][1]:raise ValueError(f'{k} 超出支持范围')
        if k=='pitch' and v not in (4,6) or k=='energy' and int(v)!=v:raise ValueError('能量须为整数，G1 节距取 4 或 6 µm')
        if b['design'] in ('gp','rl','ref8') and k in ('pitch','g1_h','g2_h'):raise ValueError('联合选型自动设置光栅')
    return b

def serial(v):
    if isinstance(v, (np.ndarray,np.generic,t.Tensor)):return v.tolist()
    raise TypeError(str(type(v)))
def encode(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,default=serial,separators=(',',':'))
@t.inference_mode()
def simulate(body,progress=lambda _:None):
    b=options(body)
    started=time.monotonic()
    split=b['split'];shift=split=='shift';k=b['index'];choice=b['design']
    config=b['params']; trace=None
    progress('计算铜标记和光栅的组合')
    linked=choice in ('gp','rl','ref8')
    if linked:
        custom=None
        if config:
            with np.load(A/(split+'_bank.npz')) as bank:
                custom=replace(world.spec(int(bank['seeds'][k]),shift)[0],**config)
        sp,tag,trace=search(split,k,choice,custom)
        # The linked 051 study uses the as-built energy and refined grid in both cohorts.
        shift=False
    else:
        sp=replace(reader_device(split,k)[0],**config)
        tag=basic if choice=='base' else choice
    dose=b['dose']
    progress('计算零位及四个方向的正负微扰')
    rect,cal,st,weak,model,spec,zero=field(sp,tag,shift,fine=linked)
    rng=np.random.default_rng(b['seed'])
    gen=t.Generator().manual_seed(b['seed'])
    extra=t.Generator().manual_seed(b['seed']+2**32+1234)
    photon=lambda x:t.poisson(x,generator=gen)
    def expose(x):
        if b['noise']=='ideal':return x*dose
        # Same base exposure at every dose. Extra independent photons are added,
        # then normalized to the training exposure before local score formation.
        return photon(x)+(t.poisson(x*(dose-1),generator=extra) if dose>1 else 0)
    def shot(d):
        c=dict(d=np.asarray(d))
        if b['noise']=='full':c.update(perturb(sp,rng,len(d)))
        mean=model.batch(rect,c,**spec)
        return c,mean,expose(mean)
    progress('计算双向步进计数与独立零位参考')
    ref=expose(zero*16)/16
    c,expected,raw=shot([[b['dx'],b['dy']]])
    air=air_scan(model,sp,spec)
    pred,score,x,H,nets=infer(raw/dose,ref/dose,st)
    images=demod(raw[0],air*dose)
    null=[];threshold=None
    if b['calibrate']:
        for i in range(0,39,3):
            progress(f'独立零位标定 {i} / 39')
            z=shot(np.zeros((3,2)))[2]
            null.append(infer(z/dose,ref/dose,st)[0]['gain'])
        null=t.cat(null)
        threshold=float(null.norm(dim=1).sort().values[37])
    progress('保存计数、衬度与反演结果')
    valid=bool(max(weak)<26 and all(float(p.norm())<=26 for p in pred.values()))
    meta=dict(settings=b,system=asdict(sp),tag=tag,rect=rect,search=trace,crlb=weak/np.sqrt(dose),
        in_range=valid,incident=sp.photons*dose,
        z_mm=sp.z/1000,spec=spec or dict(energies=[sp.energy],weights=[1.]),perturbations=c,
        sampling=dict(s=model.s,pad=model.n//model.s,m=model.cut),calibration=dict(s=8,pad=96,m=7),
        estimates={key:y[0] for key,y in pred.items()},threshold=threshold,basis=FINGERPRINT,
        version=t.__version__,seconds=round(time.monotonic()-started,2))
    arrays=dict(counts=raw[0],reference=ref,air=air*dose,zero=zero*dose,expected=expected[0]*dose,contrasts=images,
        score=score[0],features=x[0],info=st[2],H=H[0],calibration=cal,networks=nets[:,:,0],
        null=null,**{k:v[0] for k,v in pred.items()})
    return meta,{k:np.asarray(v) for k,v in arrays.items()}
def persist(body,progress=lambda _:None):
    import datetime,base64
    meta,arrays=simulate(body,progress)
    key=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    here=HOME/'cases'/key
    here.mkdir(parents=True)
    meta['id']=key
    np.savez_compressed(here/'scan.npz',meta=encode(meta),**arrays)
    meta['sha256']=hashlib.sha256((here/'scan.npz').read_bytes()).hexdigest()
    (here/'config.json').write_text(encode(meta['settings']),encoding='utf8')
    (here/'result.json').write_text(encode(meta),encoding='utf8')
    return here
if __name__=='__main__':
    cfg=json.loads(Path(sys.argv[1]).read_text('utf-8-sig')) if len(sys.argv)>1 else {}
    path=persist(cfg,print)
    print(path)
    print(json.loads((path/'result.json').read_text(encoding='utf8'))['estimates'])
