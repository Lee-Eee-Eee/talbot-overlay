"""Finite mask construction. Coordinates in um, binary GDS rectangles, open surrounding oxide."""
from common import *
from scipy.ndimage import label,find_objects
from functools import lru_cache
centers=[(-18,18),(18,18),(-18,-18),(18,-18)]
def split_runs(m):
    # Maximal row stretches continued across consecutive rows. No gaps or overlaps.
    rectangles=[];work={}
    for y,v in enumerate(np.vstack([m,np.zeros_like(m[:1])])):
        edges=np.flatnonzero(np.diff(np.pad(v.astype(int),(1,1)))).reshape(-1,2)
        active={tuple(pair) for pair in edges}
        for pair in list(work):
            if pair not in active:
                rectangles.append([pair[0],work.pop(pair),pair[1],y])
        for pair in active:
            work.setdefault(pair,y)
    return np.array(rectangles,dtype=float)
def component_rects(tile):
    """Compact each copper island into a rectangle, only on the straight-route branch."""
    comp,num=label(tile,np.ones((3,3)))
    rects=[]
    for i,(y,x) in enumerate(find_objects(comp)):
        assert (comp[y,x]==i+1).all()
        rects.append([x.start,y.start,x.stop,y.stop])
    return np.array(rects,dtype=float)
def decode(tile,straight=True):
    a=np.asarray(tile)
    assert a.ndim==3 and a.shape[0]==2
    all_layers=[]
    for A in a:
        rects=(component_rects if straight else split_runs)(np.tile(A,(2,2)))*(12/A.shape[0])-12.
        layer=np.concatenate([rects+[x,y,x,y] for x,y in centers])
        all_layers.append(layer)
    return all_layers
def bars(p=8.,q=12.,w=2.,u=3.,style='exchange',phase=0.):
    """AB blocks swap the pitches. Each block contains an integer number of periods."""
    assert all(abs(24/i-round(24/i))<1e-9 for i in [p,q])
    result=[]
    for layer in [0,1]:
        pieces=[]
        for k,(x,y) in enumerate(centers):
            horizontal=k in [1,2]
            if style=='segregated' and layer!=int(k>=2):continue
            if style=='parallel':horizontal=False
            if style=='crossed':horizontal=horizontal^(layer==1)
            period,width=(p,w) if (k//2)==layer else (q,u)
            if style=='equal':period,width=p,w
            for i in range(round(24/period)):
                v=(i+.5)*period-12+(phase[layer] if isinstance(phase,(tuple,list)) else phase)
                assert abs(v)+.5*width<=12+1.e-6
                a=[v-.5*width,-12,v+.5*width,12]
                pieces.append(np.array(a if not horizontal else [a[1],a[0],a[3],a[2]])+[x,y,x,y])
        result.append(np.array(pieces))
    return result
@lru_cache(None)
def tiles():return np.load(out/'rect_tiles.npy')
def layout(tag):
    if tag.startswith('rect_'):
        a,b=map(int,tag.split('_')[1:]);return decode(tiles()[[a,b]])
    if tag.startswith('cell_') or tag.startswith('noise_'):
        mask=np.load(out/'cells'/(tag.split('_',1)[1]+'.npz'))['initial' if tag.startswith('noise_') else 'mask']
        return decode(mask,straight=False)
    if tag.startswith('run1_'):
        return decode(np.load(out/'one_um.npy')[list(map(int,tag.split('_')[1:]))])
    if tag=='swap8':return bars()
    if tag=='swap6':return bars(6,8,2,2)
    if tag=='swap4':return bars(4,6,1,1.5)
    if tag=='swap3':return bars(3,4,1,1)
    if tag=='swap15':return bars(1.5,12/7,.5,4/7)
    if tag=='cross':return bars(style='crossed')
    if tag=='split':return bars(style='segregated')
    if tag=='parallel':return bars(style='parallel')
    if tag=='same':return bars(style='equal')
    if tag.startswith('line_'):
        _,style,a,b=tag.split('_')
        return bars(style=style,phase=(float(a)-3.,float(b)-3.))
    if tag.startswith('ref-'):
        x,y,i,j=map(float,tag.split('-')[1:])
        return bars(x,y,i,j)
    raise KeyError(tag)
def density(rect,w=12.):
    # Rectangle-window intersection is piecewise bilinear in its lower left
    # corner. The maximum occurs at a breakpoint along each axis.
    def segments(lo,hi):
        pts=np.unique(np.concatenate([lo,hi,lo-w,hi-w]))
        return (np.minimum(pts[:,None]+w,hi)-np.maximum(pts[:,None],lo)).clip(0.)
    return float((segments(rect[:,0],rect[:,2])@segments(rect[:,1],rect[:,3]).T).max()/w**2)
def gap(r):
    delta=np.maximum(r[:,None,:2]-r[None,:,2:],r[None,:,:2]-r[:,None,2:])
    assert (delta.max(2)[np.triu_indices(len(r),1)]>=-1.e-8).all()
    dist=np.linalg.norm(np.maximum(delta,0.),axis=2)
    np.fill_diagonal(dist,np.inf)
    return float(dist.min())
def audit(tag,limit=2.):
    q=[]
    for layer,r in enumerate(layout(tag)):
        w=r[:,2:]-r[:,:2];assert np.min(w)>0
        cu=w.prod(1).sum()
        g=gap(r)
        check=dict(tag=tag,layer=layer,elements=len(r),area_um2=float(cu),aperture_density=float(cu/(4*24**2)),
            density_12_max=density(r),min_width=float(w.min()),min_length=float(w.max(1).min()),
            min_area=float(w.prod(1).min()),spacing_um=g)
        check['pass_2um']=(check['min_width']>=limit-1.e-8 and g>=limit-1.e-8 and check['density_12_max']<=.400000001
                       and check['min_area']>=4*limit-1.e-8 and check['min_length']>=4-1.e-8)
        q.append(check)
    return q
if __name__=='__main__':
    for name in ['swap8','swap6','swap4','swap3','rect_85_120','rect_382_1029']:
        print(audit(name)[0])
