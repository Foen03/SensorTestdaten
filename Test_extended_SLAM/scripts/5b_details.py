"""Recover small surfaces observed repeatedly but missed by the first mesh."""
from importlib import import_module
from scipy.spatial import cKDTree
from usd_load import load
from common import *
u = import_module("5_usd")
vis = import_module("4d_visibility")

def collect(samples):
    base = u.Usd.Stage.Open(str(USD/"scene.usda"))
    if "./layers/details.usdc" in base.GetRootLayer().subLayerPaths:
        raise RuntimeError("Run 5_usd.py first to reset the base layer")
    stage,parts = load(USD/'scene.usda')
    scene = vis.EmbreeScene()
    off = np.cumsum([0]+[len(q['p']) for q in parts])
    geom = vis.mc.TriangleMesh(scene,np.concatenate([q['p'] for q in parts]),np.concatenate([q['f']+o for q,o in zip(parts,off)]).astype('i'))
    points = []
    for i,(o,d,r) in enumerate(samples):
        h = scene.run(np.tile(o,(len(d),1)),d,query='INTERSECT',output=True)
        ok = (r<35)&((h['primID']<0)|(h['tfar']-r>.24+.017*r))
        points.append(np.c_[o+d[ok]*r[ok,None],d[ok],np.full(ok.sum(),i,'f')])
    return np.concatenate(points)

def at_cars(q):
    """Points at cars shaped from raw points (4e): their mesh already is the measurement, plates would only hang in front of it."""
    out = np.zeros(len(q),bool)
    for c in load_json(GEOM/'cars.json'):
        if c['source']=='scan':
            a = (q-[c['x'],c['y'],c['z']])@np.array(c['rot'])
            out |= (abs(a)<[c['length']/2+.15,c['width']/2+.15,c['height']+.15]).all(1)
    return out

def main():
    samples = list(vis.rays())
    p = collect(samples)
    p = p[~at_cars(p[:,:3])]
    idx,inv_,n = np.unique(voxel_ids(p,.115),return_inverse=True,return_counts=True)
    lo,hi = np.full(len(n),np.inf),np.zeros(len(n))
    np.minimum.at(lo,inv_,p[:,6])
    np.maximum.at(hi,inv_,p[:,6])
    keep = (hi-lo>=2)&(n>=4)
    q = np.stack([(np.bincount(inv_,v)/n)[keep] for v in p[:,:6].T],1)
    if not len(q):
        return
    m = np.load(CLEAN/'map.npz')
    pts = m['p']
    pts[:,2] -= float(np.load(GEOM/'ground.npz')['z_ref'])
    mask = (m['hag']>.15)&m['has_rgb']&~np.isin(m['cls'],[0,1,9,10,11,12])
    d,k = cKDTree(pts[mask]).query(q[:,:3],workers=-1)
    ok = (d<.065)&(np.linalg.norm(q[:,3:],axis=1)>.6)
    rgb = m['rgb'][mask][k[ok]]
    cls = m['cls'][mask][k[ok]]
    c,N = q[ok,:3],q[ok,3:]
    if not len(c):
        return
    N /= np.linalg.norm(N,axis=1,keepdims=True)
    A = np.cross(N,[0,0,1])
    A /= np.maximum(1e-6,np.linalg.norm(A,axis=1,keepdims=True))
    B = np.cross(N,A)
    v = np.stack([c+.061*(x*A+y*B) for x,y in ((-1,-1),(-1,1),(1,1),(1,-1))],1).astype('f')
    scene = vis.EmbreeScene()
    faces = (4*np.arange(len(v))[:,None,None]+np.array([[0,1,2],[0,2,3]])).reshape(-1,3).astype('i')
    geom = vis.mc.TriangleMesh(scene,v.reshape(-1,3),faces)
    good,bad = np.zeros((2,len(v)),int)
    for o,d,r in samples:
        h = scene.run(np.tile(o,(len(d),1)),d,query='INTERSECT',output=True)
        k = h['primID']//2
        e = h['tfar']-r
        np.add.at(good,k[(k>=0)&(abs(e)<.15)],1)
        np.add.at(bad,k[(k>=0)&(e<-.3-.02*r)],1)
    st = u.new_layer('details.usdc')
    u.group(st,'/World/Details')
    names = load_json(CLEAN/'label_names.json')
    for j in np.unique(cls):
        sel = (cls==j)&(good>=3)&(good>=2*bad)
        if not sel.any():
            continue
        label = names.get(str(j),'unclassified')
        q = v[sel].reshape(-1,3)
        surf = u.mesh(st,f'/World/Details/Class_{j}',q,np.arange(len(q)).reshape(-1,4),np.repeat(u.pal_uv(rgb[sel]),4,0),double=True)
        u.label(surf.GetPrim(),label)
        u.bind(surf.GetPrim(),u.material(st,'DetailPalette',texture='palette.png'))
        print(label,sel.sum())
    st.Save()
    layer = u.Sdf.Layer.FindOrOpen(str(USD/'scene.usda'))
    layer.subLayerPaths.insert(0,'./layers/details.usdc')
    layer.Save()

if __name__=='__main__':
    main()
