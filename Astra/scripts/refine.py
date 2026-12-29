"""Regularized scan fit and multi-view camera textures for stationary cars."""
import cv2
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from views import Views
from common import CLEAN, GEOM, USD, EXTRACT

def fit(p, f, q):
    # Approximate barycentric correspondences on each triangle. Solve for
    # smooth vertex offsets, anchored at the initial loft where data is missing.
    if len(q)<100:
        return p
    weights = np.array([[i,j,7-i-j] for i in range(8) for j in range(8-i)])/7
    edge = np.unique(np.sort(f[:,[[0,1],[1,2],[0,2]]].reshape(-1,2),1),axis=0)
    G = sparse.csr_matrix((np.tile([1.,-1.],len(edge)),(np.arange(len(edge)).repeat(2),edge.ravel())),shape=(len(edge),len(p)))
    reg = 2.5*G.T@G + .65*sparse.eye(len(p))
    x = p.copy()
    for _ in range(5):
        samples = (weights @ x[f]).reshape(-1,3)
        d,k = cKDTree(samples).query(q)
        ok = d<.22
        tri = f[k[ok]//len(weights)]
        w = weights[k[ok]%len(weights)]
        a,b,c = x[tri].transpose(1,0,2)
        n = np.cross(b-a,c-a)
        n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-8)
        A = sparse.csr_matrix((w.ravel(),(np.arange(len(tri)).repeat(3),tri.ravel())),shape=(len(tri),len(x)))
        e = ((q[ok]-A@x)*n).sum(1)
        rhs = A@(x-p)+n*e[:,None]
        W = A.T.multiply(1/(1+(e/.09)**2)).tocsr()
        delta = sparse.linalg.spsolve(W@A+reg,W@rhs)
        delta /= np.maximum(1,np.linalg.norm(delta,axis=1,keepdims=True)/.16)
        x = p+delta
    return x

def prepare(cars, loft):
    data = np.load(CLEAN/'map.npz')
    q = data['p'][np.isin(data['cls'],[13,14]) & (data['hag']>.23)]
    tree = cKDTree(q)
    zref = float(np.load(GEOM/'ground.npz')['z_ref'])
    result = []
    for car in cars:
        p,fp,fg,belt = loft(car)
        f = np.vstack((fp,fg))
        center = np.array([car['x'],car['y'],car['z']+zref])
        R = Rotation.from_euler('z',car['yaw']).as_matrix()
        pts = (q[tree.query_ball_point(center,car['length'])]-center)@R
        pts = pts[(abs(pts[:,:2]) < [car['length']/2+.2,car['width']/2+.2]).all(1)]
        p = fit(p,f,pts)
        result.append((p,fp,fg,belt,p@R.T+center))
    return result

def project(models):
    # Visibility tested against all modeled cars. Select up to six complementary
    # views per car. Do not copy background pixels outside the instance mask.
    views = Views()
    scene = EmbreeScene()
    meshes = [TriangleMesh(scene,m[4].astype('f'),np.vstack(m[1:3]).astype('i')) for m in models]
    for i,(p,fp,fg,_,world) in enumerate(models):
        f = np.vstack((fp,fg))
        tris = world[f]
        mid = tris.mean(1)
        norm = np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
        area = np.linalg.norm(norm,axis=1)
        norm /= np.maximum(area[:,None],1e-10)
        candidates = []
        for k,M in enumerate(views.T):
            o = M[:3,3]
            if np.linalg.norm(o-mid.mean(0))>23:
                continue
            u,z = views.project(k,world)
            if z.min()<.3:
                continue
            inside = ((u>[5,5])&(u<[1922,1194])).all(1)
            if inside.mean()<.22:
                continue
            d = mid-o
            r = np.linalg.norm(d,axis=1)
            d /= r[:,None]
            vis = scene.run(np.tile(o,(len(d),1)).astype('f'),d.astype('f'),query='INTERSECT',output=True)
            score = np.maximum(0,-(norm*d).sum(1))**1.5 / (r+2)
            score *= (abs(vis['tfar']-r)<.04)&inside[f].all(1)
            if score.max()<.015:
                continue
            candidates.append((k,u,score))
        # Greedy selection maximizes area-weighted improvement, with a bias
        # toward a single image per connected patch to reduce seams.
        best = np.zeros(len(f))
        uv = np.zeros((len(f),3,2),'f')
        tile = 768
        atlas = np.zeros((tile*2,tile*3,3),'u1')
        n = 0
        while candidates and n<6:
            gain = np.array([np.maximum(0,s-best*1.25)@area for _,_,s in candidates])
            if gain.max()<.002:
                break
            k,u,s = candidates.pop(gain.argmax())
            name = views.items[k]['file']
            labels = cv2.imread(str(CLEAN/'labels'/(name[:-4]+'.png')),cv2.IMREAD_UNCHANGED)
            pix = u[f].mean(1).round().astype(int).clip([0,0],[1927,1199])
            lab = labels[pix[:,1],pix[:,0]]
            s *= np.isin(lab[:,0],[13,14])
            if not s.any():
                continue
            inst = np.bincount(lab[:,1],weights=s*area).argmax()
            mask = (labels[:,:,1]==inst)&np.isin(labels[:,:,0],[13,14])
            s *= lab[:,1]==inst
            sel = s>np.maximum(.011,1.25*best)
            if area[sel].sum()<.025:
                continue
            img = cv2.imread(str(EXTRACT/'images'/name))
            lo = np.maximum(0,np.floor(u[f[sel]].min((0,1))).astype(int)-6)
            hi = np.minimum([1928,1200],np.ceil(u[f[sel]].max((0,1))).astype(int)+6)
            x,y = lo
            a,b = hi
            crop = img[y:b,x:a].copy()
            mask = mask[y:b,x:a]
            # Extend actual car colors into masked margins without copying
            # people, other vehicles or the street into the texture.
            from scipy.ndimage import distance_transform_edt
            idx = distance_transform_edt(~mask,return_distances=False,return_indices=True)
            crop = crop[tuple(idx)]
            tx,ty = n%3*tile,n//3*tile
            atlas[ty:ty+tile,tx:tx+tile] = cv2.resize(crop,(tile,tile))
            uv[sel] = ((u[f[sel]]-lo+.5)/(hi-lo)+[n%3,n//3])/[3,2]
            best[sel] = s[sel]
            n+=1
        uv[:,:,1] = 1-uv[:,:,1]
        name = f'auto_{i:02d}.jpg'
        if n:
            assert cv2.imwrite(str(USD/'textures'/name),atlas,[cv2.IMWRITE_JPEG_QUALITY,94])
        print(f'Auto {i:02d}: {n} views, {area[best>0].sum()/area.sum():.0%} surface',flush=True)
        yield uv,best>0,name
