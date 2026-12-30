"""Refine leaf quad sizes using actual free-space and return evidence."""
import embreex.mesh_construction as mc
from embreex.rtcore_scene import EmbreeScene
from common import *

def rays():
    s = np.load(SLAM/'trajectory.npz')
    tr, X = Trajectory(s['t'],s['T']), s['T_ins_lidar']
    scans = Scans()
    z_ref = float(np.load(GEOM/"ground.npz")["z_ref"])
    for i in range(1,len(scans),3):
        if i%25 == 0: # reserve the comparison scans for evaluation of this step
            continue
        p,_,t = scans[i]
        ref = scans.stamp[i]+.043
        M = tr(ref)[0] @ X
        M[2,3] -= z_ref
        q = apply(inv(X),deskew(p,t,tr,X,ref))[::2]
        r = np.linalg.norm(q,axis=1)
        ok = (r>2)&(r<60)
        d = (q[ok]/r[ok,None]) @ M[:3,:3].T
        yield M[:3,3].astype('f'), d.astype('f'), r[ok].astype('f')

def main():
    v = np.load(GEOM/'objects.npz')['leaf_v'].reshape(-1,4,3)
    c = v.mean(1,keepdims=True)
    faces = (4*np.arange(len(v))[:,None,None]+np.array([[0,1,2],[0,2,3]])).reshape(-1,3).astype('i')
    samples = list(rays())
    scale = np.ones(len(v),'f')
    for j in range(4):
        sc = EmbreeScene()
        geom = mc.TriangleMesh(sc,(c+(v-c)*scale[:,None,None]).reshape(-1,3),faces)
        good,bad = np.zeros((2,len(v)),int)
        for o,d,r in samples:
            h = sc.run(np.tile(o,(len(d),1)),d,query="INTERSECT",output=True)
            k = h['primID']//2
            e = h['tfar']-r
            tol = .24+.017*r
            np.add.at(good,k[(k>=0)&(abs(e)<tol)],1)
            np.add.at(bad,k[(k>=0)&(e < -tol)],1)
        print(j,good.sum(),bad.sum(),scale.mean(),flush=True)
        shrink = (bad>=2)&(bad>1.3*good)
        scale[shrink] *= np.where(bad[shrink]>4*good[shrink],.51,.79)
        scale = np.maximum(scale,.22)
    np.save(GEOM/'leaf_scale.npy',scale)

if __name__=='__main__':
    main()
