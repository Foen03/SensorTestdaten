"""CPU ray casting of actual USD triangles and textures, without OpenGL."""
from functools import lru_cache
import sys
import cv2
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from pxr import Usd, UsdGeom
from common import *
from usd_load import load
from views import Views

@lru_cache(maxsize=24)
def texture(path):
    return cv2.imread(path)

def render(sc,parts,M,K,w,h):
    y,x = np.mgrid[:h:2,:w:2].astype('f')
    d = np.stack([(x+.5-K[0,2])/K[0,0],-(y+.5-K[1,2])/K[1,1],-np.ones_like(x)],2)
    d = (d.reshape(-1,3)@M[:3,:3].T).astype('f')
    hit = sc.run(np.tile(M[:3,3].astype('f'),(len(d),1)),d,query='INTERSECT',output=True)
    ids = hit['geomID']
    out = np.full((len(d),3),[250,246,240],dtype='f')
    order = ids.argsort()
    keys,start = np.unique(ids[order],return_index=True)
    for k,i,j in zip(keys,start,np.r_[start[1:],len(ids)]):
        if k<0:
            continue
        a = order[i:j]
        part = parts[k]
        if part['tex']:
            uv = part['uv'][part['f'][hit['primID'][a]]]
            u,v = hit['u'][a,None],hit['v'][a,None]
            uv = uv[:,0]*(1-u-v)+uv[:,1]*u+uv[:,2]*v
            im = texture(part['tex'])
            H,W = im.shape[:2]
            out[a] = im[np.clip(((1-uv[:,1])*H).astype(int),0,H-1),np.clip((uv[:,0]*W).astype(int),0,W-1)]
        else:
            c = np.array(part['color'])[::-1]
            out[a] = 255*np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055)
    ok = ids>=0
    n = hit['Ng'][ok]
    n /= np.maximum(1e-10,np.linalg.norm(n,axis=1,keepdims=True))
    out[ok] *= .84+.18*abs(n@np.array([[.3],[.4],[.866]]))
    return np.clip(out.reshape(h//2,w//2,3),0,255).astype('u1')

def close_up(V,c,k,sc,parts,z_ref):
    """Photo showing the whole car as large as possible and not hidden behind others: index and pixel box, or None."""
    corner = np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (0,1)])*[c['length'],c['width'],c['height']]
    corner = corner@np.array(c['rot']).T+[c['x'],c['y'],c['z']+z_ref]
    own = np.array([f'/Car_{k:02d}/' in q['path'] for q in parts]+[False])
    best = None
    for i in range(len(V)):
        u,depth = V.project(i,corner)
        if depth.min()<1 or (u<8).any() or (u>[1919,1191]).any() or np.ptp(u[:,0])<150:
            continue
        lo,hi = u.min(0),u.max(0)
        y,x = np.mgrid[lo[1]:hi[1]:24j,lo[0]:hi[0]:36j]
        hull = cv2.convexHull(u.astype('f'))
        ok = np.array([cv2.pointPolygonTest(hull,(float(a),float(b)),False)>0 for a,b in zip(x.ravel(),y.ravel())])
        d = np.c_[(x.ravel()-V.c[0])/V.f[0],(y.ravel()-V.c[1])/V.f[1],np.ones(x.size)][ok]@V.T[i][:3,:3].T
        o = np.tile(V.T[i][:3,3]-[0,0,z_ref],(len(d),1))
        seen = own[sc.run(o.astype('f'),d.astype('f'),query='INTERSECT',output=True)['geomID']].mean()
        score = np.prod(hi-lo)*seen**3
        if seen>.4 and (best is None or score>best[0]):
            best = score,i,lo-20,hi+20
    return best and best[1:]

def car_sheet(sc,parts,number=12,width=640,height=420):
    """Cars with the most lidar points: photo above, same view of the USD below."""
    V,z_ref = Views(),float(np.load(GEOM/'ground.npz')['z_ref'])
    cars = load_json(GEOM/'cars.json')
    cells = []
    for k in sorted(range(len(cars)),key=lambda k:-cars[k]['points']):
        view = close_up(V,cars[k],k,sc,parts,z_ref)
        if view is None or len(cells)==number:
            continue
        i,lo,hi = view
        s = min(width/(hi[0]-lo[0]),height/(hi[1]-lo[1]))
        lo = (lo+hi)/2-np.array([width,height])/2/s
        K = np.array([[V.f[0]*s,0,(V.c[0]-lo[0])*s],[0,V.f[1]*s,(V.c[1]-lo[1])*s],[0,0,1]])
        y,x = np.mgrid[:height,:width]
        rays = np.c_[(x.ravel()+.5-K[0,2])/K[0,0],(y.ravel()+.5-K[1,2])/K[1,1],np.ones(x.size)]
        at = camera_pixels(rays,V.f,V.c,V.k1).reshape(height,width,2).astype('f')
        photo = cv2.remap(cv2.imread(str(EXTRACT/'images'/V.items[i]['file'])),at,None,cv2.INTER_LINEAR)
        cv2.putText(photo,f'Car_{k:02d}',(10,28),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,255),2)
        M = V.T[i]@np.diag([1.,-1,-1,1])
        M[2,3] -= z_ref
        cells.append(np.vstack((photo,render(sc,parts,M,K*[[2],[2],[1]],2*width,2*height))))
    blank = np.full((2*height,width,3),255,'u1')
    cells += [blank]*(-len(cells)%3)
    return np.vstack([np.hstack(cells[a:a+3]) for a in range(0,len(cells),3)]) if cells else None

def main():
    directory = OUT/'previews'
    directory.mkdir(exist_ok=True)
    stage,parts = load(USD/'scene.usda')
    sc = EmbreeScene()
    geo = [TriangleMesh(sc,q['p'],q['f'].astype('i')) for q in parts]
    cam = UsdGeom.Camera(stage.GetPrimAtPath('/World/EgoRig/pylon_camera'))
    w,h = load_json(EXTRACT/'calibration.json')['image_size']
    win = cam.GetCamera(0).frustum.GetWindow()
    (x0,y0),(x1,y1) = win.GetMin(),win.GetMax()
    K = np.array([[w/(x1-x0),0,-x0*w/(x1-x0)],[0,h/(y1-y0),y1*h/(y1-y0)],[0,0,1]])
    _,f,c,k1 = load_camera()
    yy,xx = np.mgrid[:h,:w]
    rays = np.c_[(xx.ravel()-K[0,2])/K[0,0],(yy.ravel()-K[1,2])/K[1,1],np.ones(h*w)]
    remap = camera_pixels(rays,f,c,k1).reshape(h,w,2).astype('f')
    imgs,S = load_json(EXTRACT/'images.json'),Scans()
    for i in [int(q) for q in sys.argv[1:]] or [64,100,190,300,400]:
        if i>=len(imgs):
            continue
        t = np.interp(imgs[i]['t'],S.stamp+.043,np.arange(len(S)))*CODES_PER_SCAN
        M = np.array(cam.ComputeLocalToWorldTransform(float(t))).T
        photo = cv2.remap(cv2.imread(str(EXTRACT/'images'/imgs[i]['file'])),remap,None,cv2.INTER_LINEAR)
        row = np.hstack((cv2.resize(photo,(w//2,h//2),interpolation=cv2.INTER_AREA),render(sc,parts,M,K,w,h)))
        assert cv2.imwrite(str(directory/f'photo_vs_usd_{i:03d}.jpg'),row)
    sheet = car_sheet(sc,parts)
    if sheet is not None:
        assert cv2.imwrite(str(directory/'cars.jpg'),sheet)
    drive = Usd.Stage.Open(str(USD/'drive.usda')) if (USD/'drive.usda').exists() else stage
    overview = drive.GetPrimAtPath('/World/TestDrive/Overview')
    if overview:
        M = np.array(UsdGeom.Camera(overview).ComputeLocalToWorldTransform(0)).T
        assert cv2.imwrite(str(directory/'overview.jpg'),render(sc,parts,M,np.array([[1600,0,1280],[0,1600,800],[0,0,1]]),2560,1600))

if __name__=='__main__':
    main()
