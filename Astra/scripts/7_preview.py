"""CPU ray casting of actual USD triangles and textures, without OpenGL."""
from functools import lru_cache
import sys
import cv2
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from pxr import Usd, UsdGeom
from common import *
from usd_load import load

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
    drive = Usd.Stage.Open(str(USD/'drive.usda')) if (USD/'drive.usda').exists() else stage
    overview = drive.GetPrimAtPath('/World/TestDrive/Overview')
    if overview:
        M = np.array(UsdGeom.Camera(overview).ComputeLocalToWorldTransform(0)).T
        assert cv2.imwrite(str(directory/'overview.jpg'),render(sc,parts,M,np.array([[1600,0,1280],[0,1600,800],[0,0,1]]),2560,1600))

if __name__=='__main__':
    main()
