"""Find a straight test lane on observed paving. No kinematic simulation."""
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage
from pxr import Usd, UsdGeom, Gf, UsdPhysics
from common import *
from usd_load import load

STEP = .05
WIDTH = float(os.getenv("VEHICLE_WIDTH",1.4))
LENGTH = float(os.getenv("VEHICLE_LENGTH",4.0))
BUFFER = .35

def main():
    for old in [USD/"drive.usda",OUT/"reports"/"drive.json",OUT/"reports"/"drive.png",OUT/"previews"/"overview.jpg"]:
        old.unlink(missing_ok=True)
    stage,parts = load(USD/'scene.usda',collision=True)
    g = np.load(GEOM/'ground.npz')
    tr = np.load(SLAM/'trajectory.npz')['T'][:,:2,3]
    lo = tr.min(0)-12
    hi = tr.max(0)+12
    def grid(x):
        return np.rint((x-lo)/STEP).astype('i')
    h,w = grid(hi)[::-1]
    y,x = np.mgrid[:h,:w]
    coords = [(v*STEP+a)/float(g['cell'])-b-.5 for v,a,b in zip((x,y),lo,g['lo'])]
    def raster(key,order=0):
        return ndimage.map_coordinates(g[key],coords,order=order)
    obs = np.zeros((h,w),'u1')
    for q in parts:
        if not q['path'].startswith('/World/Ground/'):
            cv2.fillConvexPoly(obs,cv2.convexHull(grid(q['p'][:,:2])),1)
    z = raster('z',1)
    slope = np.hypot(*np.gradient(z,STEP))
    paved = raster('roi')&~raster('grass')
    measured = raster('measured')
    # Also avoid unexplained LiDAR returns, even if they have no collider.
    m = np.load(CLEAN/'map.npz')
    pts = m['p'][(m['hag']>.13)&(m['hag']<3.2)&(m['n']>=2),:2]
    i,j = grid(pts).T
    unknown = np.zeros_like(obs)
    ok = (i>=0)&(i<w)&(j>=0)&(j<h)
    unknown[j[ok],i[ok]]=1
    bad = (~paved)|(obs>0)|(slope>.07)|(unknown>0)
    clearance = ndimage.distance_transform_edt(~bad)*STEP
    route = np.zeros_like(obs)
    cv2.polylines(route,[grid(tr)],False,1,2)
    nearby = ndimage.distance_transform_edt(1-route)*STEP<4
    valid = (clearance>WIDTH/2+BUFFER+.1)&nearby&measured
    best = None
    yaw = load_json(GEOM/'objects.json')['yaw_site']
    for angle in yaw+np.radians(np.arange(0,180,3)):
        u = np.array([np.cos(angle),np.sin(angle)])
        v = np.array([-u[1],u[0]])
        # Lines at 20 cm lateral spacing, sampled at 5 cm along their length
        mid = (lo+hi)/2
        radius = np.linalg.norm(hi-lo)/2
        a = np.arange(-radius,radius,.05)
        for b in np.arange(-radius,radius,.2):
            line = mid+b*v+a[:,None]*u
            i,j = grid(line).T
            use = (i>=0)&(i<w)&(j>=0)&(j<h)
            use[use] = valid[j[use],i[use]]
            edges = np.flatnonzero(np.diff(np.r_[False,use,False]))
            for start,end in edges.reshape(-1,2):
                distance = (end-start-1)*STEP-LENGTH-2*BUFFER
                if distance<4:
                    continue
                gap = clearance[j[start:end],i[start:end]].min()
                score = distance+min(gap,3)*2
                if best is None or score>best[0]:
                    best = score,line[start]+u*(LENGTH/2+BUFFER),u,v,distance,gap
    if best is None:
        print("Keine ausreichend freie Gerade gefunden. scene.usda bleibt verfuegbar.")
        return
    _,start,u,v,distance,gap = best
    end = start+u*distance
    angle = float(np.degrees(np.arctan2(u[1],u[0])))
    def height(p):
        return ndimage.map_coordinates(z,((p-lo)/STEP).T[::-1],order=1)
    # Verify the full swept rectangle, including both overhangs.
    a,b = np.mgrid[-LENGTH/2:distance+LENGTH/2:.025,-WIDTH/2:WIDTH/2+.01:.025]
    points = start+a[...,None]*u+b[...,None]*v
    i,j = grid(points).reshape(-1,2).T
    assert not bad[j,i].any()
    data = dict(start_xyz=np.r_[start,height(start[None])],end_xyz=np.r_[end,height(end[None])],
                yaw_deg=angle,length_m=LENGTH,width_m=WIDTH,travel_m=distance,
                min_center_clearance_m=float(gap),observed_fraction=float(measured[j,i].mean()),
                max_grade=float(slope[j,i].max()),grid_m=STEP)
    out = OUT/'reports'
    out.mkdir(exist_ok=True)
    save_json(out/'drive.json',data)
    print(data)
    # Keep the animated rig in the sensor scene, omit it from the driving stage.
    drive = Usd.Stage.CreateNew(str(USD/'drive.usda'))
    drive.GetRootLayer().subLayerPaths = ['./scene.usda']
    drive.SetDefaultPrim(drive.GetPrimAtPath('/World'))
    UsdGeom.SetStageMetersPerUnit(drive,1)
    UsdGeom.SetStageUpAxis(drive,UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(drive,1)
    drive.SetTimeCodesPerSecond(60)
    drive.SetFramesPerSecond(60)
    drive.SetEndTimeCode(stage.GetEndTimeCode())
    for name in ['EgoRig','EgoPath']:
        drive.OverridePrim('/World/'+name).SetActive(False)
    UsdGeom.Xform.Define(drive,'/World/TestDrive')
    for name,pos in [('Start',data['start_xyz']),('Finish',data['end_xyz'])]:
        marker = UsdGeom.Xform.Define(drive,'/World/TestDrive/'+name)
        marker.AddTranslateOp().Set(Gf.Vec3d(*pos.tolist()))
        marker.AddRotateZOp().Set(angle)
    camera = UsdGeom.Camera.Define(drive,'/World/TestDrive/Overview')
    camera.CreateFocalLengthAttr(25.)
    camera.CreateHorizontalApertureAttr(40.)
    camera.CreateVerticalApertureAttr(25.)
    center = (start+end)/2
    eye = np.r_[center-u*22+v*12,18.]
    matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye.tolist()),Gf.Vec3d(*center.tolist(),0.),Gf.Vec3d(0,0,1))
    camera.AddTransformOp().Set(matrix.GetInverse())
    drive.Save()
    fig,ax = plt.subplots(figsize=(8,10),layout='constrained')
    color = np.full((h,w,3),[218,226,217],'u1')
    color[paved]=[218,221,225]
    color[paved&measured]=[251,249,242]
    color[obs>0]=[45,57,72]
    ax.imshow(color,origin='lower',extent=(*[lo[0],hi[0]],lo[1],hi[1]))
    ax.plot(*tr.T,color='#c25e39',lw=1.6,label='Aufnahme')
    box = np.array([start+u*s+v*t for s,t in ((-LENGTH/2,-WIDTH/2),(distance+LENGTH/2,-WIDTH/2),(distance+LENGTH/2,WIDTH/2),(-LENGTH/2,WIDTH/2))])
    ax.fill(*box.T,color='#05796b',alpha=.42,label='Grundfläche des Fahrversuchs')
    ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',lw=2,color='#005f54'))
    ax.scatter(*start,color='#005f54',s=30)
    ax.annotate('Start',start,xytext=(8,5),textcoords='offset points',weight='bold',color='#005f54')
    ax.set(title=f'Testgerade · {distance:.2f} m     /     Fahrzeug {LENGTH:.1f} × {WIDTH:.1f} m',xlabel='Ost [m]',ylabel='Nord [m]')
    ax.legend(loc='lower right')
    fig.savefig(out/'drive.png',dpi=150)
if __name__=='__main__':
    main()
