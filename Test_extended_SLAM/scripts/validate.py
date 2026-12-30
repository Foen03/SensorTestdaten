"""Fail the build on USD or physics errors in either entry point."""
from common import *
from pxr import Usd,UsdValidation,UsdPhysics,UsdUtils,UsdGeom,Sdf
for name in ['scene.usda','drive.usda']:
    p = USD/name
    if not p.exists() and name=='drive.usda':
        print("Kein Fahrkorridor")
        continue
    stage = Usd.Stage.Open(str(p))
    assert str(stage.GetDefaultPrim().GetPath())=='/World'
    assert UsdGeom.GetStageUpAxis(stage)=='Z' and UsdGeom.GetStageMetersPerUnit(stage)==1
    assert not UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(p)))[2]
    rules = UsdValidation.ValidationRegistry().GetOrLoadAllValidators()
    err = UsdValidation.ValidationContext(rules).Validate(stage)
    assert not err,[e.GetMessage() for e in err]
    desc = UsdPhysics.UsdPhysicsLoadStageFromPrimRange(stage,['/World'])
    assert all(d.isValid for _,items in desc.values() for d in items)
    count = sum(q.HasAPI(UsdPhysics.CollisionAPI) for q in stage.Traverse())
    assert count>0
    if name=='drive.usda':
        assert not stage.GetPrimAtPath('/World/EgoRig').IsActive()
        m = np.array(UsdGeom.Xformable(stage.GetPrimAtPath('/World/TestDrive/Start')).ComputeLocalToWorldTransform(0))
        data = load_json(OUT/'reports'/'drive.json')
        assert np.allclose(m[3,:3],data['start_xyz'])
        assert np.isclose(np.degrees(np.arctan2(m[0,1],m[0,0])),data['yaw_deg'])
    print(name,len(rules),'Regeln, 0 Meldungen, alle Assets aufgelöst, Physik gültig,',count,'Kollisionsformen')
