import builtins
import carb.input
import omni.appwindow
import omni.kit.app
import omni.timeline
import omni.usd
import omni.graph.core as og
from pxr import Gf, UsdGeom, UsdPhysics
from isaacsim.storage.native import get_assets_root_path

# ---------- Anpassen ----------
START_XY   = (0.0, 0.0)  # Startposition [m]
START_YAW  = 0.0         # Startrichtung [Grad]
FLOOR_Z    = 0.0         # Bodenhöhe deiner Szene [m]
ADD_GROUND = True        # unsichtbare Bodenplatte mit Kollision
V_MAX      = 4.0         # Radgeschwindigkeit [rad/s], ca. 0,6 m/s
V_SIGN     = 1.0         # -1.0, falls W rückwärts fährt
STEER_SIGN = 1.0         # -1.0, falls A nach rechts lenkt
STEER_MAX, STEER_RATE = 0.8, 1.5            # rad, rad/s
LIFT_MIN, LIFT_MAX, LIFT_RATE = -0.10, 2.5, 0.3  # m, m, m/s

BASE  = "/World/Forklift"
ROBOT = BASE + "/forklift_b"
G     = "/World/ForkliftControl"
FLOOR = "/World/TeleopGround"

# ---------- Prüfen und aufräumen ----------
stage = omni.usd.get_context().get_stage()
if not omni.timeline.get_timeline_interface().is_stopped():
    raise RuntimeError("Bitte zuerst Stop drücken, dann erneut ausführen.")
if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
    raise RuntimeError("Szene ist nicht Z-up.")
mpu = UsdGeom.GetStageMetersPerUnit(stage)
if abs(mpu - 1.0) > 1e-6:
    raise RuntimeError(f"Szene ist nicht in Metern (metersPerUnit={mpu}).")

if getattr(builtins, "_forklift_teleop", None):
    try:
        builtins._forklift_teleop.stop()
    except Exception:
        pass
    builtins._forklift_teleop = None
for path in (G, BASE, FLOOR):
    if stage.GetPrimAtPath(path).IsValid():
        stage.RemovePrim(path)

# ---------- Physik und Boden ----------
if not any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()):
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
if ADD_GROUND:
    plane = UsdGeom.Plane.Define(stage, FLOOR)
    plane.CreateAxisAttr("Z")
    plane.CreatePurposeAttr("guide")
    plane.AddTranslateOp().Set(Gf.Vec3d(0, 0, FLOOR_Z))
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())

# ---------- Gabelstapler ----------
base = UsdGeom.Xform.Define(stage, BASE)
base.AddTranslateOp().Set(Gf.Vec3d(START_XY[0], START_XY[1], FLOOR_Z + 0.03))
base.AddRotateZOp().Set(START_YAW)
robot = stage.DefinePrim(ROBOT, "Xform")
robot.GetReferences().AddReference(
    get_assets_root_path() + "/Isaac/Robots/IsaacSim/ForkliftB/forklift_b.usd")
for p in stage.Traverse():
    if str(p.GetPath()).startswith(ROBOT) and p.GetName() == "lift_joint":
        joint = UsdPhysics.PrismaticJoint(p)
        joint.CreateLowerLimitAttr().Set(LIFT_MIN)
        joint.CreateUpperLimitAttr().Set(LIFT_MAX)

# ---------- Action Graph ----------
k = og.Controller.Keys
CTRL = "isaacsim.core.nodes.IsaacArticulationController"
og.Controller.edit(
    {"graph_path": G, "evaluator_name": "execution"},
    {
        k.CREATE_NODES: [
            ("Tick", "omni.graph.action.OnPlaybackTick"),
            ("DriveCtrl", CTRL),
            ("PosCtrl", CTRL),
        ],
        k.CONNECT: [
            ("Tick.outputs:tick", "DriveCtrl.inputs:execIn"),
            ("Tick.outputs:tick", "PosCtrl.inputs:execIn"),
        ],
        k.SET_VALUES: [
            ("DriveCtrl.inputs:robotPath", ROBOT),
            ("DriveCtrl.inputs:jointNames", ["back_wheel_drive"]),
            ("DriveCtrl.inputs:velocityCommand", [0.0]),
            ("PosCtrl.inputs:robotPath", ROBOT),
            ("PosCtrl.inputs:jointNames", ["back_wheel_swivel", "lift_joint"]),
            ("PosCtrl.inputs:positionCommand", [0.0, 0.0]),
        ],
    },
)

# ---------- WASD ----------
K, ET = carb.input.KeyboardInput, carb.input.KeyboardEventType

class Teleop:
    def __init__(self):
        self.pressed, self.steer, self.lift = set(), 0.0, 0.0
        self.a_v = og.Controller.attribute(f"{G}/DriveCtrl.inputs:velocityCommand")
        self.a_p = og.Controller.attribute(f"{G}/PosCtrl.inputs:positionCommand")
        self.inp = carb.input.acquire_input_interface()
        self.kb = omni.appwindow.get_default_app_window().get_keyboard()
        self.kb_sub = self.inp.subscribe_to_keyboard_events(self.kb, self._on_key)
        self.upd_sub = (omni.kit.app.get_app().get_update_event_stream()
                        .create_subscription_to_pop(self._on_update))

    def _on_key(self, e, *args):
        if e.type in (ET.KEY_PRESS, ET.KEY_REPEAT):
            self.pressed.add(e.input)
        elif e.type == ET.KEY_RELEASE:
            self.pressed.discard(e.input)
        return True

    def _on_update(self, e):
        try:
            dt = float(e.payload["dt"])
        except Exception:
            dt = 1.0 / 60.0
        p = self.pressed
        v = 0.0 if K.SPACE in p else V_MAX * ((K.W in p) - (K.S in p))
        target = STEER_MAX * ((K.A in p) - (K.D in p))
        step = STEER_RATE * dt
        self.steer += max(-step, min(step, target - self.steer))
        self.lift += LIFT_RATE * dt * ((K.UP in p) - (K.DOWN in p))
        self.lift = max(LIFT_MIN, min(LIFT_MAX, self.lift))
        og.Controller.set(self.a_v, [V_SIGN * v])
        og.Controller.set(self.a_p, [STEER_SIGN * self.steer, self.lift])

    def stop(self):
        self.inp.unsubscribe_to_keyboard_events(self.kb, self.kb_sub)
        self.upd_sub = None

builtins._forklift_teleop = Teleop()
print("Fertig: Play drücken, in den Viewport klicken, losfahren.")
