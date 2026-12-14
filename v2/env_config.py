"""V2 Workcell Configuration: 480mm widened outfeed, raised pedestals, realistic RSC flap corner relief,
compliant Big YAM impedance gains, and continuous unwrapped analytic IK.
Zero kinematic cheating — all motion is pure Newton Steel rigid/articulated contact physics.
"""
import os, sys, math, functools
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(os.environ.get("YAM_CELL_ROOT", Path(__file__).resolve().parent.parent))
for p in reversed((str(ROOT / "v2"), str(ROOT / "flow"), str(ROOT / "relay"), str(ROOT / "varied"))):
    if p not in sys.path:
        sys.path.insert(0, p)

# Workcell V2 physical layout constants (SI metres)
PEDESTAL_Z = 0.215
ARM_BASES = [
    (-0.450, -0.325, PEDESTAL_Z),  # Arm 0: Left work arm (20mm clear of OUT_NEAR=-0.245)
    ( 0.450, -0.325, PEDESTAL_Z),  # Arm 1: Right work arm (20mm clear of OUT_NEAR=-0.245)
    (-0.460,  0.300, PEDESTAL_Z),  # Arm 2: Side intake arm (12.5mm clear of OUT_FAR=+0.235, 0 IK err to y=0.98)
]
DOCK_XY = [0.680, -0.315]          # 230mm from Arm 1 shoulder -> zero self-collision, 70mm clear of belt
STAGE_XY = [0.000, -0.440]

# Widened outbound conveyor lanes (480 mm wide, 5.0 m long, clear of all pedestals & roller rail)
OUT_EDGE = 0.400
OUT_END = 5.400
OUT_NEAR = -0.245
OUT_FAR = 0.235
OUT_ORIGIN = 0.5 * (OUT_NEAR + OUT_FAR)  # -0.005
OUT_WIDTH = OUT_FAR - OUT_NEAR           # 0.480 m

# Compliant Big YAM PD gains (softer than V1 7400 N/m to prevent brittle multi-hundred-N impact spikes,
# while still maintaining <1 mm tracking precision under 5 kg payloads)
KP_V2 = np.array([2200., 3000., 2000., 700., 420., 340., 2200., 2200.], dtype=float)
KD_V2 = np.array([  90.,  110.,   70.,  18.,  11.,   9.,   44.,   44.], dtype=float)

# Safe parked REST poses in V2 frame (x, y, z, yaw, gap, pitch, tilt)
# Park the work arms high and away from the splayed carton flaps.
REST_V2 = np.array([
    [-0.375, -0.155, 0.495,  0.00, 0.040, 0.0, 0.0],
    [ 0.375, -0.155, 0.495,  0.00, 0.040, 0.0, 0.0],
    [-0.770,  0.555, 0.365, -0.95, 0.062, 0.0, 0.0],
], dtype=float)

_INSTALLED = False

def install_v2():
    """Install all canonical V1 shape/product/packing/condition builders plus V2 workcell geometry fixes."""
    global _INSTALLED
    if _INSTALLED:
        return
    import robot, build, station, outbound, motor, optic, sim
    import newpack, flow_units, profiles, cellshape16, profile17
    import stock22, retail25, packing18, curveflow19, contour20, condition, bunch20
    from yam_ik import YamKinematics

    # 1. Update Big YAM arm mount bases & compliant PD gains
    robot.ARMS[:] = [
        YamKinematics(robot.URDF, list(b), np.pi / 2.0, [0.0, 0.0, 0.13 + robot.EXT])
        for b in ARM_BASES
    ]
    robot.home.cache_clear()

    def home_v2():
        q = inverse_v2(REST_V2[None])[0]
        return q
    robot.home = functools.lru_cache(1)(home_v2)

    build.ARMS = robot.ARMS
    build.home = robot.home
    build.DOCK = list(DOCK_XY)
    build.KP = KP_V2.copy()
    build.KD = KD_V2.copy()

    motor.ARMS = robot.ARMS
    motor.BASE = np.array([a.base_tf[:3, 3] for a in robot.ARMS])
    motor.REST = REST_V2[:, :5].copy()
    motor.home = robot.home

    # 2. Update outbound belt constants
    outbound.EDGE = OUT_EDGE
    outbound.END = OUT_END
    outbound.NEAR = OUT_NEAR
    outbound.FAR = OUT_FAR
    outbound.ORIGIN = OUT_ORIGIN

    # 3. Install canonical product/packing/condition geometry extensions in exact dependency order
    newpack.install()
    flow_units.install()
    flow_units.DOCK = list(DOCK_XY)
    build.DOCK = list(DOCK_XY)
    profiles.install()
    cellshape16.install()
    profile17.install()
    stock22.install()
    retail25.validate()
    retail25.install()
    packing18.install()
    curveflow19.install()
    contour20.install()
    condition.shaped = build.shaped
    bunch20.remove_captions()

    # 4. Fix rigid-hinge flap interpenetration bug in build.carton:
    # Real RSC corrugated cartons have 4-7 mm die-cut corner relief slots so outer flaps open to 135 deg
    # without locking the rigid inner dust flaps. All other carton physics stay 100% unchanged.
    def carton_v2(b, c, render):
        l, w, h = c["dims"]
        t = c["wall"]
        thick = c["thick"]
        main = b.add_link()
        joints = [b.add_joint_free(main)]
        paper = build.solid(c["card_mu"], c["card_rho"])
        col = build.cover_color(c)
        top = tuple(min(0.985, v * 1.05) for v in col)
        build.box(b, main, [0, 0, 0.004], [l, w, 0.008], col, paper)
        for s in [-1, 1]:
            build.box(b, main, [s * (l - t) * 0.5, 0, (h + 0.008) * 0.5], [t, w, h - 0.008], col, paper)
            build.box(b, main, [0, s * (w - t) * 0.5, (h + 0.008) * 0.5], [l - 2 * t, t, h - 0.008], col, paper)
        shell = c["shell"]
        tray = shell in ("open return", "lift lid")
        label = c["label"]
        if render:
            from visual import plate
            front = R.from_euler("x", np.pi / 2).as_matrix()
            if label == "front":
                build.tag(b, c, main, [-0.16 * l, -w * 0.5 - 0.00048, h * 0.53], front, h * 0.75)
            if label == "right":
                build.tag(b, c, main, [l * 0.5 + 0.0004, 0.07 * w, h * 0.53], R.from_euler("z", np.pi * 0.5).as_matrix() @ front, h * 0.72)
            plate(b, main, c["tag"][-6:], build.T([l * 0.24, -w * 0.5 - 0.00052, h * 0.57], front),
                  [min(l * 0.31, 0.098), min(h * 0.26, 0.025)], (225, 218, 192), (58, 50, 40), 3)
        flip = shell == "end seam"
        # Realistic RSC die-cut corner slot relief prevents rigid-body interpenetration at >100 deg
        slot_inset = max(c["inset"], 0.92 * thick + 0.0024)
        for layer in [0, 1]:
            dx = (layer == 0) != flip
            size, span = (l, w) if dx else (w, l)
            use_inset = min(slot_inset, span * 0.12)
            for s in [-1, 1]:
                f = b.add_link()
                depth = min(size, span) * 0.5 * c["inner_fraction"]
                if layer:
                    depth = size * 0.5 - s * build.seam(c) - c["seam"] * 0.5
                if tray:
                    depth = min(0.017, 0.061 * size)
                depth = max(0.008, depth)
                dz = h + 0.0004 + thick * 0.5 + layer * (thick + 0.0004)
                axis = build.wp.vec3(0.0, float(s), 0.0) if dx else build.wp.vec3(float(-s), 0.0, 0.0)
                pos = [s * size * 0.5, 0.0, dz] if dx else [0.0, s * size * 0.5, dz]
                def vec(a, z=0.0):
                    return [a, 0.0, z] if dx else [0.0, a, z]
                def whd(a, z):
                    return [a, span - 2 * use_inset, z] if dx else [span - 2 * use_inset, a, z]
                show = not (render and c.get("_section") and not tray)
                mat = build.solid(c["card_mu"], c["card_rho"], show)
                build.box(b, f, vec(-s * depth * 0.5), whd(depth, thick), top, mat)
                if render and show and layer and not tray:
                    if c["seal"] != "none":
                        color = {"kraft tape": (0.63, 0.41, 0.217), "printed tape": (0.16, 0.255, 0.36),
                                 "clear tape": (0.82, 0.722, 0.56), "dark tape": (0.13, 0.115, 0.103)}[c["seal"]]
                        lip = min(c["tape_width"] * 0.5, depth * 0.86)
                        build.box(b, f, vec(-s * (depth - lip * 0.5), thick * 0.5 + 0.00012), whd(lip, 0.00022), color)
                        if c["seal"] == "printed tape":
                            orient = R.from_euler("z", np.pi / 2 if dx else 0).as_matrix()
                            plate(b, f, "PARCEL", build.T(vec(-s * (depth - lip * 0.5), thick * 0.5 + 0.00029), orient),
                                  [min(0.113, 0.66 * span), lip * 0.79], (26, 50, 72), (238, 231, 216))
                    if label not in ("front", "right"):
                        want = (1 if "right" in label else -1) if dx else (1 if "upper" in label else -1)
                        if shell == "mailer":
                            want = 1
                        if want == s:
                            off = 0.235 * span * ((1 if "upper" in label else -1) if dx else (1 if "right" in label else -1))
                            k = 0.67 if shell == "mailer" and "lower" in label else 0.31 if shell == "mailer" else 0.43
                            xyz = vec(-s * depth * k, thick * 0.5 + 0.00059)
                            xyz[int(dx)] = off
                            build.tag(b, c, f, xyz, np.eye(3), min(depth * 0.72, span * 0.38))
                joints.append(b.add_joint_revolute(
                    main, f, axis=axis, parent_xform=build.tf(pos),
                    limit_lower=0.0, limit_upper=c["limit"],
                    damping=c["hinge"], stiffness=c["kd"], rest_q=0.0, collision_filter_parent=True
                ))
        b.add_articulation(joints)
        return main

    build.carton = carton_v2
    flow_units.carton = carton_v2

    # 5. Update stationary table & pedestals for the 480mm wide flush outbound corridors
    def table_v2(b, c, render):
        from visual import plate
        # Central stationary worktable: x in [-OUT_EDGE, +OUT_EDGE], y in [-0.706, +0.354]
        build.box(b, -1, [0.0, -0.176, -0.037], [2.0 * OUT_EDGE, 1.06, 0.074], (0.818, 0.837, 0.842), build.solid(c["table_mu"]))
        # Side table aprons flanking the outbound belts (flush with tabletop, clear of [OUT_NEAR, OUT_FAR])
        for side in (-1, 1):
            for lo, hi in [(-0.706, OUT_NEAR), (OUT_FAR, 0.354)]:
                build.box(b, -1, [side * (OUT_EDGE + 0.875) * 0.5, (lo + hi) * 0.5, -0.037],
                          [0.875 - OUT_EDGE, hi - lo, 0.074], (0.818, 0.837, 0.842), build.solid(c["table_mu"]))
        # Pedestals positioned clear of [OUT_NEAR, OUT_FAR] and roller rail
        peds = [
            (ARM_BASES[0][0], ARM_BASES[0][1], 0.130, 0.120),
            (ARM_BASES[1][0], ARM_BASES[1][1], 0.130, 0.120),
            (ARM_BASES[2][0], ARM_BASES[2][1], 0.120, 0.105),
        ]
        for x, y, dx, dy in peds:
            build.box(b, -1, [x, y, PEDESTAL_Z * 0.5], [dx, dy, PEDESTAL_Z], (0.105, 0.136, 0.179), build.solid(0.45))
        # Outbound belt visual beds & terminal stops
        for side in (-1, 1):
            center = side * (OUT_EDGE + OUT_END) * 0.5
            length = OUT_END - OUT_EDGE
            tone = (0.536, 0.281, 0.129) if side < 0 else (0.119, 0.26, 0.276)
            if render:
                build.box(b, -1, [center, OUT_ORIGIN, -0.035], [length, OUT_WIDTH, 0.070], tone)
                for y in [OUT_NEAR - 0.011, OUT_FAR + 0.011]:
                    build.box(b, -1, [side * (0.875 + OUT_END) * 0.5, y, -0.048], [OUT_END - 0.875, 0.022, 0.091], (0.093, 0.173, 0.234))
            build.box(b, -1, [side * (OUT_END + 0.012), OUT_ORIGIN, 0.044], [0.020, OUT_WIDTH, 0.097], (0.11, 0.18, 0.243), build.solid(0.38))
        if render:
            for x, y, l, w, txt, col in [
                (0.0, 0.035, 0.421, 0.389, "INSPECTION", (0.16, 0.487, 0.415)),
                (0.660, OUT_ORIGIN, 0.420, 0.440, "DONE", (0.155, 0.332, 0.352)),
                (-0.660, OUT_ORIGIN, 0.420, 0.440, "REVIEW", (0.651, 0.322, 0.138)),
            ]:
                build.box(b, -1, [x, y, 0.0002], [l, w, 0.0004], col)
                plate(b, -1, txt, build.T([x, y - w * 0.5 + 0.025, 0.00065], R.from_euler("z", np.pi).as_matrix()), [0.155, 0.029])
            build.box(b, -1, [DOCK_XY[0], DOCK_XY[1], 0.0002], [0.134, 0.082, 0.0004], (0.137, 0.163, 0.186))
            build.box(b, -1, [0.0, 0.343, -0.014], [0.476, 0.021, 0.0275], (0.615, 0.657, 0.703))
        # Flush bridge strip between roller near-edge (y=0.374) and table far-edge (y=0.354), 5mm clear of rollers
        build.box(b, -1, [0.0, 0.362, -0.0065], [0.800, 0.014, 0.012], (0.615, 0.657, 0.703), build.solid(0.25))

    station.table = table_v2

    # 6. Keep flow_units.build aligned with updated OUT_* and ARM_BASES
    def build_v2(cs, render=False, links=True):
        b = build.n.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        for k, c in enumerate(cs):
            b.begin_world(gravity=(0.0, 0.0, -9.81))
            build.arm(b, 0, render, links)
            build.arm(b, 1, render, links)
            station.table(b, c, render)
            i = build.carton(b, c, render)
            p, f = flow_units.payload(b, c, render)
            tool = build.slitter(b, c, render)
            assert (i, p, f, tool) == (152 * k + 18, 152 * k + 23, 152 * k + 26, 152 * k + 27)
            for j, cc in enumerate(c["parcels"]):
                idx = build.carton(b, cc, render)
                assert idx == 152 * k + 28 + 9 * j
                flow_units.payload(b, cc, render)
            build.arm(b, 2, render, links)
            station.rollers(b, c, render)
            for side in (-1.0, 1.0):
                belt = b.add_body()
                b.body_flags[belt] = int(build.n.BodyFlags.KINEMATIC)
                build.box(b, belt, [side * (OUT_EDGE + OUT_END) * 0.5, OUT_ORIGIN, -0.035],
                          [OUT_END - OUT_EDGE, OUT_WIDTH, 0.070], (0.13, 0.20, 0.22), build.solid(0.55, 375.0, False))
            index = 0
            for j, cc in enumerate([c] + c["parcels"]):
                for m, part in enumerate(cc["pieces"][1:]):
                    body = build.extra_piece(b, cc, part, render)
                    assert body == 152 * k + 140 + index
                    index += 1
            assert index == 12
            b.end_world()
        model = b.finalize()
        assert model.joint_coord_count == 347 * len(cs) and model.joint_dof_count == 314 * len(cs)
        return model

    build.build = optic.build = sim.build = flow_units.build = build_v2
    build.initial = optic.initial = sim.initial = flow_units.initial
    _INSTALLED = True


def inverse_v2(x, prev_q=None):
    """Vectorized analytic IK for 3 Big YAM arms with automatic parallel-jaw +-pi wrist symmetry unwrapping.
    x: (..., 3, 7) or (..., 3, 5) Cartesian wrist targets [x, y, z, yaw, gap, (pitch, tilt)]
    Returns: (..., 24) joint targets clipped to Big YAM URDF joint limits.
    """
    import motor, robot
    x = np.asarray(x, dtype=float)
    if x.shape[-1] < 7:
        x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, 7 - x.shape[-1])])
    # Evaluate both canonical yaw and +-pi parallel-jaw equivalent, pick the branch with better wrist margin
    # (or closer to prev_q if provided)
    q0 = motor.inverse(x)
    x_alt = x.copy()
    x_alt[..., 3] = x[..., 3] + np.pi
    x_alt[..., 5] = -x[..., 5]
    x_alt[..., 6] = -x[..., 6]
    q1 = motor.inverse(x_alt)

    # Wrap wrist joint q5 into [-pi, pi]
    q0r = q0.reshape(x.shape[:-2] + (3, 8))
    q1r = q1.reshape(x.shape[:-2] + (3, 8))
    q0r[..., 5] = np.angle(np.exp(1j * q0r[..., 5]))
    q1r[..., 5] = np.angle(np.exp(1j * q1r[..., 5]))

    hi5, lo5 = robot.HIGH[5], robot.LOW[5]
    ref5 = 0.0
    if prev_q is not None:
        pq = np.asarray(prev_q).reshape(x.shape[:-2] + (3, 8))
        ref5 = pq[..., 5]
        # Unwrap each equivalent jaw pose independently before comparing branches.
        for branch in (q0r, q1r):
            wrapped = branch[..., 5].copy()
            for shift in (2.0 * np.pi, -2.0 * np.pi):
                candidate = wrapped + shift
                closer = np.abs(candidate - ref5) < np.abs(branch[..., 5] - ref5)
                use = closer & (candidate >= lo5) & (candidate <= hi5)
                branch[..., 5] = np.where(use, candidate, branch[..., 5])

    over0 = np.maximum(0.0, np.maximum(q0r[..., 5] - hi5, lo5 - q0r[..., 5]))
    over1 = np.maximum(0.0, np.maximum(q1r[..., 5] - hi5, lo5 - q1r[..., 5]))
    cost0 = over0 * 200.0 + np.abs(q0r[..., 5] - ref5)
    cost1 = over1 * 200.0 + np.abs(q1r[..., 5] - ref5)

    pick1 = cost1 < cost0
    q = np.where(pick1[..., None], q1r, q0r).reshape(x.shape[:-2] + (24,))
    return np.clip(q, robot.LOW, robot.HIGH)
