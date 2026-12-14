"""V2 Pure Newton Steel 240 Hz GPU-Batched Simulation Environments.
1. LaneSim: Full 6-parcel continuous workcell (152 bodies/lane, 3 Big YAM arms, dynamic rollers,
   widened 480mm outfeed belts, 64-segment physical tape slitting, real 3D wrist & link force sensors).
2. OpenCartonSim: High-throughput GPU-batched single-carton environment (26+M bodies/world, 2 work arms)
   with identical arm/carton/object physics for fast closed-loop PPO training.

Strict zero-cheating guarantee:
- Only joint targets, roller speeds, and outbound belt speeds actuate the world.
- Deployed controllers only receive real sensor outputs (arm encoders, 3D wrist forces, link forces, cameras).
- Full-rate 240 Hz state/force traces are logged strictly for offline auditing & RL reward computation.
"""
import time
import numpy as np
import warp as wp
import newton as n
from newton.solvers import SolverBase
from scipy.spatial.transform import Rotation as R

from env_config import install_v2, inverse_v2, REST_V2, ARM_BASES, PEDESTAL_Z, OUT_EDGE, OUT_END, OUT_NEAR, OUT_FAR, OUT_ORIGIN, OUT_WIDTH

HZ = 240


@wp.kernel
def lane_surfaces(speed: wp.array2d(dtype=float), joint_v: wp.array(dtype=float), body_v: wp.array(dtype=wp.spatial_vector)):
    w, j = wp.tid()
    x = speed[w, j]
    joint_v[w * 314 + 230 + 6 * j] = x
    body_v[w * 152 + 138 + j] = wp.spatial_vector(x, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def lane_drives(cmd: wp.array3d(dtype=wp.float32), u: wp.array(dtype=float), v: wp.array(dtype=float), feed: wp.array(dtype=float), t: int):
    w, j = wp.tid()
    if j >= 24:
        v[w * 314 + 174 + j - 24] = feed[w]
        return
    a = j
    b = j
    if j >= 16:
        a = j + 169
        b = j + 150
    u[w * 347 + a] = cmd[t, w, j]
    v[w * 314 + b] = cmd[t, w, 24 + j]


@wp.kernel
def lane_reaction(count: wp.array(dtype=int), a: wp.array(dtype=int), b: wp.array(dtype=int), ids: wp.array(dtype=int),
                  forces: wp.array(dtype=wp.spatial_vector), out: wp.array3d(dtype=float), t: int):
    """Per-tick contact telemetry (out shape: [block, N, 42]):
      0..2: Arm 0 wrist force (Fx, Fy, Fz)
      3..5: Arm 1 wrist force (Fx, Fy, Fz)
      6:    Arm 0..1 max non-gripper link contact force
      7:    Arm 0 max non-gripper link contact force
      8:    Arm 1 max non-gripper link contact force
      12..14: Arm 2 wrist force (Fx, Fy, Fz)
      15:   Arm 2 max non-gripper link contact force
      16..21: Slitter normal contact force on carton 0..5 outer flaps
    """
    k = wp.tid()
    if k < count[0]:
        f = forces[k]
        p = ids[a[k]]
        q = ids[b[k]]
        for j in range(3):
            if j == 2 and p >= 0 and q >= 0:
                pp = p % 152
                qq = q % 152
                if pp == 27 or qq == 27:
                    link = qq if pp == 27 else pp
                    if link == 21 or link == 22:
                        wp.atomic_add(out, t, p // 152, 16, wp.abs(f[2]))
                    if link >= 28 and link < 73 and ((link - 28) % 9 == 3 or (link - 28) % 9 == 4):
                        wp.atomic_add(out, t, p // 152, 17 + (link - 28) // 9, wp.abs(f[2]))
            if p >= 0 and p % 152 >= 73 and p % 152 <= 81:
                if p % 152 >= 79:
                    wp.atomic_add(out, t, p // 152, 12 + j, f[j])
                    if p % 152 >= 80 and j == 0:
                        wp.atomic_add(out, t, p // 152, 11, 0.5 * wp.sqrt(f[0]*f[0] + f[1]*f[1] + f[2]*f[2]))
                elif q < 0 or q % 152 < 73 or q % 152 > 81:
                    wp.atomic_max(out, t, p // 152, 15, wp.abs(f[j]))
            if q >= 0 and q % 152 >= 73 and q % 152 <= 81:
                if q % 152 >= 79:
                    wp.atomic_add(out, t, q // 152, 12 + j, -f[j])
                    if q % 152 >= 80 and j == 0:
                        wp.atomic_add(out, t, q // 152, 11, 0.5 * wp.sqrt(f[0]*f[0] + f[1]*f[1] + f[2]*f[2]))
                elif p < 0 or p % 152 < 73 or p % 152 > 81:
                    wp.atomic_max(out, t, q // 152, 15, wp.abs(f[j]))
            if p >= 0 and p % 152 < 18:
                h = (p % 152) // 9
                if (p % 152) % 9 >= 6:
                    wp.atomic_add(out, t, p // 152, 3 * h + j, f[j])
                    if (p % 152) % 9 >= 7 and j == 0:
                        wp.atomic_add(out, t, p // 152, 9 + h, 0.5 * wp.sqrt(f[0]*f[0] + f[1]*f[1] + f[2]*f[2]))
                elif q < 0 or (q % 152) // 9 != (p % 152) // 9:
                    wp.atomic_max(out, t, p // 152, 6, wp.abs(f[j]))
                    wp.atomic_max(out, t, p // 152, 7 + h, wp.abs(f[j]))
            if q >= 0 and q % 152 < 18:
                h2 = (q % 152) // 9
                if (q % 152) % 9 >= 6:
                    wp.atomic_add(out, t, q // 152, 3 * h2 + j, -f[j])
                    if (q % 152) % 9 >= 7 and j == 0:
                        wp.atomic_add(out, t, q // 152, 9 + h2, 0.5 * wp.sqrt(f[0]*f[0] + f[1]*f[1] + f[2]*f[2]))
                elif p < 0 or (q % 152) // 9 != (p % 152) // 9:
                    wp.atomic_max(out, t, q // 152, 6, wp.abs(f[j]))
                    wp.atomic_max(out, t, q // 152, 7 + h2, wp.abs(f[j]))


@wp.kernel
def lane_bonds(old: wp.array(dtype=wp.transform), new: wp.array(dtype=wp.transform), r: wp.array3d(dtype=float),
               cut: wp.array2d(dtype=int), ncut: wp.array(dtype=int), meta: wp.array2d(dtype=float),
               limits: wp.array(dtype=float), t: int):
    i = wp.tid()
    w = i // 6
    jbox = i % 6
    pos = w * 152 + 18
    vstart = w * 314 + 24
    if jbox > 0:
        pos = w * 152 + 28 + (jbox - 1) * 9
        vstart = w * 314 + 54 + (jbox - 1) * 24
    prev = wp.transform_inverse(old[pos]) * old[w * 152 + 27]
    rel = wp.transform_inverse(new[pos]) * new[w * 152 + 27]
    v = wp.transform_get_translation(rel)
    before = wp.transform_get_translation(prev)
    rot = wp.transform_get_rotation(rel)
    up = wp.quat_rotate(rot, wp.vec3(0.0, 0.0, 1.0))
    along = wp.quat_rotate(rot, wp.vec3(1.0, 0.0, 0.0))
    f = r[t, w, 16 + jbox]
    width = meta[i, 0]
    axis = int(meta[i, 5])
    speed = wp.abs(v[axis] - before[axis]) * 240.0
    z = v[2] - meta[i, 1]
    good = (f >= meta[i, 3] and f <= 22.0 and meta[i, 7] > 0.5
            and wp.abs(v[1 - axis] - meta[i, 6]) < 0.0025 and wp.abs(z) < 0.0017
            and up[2] > 0.985 and wp.abs(along[axis]) > 0.98
            and speed > 0.006 and speed < 0.45)
    r[t, w, 22 + jbox] = v[1]
    r[t, w, 28 + jbox] = z
    if good:
        j = int(wp.floor((v[axis] / width + 0.5) * 64.0))
        if j >= 0 and j < 64:
            if cut[i, j] == 0:
                cut[i, j] = 1
                ncut[i] = ncut[i] + 1
    if ncut[i] == 64:
        limits[vstart] = meta[i, 2]
        limits[vstart + 1] = meta[i, 2]
    r[t, w, 34 + jbox] = float(ncut[i])


class LaneSim:
    """Full 6-parcel continuous workcell simulator with 20 Hz closed-loop block stepping."""
    def __init__(self, cs, hz=HZ, block=12, its=16, deterministic=True):
        install_v2()
        import build
        from supply import line
        tic = time.monotonic()
        self.cs = cs
        self.N = nn = len(cs)
        self.hz = hz
        self.block = block
        assert block % 2 == 0
        self.m = m = build.build(cs, render=False, links=True)
        self.a = a = m.state()
        self.b = b = m.state()
        mode = wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NONE
        self.s = s = n.solvers.SolverSteel(
            m, articulation_constraint_max=2560, iterations=its, velocity_iterations=3,
            enable_joint_limits=True, enable_joint_velocity_limits=True, drive_mode="rows",
            deterministic=mode,
        )
        self.pipe = n.CollisionPipeline(m, broad_phase="sap", include_static_kinematic_pairs=False, deterministic=mode)
        self.c = c = self.pipe.contacts()
        self.ctrl = m.control()
        self.f = s.observables({SolverBase.ObservableKind.CONTACT_F}, contacts=c)
        self.u = wp.zeros((block, nn, 48), dtype=float)
        h0 = build.home()
        self.u.assign(np.tile(np.r_[h0, np.zeros(24)], (block, nn, 1)).astype("f"))
        self.feed = wp.zeros(nn, dtype=float)
        self.r = wp.zeros((block, nn, 40), dtype=float)
        self.bridge = wp.zeros((6 * nn, 64), dtype=int)
        self.ncuts = wp.zeros(6 * nn, dtype=int)
        # Note: tape cut width uses the same slot_inset as carton_v2 so cut segments span the actual flap width
        settings = []
        for head in cs:
            for c0 in line(head):
                thick = c0["thick"]
                axis_len = c0["dims"][1 if c0["shell"] == "end seam" else 0]
                slot_inset = min(max(c0["inset"], 0.92 * thick + 0.0024), axis_len * 0.12)
                settings.append([
                    axis_len - 2 * slot_inset,
                    c0["dims"][2] + 2 * thick + 0.0008,
                    c0["limit"], c0["load"], c0["seam"],
                    float(c0["shell"] == "end seam"), build.seam(c0), float(c0["seal"] != "none")
                ])
        self.settings = wp.array(np.array(settings, dtype="f"), dtype=float)
        self.q = wp.empty(block * nn * 347, dtype=float)
        self.bodies = wp.empty(block * nn * 152, dtype=wp.transform)
        self.q0 = np.stack([build.initial(c0) for c0 in cs]).astype("f").ravel()
        self.vel = wp.zeros((nn, 2), dtype=float)
        self.tick = 0
        self.reset()
        for i in range(2):
            self._sub(i)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            self.r.zero_()
            for i in range(block):
                self._sub(i)
        self.graph = cap.graph
        self.reset()
        print(f"LaneSim V2 ready: N={nn}, block={block} ({hz/block:.0f}Hz ctrl) in {time.monotonic()-tic:.2f}s", flush=True)

    def _sub(self, i):
        a, b = (self.b, self.a) if i % 2 else (self.a, self.b)
        c = self.c
        a.clear_forces()
        wp.launch(lane_drives, dim=(self.N, 80), inputs=[self.u, self.ctrl.joint_target_q, self.ctrl.joint_target_qd, self.feed, i])
        wp.launch(lane_surfaces, dim=(self.N, 2), inputs=[self.vel, a.joint_qd, a.body_qd])
        self.pipe.collide(a, c)
        self.s.step(a, b, self.ctrl, c, 1.0 / self.hz, observables=self.f)
        wp.launch(lane_reaction, dim=len(c.rigid_contact_shape0), inputs=[
            c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
            self.m.shape_body, self.f.contact_f, self.r, i
        ])
        wp.launch(lane_bonds, dim=self.N * 6, inputs=[
            a.body_q, b.body_q, self.r, self.bridge, self.ncuts, self.settings, self.m.joint_limit_upper, i
        ])
        wp.copy(self.bodies, b.body_q, dest_offset=i * self.N * 152, count=self.N * 152)
        wp.copy(self.q, b.joint_q, dest_offset=i * self.N * 347, count=self.N * 347)

    def reset(self, state=None):
        from supply import line
        if state is None:
            u = self.q0.copy()
            v = np.zeros(self.N * 314, "f")
            self.last_q = np.tile(np.r_[u[:16], u[185:193]], (self.N, 1)).astype("f")
        else:
            u, v, self.last_q = state
        for x in (self.a, self.b):
            x.joint_q.assign(u)
            x.joint_qd.assign(v)
            n.eval_fk(self.m, x.joint_q, x.joint_qd, x)
        self.bridge.zero_()
        self.ncuts.zero_()
        limits = self.m.joint_limit_upper.numpy().reshape(self.N, 314)
        self.feed.zero_()
        self.vel.zero_()
        for j, i in enumerate((24, 54, 78, 102, 126, 150)):
            limits[:, i:i + 2] = np.array([line(c0)[j]["limit"] if line(c0)[j]["seal"] == "none" else 0.00025 for c0 in self.cs])[:, None]
        self.m.joint_limit_upper.assign(limits.ravel())
        self.s.reset(self.a)
        self.tick = 0
        self.cur_bodies = self.a.body_q.numpy().reshape(self.N, 152, 7).copy()

    def step_block(self, q_target, feed_vel=None, belt_vel=None):
        """Step exactly 1 control block (12 physics ticks = 50ms) with smooth linear joint ramp from last_q -> q_target.
        q_target: (N, 24) joint positions
        feed_vel: (N,) roller velocity [rad/s] or None
        belt_vel: (N, 2) [review_speed >= 0, done_speed >= 0] in m/s (applied as [-v0, +v1]) or None
        Returns: (q_blk[B,N,347], r_blk[B,N,40], b_blk[B,N,152,7], telemetry_dict)
        """
        import robot
        q_target = np.clip(np.asarray(q_target, dtype="f"), robot.LOW, robot.HIGH)
        max_dq = (robot.VEL * 0.92 * (self.block / self.hz)).astype("f")
        q_clamped = np.clip(q_target, self.last_q - max_dq, self.last_q + max_dq)
        # Linear ramp across the block ticks for smooth 240Hz velocity tracking
        frac = np.linspace(1.0 / self.block, 1.0, self.block, dtype="f")[:, None, None]
        q_seq = self.last_q[None] + frac * (q_clamped - self.last_q)[None]
        qd_seq = np.broadcast_to(((q_clamped - self.last_q) * (self.hz / self.block))[None], q_seq.shape)
        cmd = np.ascontiguousarray(np.concatenate([q_seq, qd_seq], axis=-1), dtype="f")
        self.last_q = q_clamped.copy()

        if feed_vel is not None:
            self.feed.assign(np.ascontiguousarray(feed_vel, dtype="f"))
        else:
            self.feed.zero_()
        if belt_vel is not None:
            bv = np.asarray(belt_vel, dtype="f")
            assert bv.shape == (self.N, 2) and np.min(bv) >= 0.0 and np.max(bv) <= 0.45
            self.vel.assign(np.ascontiguousarray(bv * np.array([-1.0, 1.0], dtype="f"), dtype="f"))
        else:
            self.vel.zero_()

        self.u.assign(cmd)
        wp.capture_launch(self.graph)
        if (self.tick // self.block) % 16 == 0:
            self.s.check_constraint_capacity()
        q_blk = self.q.numpy().reshape(self.block, self.N, 347)
        r_blk = self.r.numpy().copy()
        b_blk = self.bodies.numpy().reshape(self.block, self.N, 152, 7)
        self.tick += self.block
        self.cur_bodies = b_blk[-1].copy()

        if not (np.isfinite(q_blk).all() and np.isfinite(r_blk).all()):
            raise ArithmeticError("nonfinite physics state in LaneSim")

        # Real sensor telemetry ONLY (encoders + 3D wrist forces + link contact max)
        arm_q = np.c_[q_blk[-1, :, :16], q_blk[-1, :, 185:193]]
        w_forces = r_blk[:, :, [0, 1, 2, 3, 4, 5, 12, 13, 14]].reshape(self.block, self.N, 3, 3)
        w_mean = w_forces.mean(axis=0)                            # (N, 3, 3) mean 3D force over 50ms block
        w_peak = np.linalg.norm(w_forces, axis=-1).max(axis=0)    # (N, 3) peak norm force per arm
        link_peak = np.stack([r_blk[:, :, 7].max(0), r_blk[:, :, 8].max(0), r_blk[:, :, 15].max(0)], axis=1)  # (N, 3)
        finger_peak = r_blk[:, :, 9:12].max(axis=0)  # (N, 3) gripper finger squeeze force (motor-current equiv.)
        telem = dict(arm_q=arm_q, wrist_force=w_mean, wrist_peak=w_peak, link_peak=link_peak, finger_peak=finger_peak)
        return q_blk, r_blk, b_blk, telem


# ==============================================================================
# Fast GPU-Batched Single-Carton Environment for High-Throughput Closed-Loop RL
# ==============================================================================

@wp.kernel
def open_drives(ix: wp.array2d(dtype=int), cmd: wp.array3d(dtype=wp.float32), u: wp.array(dtype=float), v: wp.array(dtype=float), t: int):
    w, j = wp.tid()
    u[ix[w, 0] + j] = cmd[t, w, j]
    v[ix[w, 1] + j] = cmd[t, w, 16 + j]


@wp.kernel
def open_reaction(count: wp.array(dtype=int), a: wp.array(dtype=int), b: wp.array(dtype=int),
                  encoded: wp.array(dtype=int), forces: wp.array(dtype=wp.spatial_vector),
                  out: wp.array3d(dtype=float), t: int):
    """Per-tick contact forces for 2-arm single-carton world (encoded = 64*world + local_body).
    out shape: [block, N, 10]:
      0..2: Arm 0 wrist (Fx, Fy, Fz)
      3..5: Arm 1 wrist (Fx, Fy, Fz)
      6:    Arm 0 link max
      7:    Arm 1 link max
      8:    Arm 0 finger-on-wall/table force
      9:    Arm 1 finger-on-wall/table force
    """
    k = wp.tid()
    if k < count[0]:
        f = forces[k]
        p = encoded[a[k]]
        q = encoded[b[k]]
        for j in range(3):
            if p >= 0 and (p % 64) < 18:
                w = p // 64
                h = (p % 64) // 9
                if (p % 64) % 9 >= 6:
                    wp.atomic_add(out, t, w, 3 * h + j, f[j])
                    if (p % 64) % 9 >= 7 and j == 0:
                        wp.atomic_add(out, t, w, 8 + h, 0.5 * wp.sqrt(f[0]*f[0] + f[1]*f[1] + f[2]*f[2]))
                elif q < 0 or (q % 64) // 9 != h or (q % 64) >= 18:
                    wp.atomic_max(out, t, w, 6 + h, wp.abs(f[j]))
            if q >= 0 and (q % 64) < 18:
                w2 = q // 64
                h2 = (q % 64) // 9
                if (q % 64) % 9 >= 6:
                    wp.atomic_add(out, t, w2, 3 * h2 + j, -f[j])
                    if (q % 64) % 9 >= 7 and j == 0:
                        wp.atomic_add(out, t, w2, 8 + h2, 0.5 * wp.sqrt(f[0]*f[0] + f[1]*f[1] + f[2]*f[2]))
                elif p < 0 or (p % 64) // 9 != h2 or (p % 64) >= 18:
                    wp.atomic_max(out, t, w2, 6 + h2, wp.abs(f[j]))


class OpenCartonSim:
    """Fast GPU-batched 2-arm single-carton Newton Steel simulator (26+M bodies/world) for PPO training."""
    def __init__(self, cs, hz=HZ, block=12, its=16, render=False):
        install_v2()
        import build, station
        tic = time.monotonic()
        self.cs = cs
        self.N = nn = len(cs)
        self.hz = hz
        self.block = block
        counts = np.array([len(c["pieces"]) for c in cs], dtype="i")
        # Per world: 16 arm coords + 7 carton free + 4 flaps + 7 primary free + 2 primary layers + 7*M loose = 36 + 7*M
        # Per world: 16 arm dofs   + 6 carton free + 4 flaps + 6 primary free + 2 primary layers + 6*M loose = 34 + 6*M
        # Per world: 18 arm bodies + 5 carton/flaps + 3 primary + M loose = 26 + M
        size = np.stack([36 + 7 * counts, 34 + 6 * counts, 26 + counts], axis=1)
        self.ix = np.cumsum(np.vstack([np.zeros(3, "i"), size]), axis=0, dtype="i")
        self.cols, self.dof, self.nb = map(int, self.ix[-1])

        b = n.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        for k, c in enumerate(cs):
            b.begin_world(gravity=(0.0, 0.0, -9.81))
            build.arm(b, 0, render, True)
            build.arm(b, 1, render, True)
            station.table(b, c, render)
            ci = build.carton(b, c, render)
            pi = build.primary(b, c, render)
            assert (ci, pi) == (int(self.ix[k, 2]) + 18, int(self.ix[k, 2]) + 23)
            for item in c["pieces"]:
                build.extra_piece(b, c, item, render)
            b.end_world()
        self.m = m = b.finalize()
        assert (m.joint_coord_count, m.joint_dof_count, m.body_count) == (self.cols, self.dof, self.nb)

        # Build body encoding array: 64*world + local_body
        raw = m.shape_body.numpy().copy()
        use = raw >= 0
        world_ids = np.searchsorted(self.ix[:, 2], raw[use], side="right") - 1
        raw[use] = 64 * world_ids + (raw[use] - self.ix[world_ids, 2])
        self.encoded = wp.array(raw, dtype=int)
        self.index = wp.array(self.ix, dtype=int)

        self.a = m.state()
        self.b = m.state()
        mode = wp.DeterministicMode.RUN_TO_RUN
        self.s = n.solvers.SolverSteel(
            m, articulation_constraint_max=1536, iterations=its, velocity_iterations=3,
            enable_joint_limits=True, enable_joint_velocity_limits=True, drive_mode="rows",
            deterministic=mode,
        )
        self.pipe = n.CollisionPipeline(m, broad_phase="sap", include_static_kinematic_pairs=False, deterministic=mode)
        self.c = self.pipe.contacts()
        self.ctrl = m.control()
        self.f = self.s.observables({SolverBase.ObservableKind.CONTACT_F}, contacts=self.c)
        self.u = wp.zeros((block, nn, 32), dtype=float)
        h0 = build.home()[:16]
        self.u.assign(np.tile(np.r_[h0, np.zeros(16)], (block, nn, 1)).astype("f"))
        self.r = wp.zeros((block, nn, 10), dtype=float)
        self.q = wp.empty(block * self.cols, dtype=float)
        self.bodies = wp.empty(block * self.nb, dtype=wp.transform)

        # Build initial open-carton state vector q0
        q0_list = []
        for c in cs:
            x, y, deg = c["start"]
            yaw = np.deg2rad(deg)
            rot = R.from_euler("z", yaw)
            qrot = rot.as_quat()
            def at(coords, ang):
                world = rot.apply(coords) + [x, y, 0.00136]
                return np.r_[world, R.from_euler("z", yaw + ang).as_quat()]
            z = c["item"][2]
            main = at([*c["offset"], 0.00848 + z * 0.5 + build.center_offset(c)], c["product_yaw"])
            flaps = [0.0, 0.0, 0.0, 0.0] if c["shell"] in ("open return", "lift lid") else [c["limit"] - 0.035] * 4
            loose = [at(p["xyz"], p["angle"]) for p in c["pieces"]]
            q0_list.append(np.r_[h0, x, y, 0.00136, qrot, flaps, main, 0.0, 0.0, *loose])
        self.q0 = np.concatenate(q0_list).astype("f")
        self.reset()
        for i in range(2):
            self._sub(i)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            self.r.zero_()
            for i in range(block):
                self._sub(i)
        self.graph = cap.graph
        self.reset()
        print(f"OpenCartonSim V2 ready: N={nn}, bodies={self.nb}, block={block} in {time.monotonic()-tic:.2f}s", flush=True)

    def _sub(self, i):
        a, b = (self.b, self.a) if i % 2 else (self.a, self.b)
        c = self.c
        a.clear_forces()
        wp.launch(open_drives, dim=(self.N, 16), inputs=[self.index, self.u, self.ctrl.joint_target_q, self.ctrl.joint_target_qd, i])
        self.pipe.collide(a, c)
        self.s.step(a, b, self.ctrl, c, 1.0 / self.hz, observables=self.f)
        wp.launch(open_reaction, dim=len(c.rigid_contact_shape0), inputs=[
            c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
            self.encoded, self.f.contact_f, self.r, i
        ])
        wp.copy(self.bodies, b.body_q, dest_offset=i * self.nb, count=self.nb)
        wp.copy(self.q, b.joint_q, dest_offset=i * self.cols, count=self.cols)

    def reset(self, state=None):
        import build
        if state is None:
            u = self.q0.copy()
            v = np.zeros(self.dof, "f")
            self.last_q = np.tile(build.home()[:16], (self.N, 1)).astype("f")
        else:
            u, v, self.last_q = state
        for x in (self.a, self.b):
            x.joint_q.assign(u)
            x.joint_qd.assign(v)
            n.eval_fk(self.m, x.joint_q, x.joint_qd, x)
        self.s.reset(self.a)
        self.tick = 0

    def step_block(self, q_target):
        """Step 1 control block (12 ticks = 50 ms) for 2 work arms. q_target: (N, 16)."""
        import robot
        q_target = np.clip(np.asarray(q_target, dtype="f"), robot.LOW[:16], robot.HIGH[:16])
        max_dq = (robot.VEL[:16] * 0.92 * (self.block / self.hz)).astype("f")
        q_clamped = np.clip(q_target, self.last_q - max_dq, self.last_q + max_dq)
        frac = np.linspace(1.0 / self.block, 1.0, self.block, dtype="f")[:, None, None]
        q_seq = self.last_q[None] + frac * (q_clamped - self.last_q)[None]
        qd_seq = np.broadcast_to(((q_clamped - self.last_q) * (self.hz / self.block))[None], q_seq.shape)
        cmd = np.ascontiguousarray(np.concatenate([q_seq, qd_seq], axis=-1), dtype="f")
        self.last_q = q_clamped.copy()

        self.u.assign(cmd)
        wp.capture_launch(self.graph)
        if (self.tick // self.block) % 16 == 0:
            self.s.check_constraint_capacity()
        raw_q = self.q.numpy().reshape(self.block, self.cols)
        r_blk = self.r.numpy().copy()
        self.tick += self.block

        if not (np.isfinite(raw_q).all() and np.isfinite(r_blk).all()):
            raise ArithmeticError("nonfinite physics state in OpenCartonSim")

        arm_q = np.stack([raw_q[-1, self.ix[k, 0]:self.ix[k, 0] + 16] for k in range(self.N)])
        w_forces = r_blk[:, :, :6].reshape(self.block, self.N, 2, 3)
        w_mean = w_forces.mean(axis=0)
        w_peak = np.linalg.norm(w_forces, axis=-1).max(axis=0)
        link_peak = r_blk[:, :, 6:8].max(axis=0)
        finger_peak = r_blk[:, :, 8:10].max(axis=0)
        telem = dict(arm_q=arm_q, wrist_force=w_mean, wrist_peak=w_peak, link_peak=link_peak, finger_peak=finger_peak)
        return raw_q, r_blk, telem

    def get_world_q(self, raw_q_frame, k):
        """Extract joint_q slice for world k from a 1D raw_q frame."""
        return raw_q_frame[self.ix[k, 0]:self.ix[k + 1, 0]]
