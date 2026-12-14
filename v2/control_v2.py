"""V2 Real-Time 20 Hz Closed-Loop Compliant Motion & Force-Admittance Controller.
Operates strictly on real sensor telemetry (arm encoders + 3D wrist forces + link contact max).
Eliminates V1 open-loop blind trajectories, stiff-PD 75N crashes, world-X pinch shear, and chord contraction.
"""
import numpy as np
from env_config import inverse_v2, REST_V2


class CompliantDriver:
    def __init__(self, sim, record_traces=False):
        self.sim = sim
        self.N = sim.N
        self.is_lane = hasattr(sim, "vel")
        self.n_arms = 3 if self.is_lane else 2
        self.pose = np.tile(REST_V2[:self.n_arms], (self.N, 1, 1)).astype(float)
        self.record_traces = record_traces
        self.trace_q = []
        self.trace_r = []
        self.trace_b = []
        self.peak_wrist = np.zeros((self.N, self.n_arms), dtype=float)
        self.peak_link = np.zeros((self.N, self.n_arms), dtype=float)
        self.last_telem = None

    def reset_state(self):
        self.pose = np.tile(REST_V2[:self.n_arms], (self.N, 1, 1)).astype(float)
        self.peak_wrist.fill(0.0)
        self.peak_link.fill(0.0)
        self.clear_trace()

    def clear_trace(self):
        self.trace_q.clear()
        self.trace_r.clear()
        self.trace_b.clear()

    def pop_trace(self):
        if not self.trace_q:
            return None, None, None
        q = np.concatenate(self.trace_q, axis=0)
        r = np.concatenate(self.trace_r, axis=0)
        b = np.concatenate(self.trace_b, axis=0) if self.trace_b else None
        self.clear_trace()
        return q, r, b

    def _to_ik(self, pose):
        if self.n_arms == 3:
            return inverse_v2(pose, prev_q=self.sim.last_q)
        pad = np.tile(REST_V2[2], (self.N, 1, 1))
        full = np.concatenate([pose, pad], axis=1)
        prev3 = np.concatenate([self.sim.last_q, np.zeros((self.N, 8), dtype="f")], axis=1)
        return inverse_v2(full, prev_q=prev3)[:, :16]

    def step_block(self, target_pose=None, feed_vel=None, belt_vel=None):
        """Step 1 physics control block (50 ms at 20 Hz) toward target_pose."""
        if target_pose is not None:
            self.pose = np.asarray(target_pose, dtype=float).copy()
        # Clamp jaw gaps to legal Big YAM range [0.0, 0.094]
        self.pose[:, :, 4] = np.clip(self.pose[:, :, 4], 0.0, 0.094)
        q_tgt = self._to_ik(self.pose)
        if self.is_lane:
            q_blk, r_blk, b_blk, telem = self.sim.step_block(q_tgt, feed_vel=feed_vel, belt_vel=belt_vel)
            if self.record_traces:
                self.trace_q.append(q_blk)
                self.trace_r.append(r_blk)
                self.trace_b.append(b_blk[::4])  # 60 Hz visual bodies
        else:
            q_blk, r_blk, telem = self.sim.step_block(q_tgt)
            if self.record_traces:
                self.trace_q.append(q_blk)
                self.trace_r.append(r_blk)
        self.peak_wrist = np.maximum(self.peak_wrist, telem["wrist_peak"])
        self.peak_link = np.maximum(self.peak_link, telem["link_peak"])
        self.last_telem = telem
        return telem

    def settle(self, steps=4, feed_vel=None, belt_vel=None):
        telem = None
        for _ in range(steps):
            telem = self.step_block(self.pose, feed_vel=feed_vel, belt_vel=belt_vel)
        return telem

    def move_to(self, target_pose, steps=14, active=None, guard_wrist=None, guard_link=None,
                guard_arms=None, retreat_mm=0.006):
        """Smooth cosine-eased Cartesian motion with optional 20 Hz force/link contact guard.
        Returns: (tripped[N] bool array, last_telem)
        """
        start = self.pose.copy()
        goal = np.asarray(target_pose, dtype=float).copy()
        if active is not None:
            act = np.asarray(active, dtype=bool)
            goal[~act] = start[~act]
        else:
            act = np.ones(self.N, dtype=bool)
        if guard_arms is None:
            guard_arms = list(range(self.n_arms))

        tripped = np.zeros(self.N, dtype=bool)
        frozen_pose = start.copy()
        telem = None
        for s in range(1, steps + 1):
            alpha = 0.5 * (1.0 - np.cos(np.pi * s / steps))
            cur = start + alpha * (goal - start)
            # Shortest-angle yaw interpolation
            dyaw = np.angle(np.exp(1j * (goal[:, :, 3] - start[:, :, 3])))
            cur[:, :, 3] = start[:, :, 3] + alpha * dyaw
            cur[tripped] = frozen_pose[tripped]
            telem = self.step_block(cur)

            if guard_wrist is not None or guard_link is not None:
                hit = np.zeros(self.N, dtype=bool)
                for a in guard_arms:
                    if guard_wrist is not None:
                        hit |= telem["wrist_peak"][:, a] > guard_wrist
                    if guard_link is not None:
                        hit |= telem["link_peak"][:, a] > guard_link
                newly = act & (~tripped) & hit
                if newly.any():
                    # Soft compliant yield along reverse travel direction
                    prev_alpha = 0.5 * (1.0 - np.cos(np.pi * max(0, s - 1) / steps))
                    prev_p = start + prev_alpha * (goal - start)
                    delta = cur - prev_p
                    norm = np.linalg.norm(delta[:, :, :3], axis=-1, keepdims=True)
                    back = prev_p.copy()
                    for a in guard_arms:
                        d3 = delta[newly, a, :3]
                        dn = np.maximum(norm[newly, a], 1e-6)
                        back[newly, a, :3] = prev_p[newly, a, :3] - (d3 / dn) * retreat_mm
                        back[newly, a, 2] = np.maximum(prev_p[newly, a, 2], back[newly, a, 2] + 0.002)
                    frozen_pose[newly] = back[newly]
                    tripped |= newly
        return tripped, telem

    def park_arms(self, arms=(0, 1), steps=12, active=None, lift_first=True):
        """Safely lift then park specified arms to REST_V2."""
        if lift_first:
            up = self.pose.copy()
            for a in arms:
                up[:, a, 2] = np.maximum(up[:, a, 2], REST_V2[a, 2])
            self.move_to(up, steps=max(6, steps // 2), active=active)
        goal = self.pose.copy()
        for a in arms:
            goal[:, a] = REST_V2[a]
        return self.move_to(goal, steps=steps, active=active)

    def force_clamp_single(self, arm_idx, target_force=12.0, min_gap=0.003, step_gap=0.0035,
                           max_steps=20, active=None, max_wrist=45.0):
        """Closed-loop 20 Hz force-regulated single-arm jaw clamping."""
        act = np.ones(self.N, dtype=bool) if active is None else np.asarray(active, dtype=bool).copy()
        locked = np.zeros(self.N, dtype=bool)
        telem = None
        for _ in range(max_steps):
            go = act & (~locked)
            if not go.any():
                break
            nxt = self.pose.copy()
            nxt[go, arm_idx, 4] = np.maximum(min_gap, nxt[go, arm_idx, 4] - step_gap)
            telem = self.step_block(nxt)
            f = np.maximum(telem["wrist_peak"][:, arm_idx], telem.get("finger_peak", telem["wrist_peak"])[:, arm_idx])
            # Stop closing once target clamp force is achieved or safety cap approached
            done = go & ((f >= target_force) | (nxt[:, arm_idx, 4] <= min_gap + 1e-4))
            # If overshoot past 2.2x target, back off 1.5 mm immediately
            over = go & (f > min(max_wrist, target_force * 2.2))
            if over.any():
                self.pose[over, arm_idx, 4] = np.minimum(0.094, self.pose[over, arm_idx, 4] + 0.002)
                done |= over
            locked |= done
        return locked, telem

    def force_clamp_dual(self, center_xy, yaw, target_force=14.0, sep_min=0.024, step_sep=0.003,
                         max_steps=26, active=None, max_wrist=48.0):
        """Closed-loop 20 Hz object-frame opposing dual-arm force clamping along (cos yaw, sin yaw)."""
        act = np.ones(self.N, dtype=bool) if active is None else np.asarray(active, dtype=bool).copy()
        cxy = np.asarray(center_xy, dtype=float)
        ang = np.asarray(yaw, dtype=float)
        ux = np.cos(ang)
        uy = np.sin(ang)
        # Current half-separation along object grasp axis
        dxy = self.pose[:, 1, :2] - self.pose[:, 0, :2]
        sep = np.maximum(sep_min, dxy[:, 0] * ux + dxy[:, 1] * uy)
        locked = np.zeros(self.N, dtype=bool)
        telem = None
        for _ in range(max_steps):
            go = act & (~locked)
            if not go.any():
                break
            sep[go] = np.maximum(sep_min, sep[go] - step_sep)
            nxt = self.pose.copy()
            for j, sgn in enumerate((-1.0, 1.0)):
                nxt[go, j, 0] = cxy[go, 0] + sgn * 0.5 * sep[go] * ux[go]
                nxt[go, j, 1] = cxy[go, 1] + sgn * 0.5 * sep[go] * uy[go]
            telem = self.step_block(nxt)
            f0 = telem["wrist_peak"][:, 0]
            f1 = telem["wrist_peak"][:, 1]
            f_min = np.minimum(f0, f1)
            f_max = np.maximum(f0, f1)
            hit = go & ((f_min >= target_force) | (f_max >= min(max_wrist, target_force * 2.0)) | (sep <= sep_min + 1e-4))
            over = go & (f_max > max_wrist)
            if over.any():
                sep[over] += 0.003
                for j, sgn in enumerate((-1.0, 1.0)):
                    self.pose[over, j, 0] = cxy[over, 0] + sgn * 0.5 * sep[over] * ux[over]
                    self.pose[over, j, 1] = cxy[over, 1] + sgn * 0.5 * sep[over] * uy[over]
                hit |= over
            locked |= hit
        return sep, locked, telem

    def dual_arc_step(self, center_xy, z_tgt, yaw_tgt, sep, hold_force=14.0, active=None,
                      admit_gain=0.00018, max_delta_sep=0.0025):
        """Execute ONE 20 Hz coordinated circular-arc bimanual step with active inward normal-force regulation."""
        act = np.ones(self.N, dtype=bool) if active is None else np.asarray(active, dtype=bool)
        cxy = np.asarray(center_xy, dtype=float)
        ang = np.asarray(yaw_tgt, dtype=float)
        ux, uy = np.cos(ang), np.sin(ang)

        # Admittance regulation on separation using last measured inward normal force
        if self.last_telem is not None and hold_force > 0:
            wf = self.last_telem["wrist_force"]  # (N, n_arms, 3)
            # Inward clamping normal force: arm 0 pushes +u (reaction on arm0 is -u), arm 1 pushes -u (reaction on arm1 is +u)
            fn0 = -(wf[:, 0, 0] * ux + wf[:, 0, 1] * uy)
            fn1 =  (wf[:, 1, 0] * ux + wf[:, 1, 1] * uy)
            fn = 0.5 * (np.maximum(0.0, fn0) + np.maximum(0.0, fn1))
            err = hold_force - fn  # positive => squeeze tighter (reduce sep); negative => relax (increase sep)
            dsep = np.clip(-admit_gain * err, -max_delta_sep, max_delta_sep)
            # Extra safety relief if total wrist force exceeds 48 N
            wmax = np.maximum(self.last_telem["wrist_peak"][:, 0], self.last_telem["wrist_peak"][:, 1])
            dsep = np.where(wmax > 48.0, 0.003, dsep)
            sep = np.where(act, np.clip(sep + dsep, 0.018, 0.55), sep)

        nxt = self.pose.copy()
        for j, sgn in enumerate((-1.0, 1.0)):
            nxt[act, j, 0] = cxy[act, 0] + sgn * 0.5 * sep[act] * ux[act]
            nxt[act, j, 1] = cxy[act, 1] + sgn * 0.5 * sep[act] * uy[act]
            nxt[act, j, 2] = z_tgt[act]
            nxt[act, j, 3] = ang[act]
        telem = self.step_block(nxt)
        return sep, telem
