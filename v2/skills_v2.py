"""V2 Closed-Loop Sensor-Only Warehouse Manipulation Skills.
Covers ALL carton sizes (160-810mm), ALL 6 carton styles (regular, offset seam, end seam,
mailer, lift lid, open return), ALL tape types, and universal widened-outfeed dispatch.

Zero simulator state leaks: every action is computed strictly from SceneSensor RGB-D/QR
observations, arm encoders and 20 Hz wrist/link force telemetry from CompliantDriver.
"""
import numpy as np
from env_config import REST_V2, DOCK_XY, STAGE_XY, OUT_EDGE, OUT_NEAR, OUT_FAR, OUT_ORIGIN


def _rot2d(u, v, yaw):
    cs, sn = np.cos(yaw), np.sin(yaw)
    return u * cs - v * sn, u * sn + v * cs


def index_rollers(drv, sen, active, max_steps=34):
    """Closed-loop vision-guided roller indexing until leading parcel centers at x ~= 0."""
    act = np.asarray(active, dtype=bool).copy()
    aligned = np.zeros(drv.N, dtype=bool)
    last_obs = [None] * drv.N
    for step in range(max_steps):
        sen.sync(drv.sim.cur_bodies)
        feed = np.zeros(drv.N, dtype=np.float32)
        still = act & (~aligned)
        if not still.any():
            break
        for j in np.flatnonzero(still):
            obs = sen.observe_roller(j)
            last_obs[j] = obs
            if obs is None:
                continue
            x = obs[0]
            if abs(x) < 0.016:
                aligned[j] = True
                continue
            # Negative roller rad/s moves parcel toward -X (radius=0.0245m -> 8.0 rad/s ~= 0.20 m/s)
            feed[j] = float(np.clip(-x / 0.012, -8.5, 8.5))
        if not np.any(feed != 0.0):
            break
        for _ in range(4):
            drv.step_block(feed_vel=feed)
    drv.settle(4)
    sen.sync(drv.sim.cur_bodies)
    for j in np.flatnonzero(act):
        obs = sen.observe_roller(j)
        if obs is not None:
            last_obs[j] = obs
            if abs(obs[0]) < 0.055:
                aligned[j] = True
    return aligned, last_obs


def intake_to_worktable(drv, sen, active, roller_obs):
    """Closed-loop universal intake from incoming rollers (y~0.68) to worktable center (0, 0.035).
    Uses Side Arm 2's symmetric twin-finger pull along -Y with forward pitch for deep cartons,
    followed by closed-loop visual-feedback bimanual centering & squaring by Work Arms 0 & 1.
    """
    act = np.asarray(active, dtype=bool).copy()
    valid = np.array([act[j] and roller_obs[j] is not None for j in range(drv.N)], dtype=bool)
    if not valid.any():
        return np.zeros(drv.N, dtype=bool), [None] * drv.N

    # --- Phase 1: Side Arm 2 tilted-wrist back-wall pull onto worktable (up to 2 closed-loop visual passes) ---
    for push_pass in range(2):
        sen.sync(drv.sim.cur_bodies)
        do_push = np.zeros(drv.N, dtype=bool)
        obs_now = [None] * drv.N
        for j in np.flatnonzero(valid):
            o = sen.observe_worktable_carton(j)
            if o is not None and o["box"][1] < 0.22:
                continue  # Already cleanly on worktable!
            ro = sen.observe_roller(j)
            if ro is None:
                ro = o["box"] if o is not None else roller_obs[j]
            if ro is not None and ro[1] > 0.20:
                obs_now[j] = ro
                do_push[j] = True
        if not do_push.any():
            break

        # 1a–1c. Stage to the left, clear the back rim, then descend behind it.
        stage = drv.pose.copy()
        approach = drv.pose.copy()
        lower = drv.pose.copy()
        end = drv.pose.copy()
        for j in np.flatnonzero(do_push):
            px, py, l, w, h, yaw = obs_now[j]
            wy = abs(l * np.sin(yaw)) + abs(w * np.cos(yaw))
            edge = py + 0.5 * wy
            deep = edge > 0.82
            tall_deep = deep and h > 0.16
            # Only tall, deep rims need a narrow gap and tilted wrist for reach.
            if tall_deep:
                stage_grip = (0.010, 0.25, -0.20)
                reach_grip = (0.010, 0.55, -0.35)
            else:
                stage_grip = (0.068, 0.22 if deep else 0.0, 0.0)
                reach_grip = (0.068, 0.45 if deep else 0.0, 0.0)
            stage[j, 2] = [-0.54, 0.58, max(0.42, h + 0.14), yaw, *stage_grip]
            tx = float(np.clip(px, -0.22, 0.22))
            y_back = np.clip(edge + 0.060, 0.42, 1.00)
            approach[j, 2] = [tx, y_back, max(0.24, h + 0.085), yaw, *reach_grip]
            lower[j, 2] = approach[j, 2]
            if h < 0.085:
                lower[j, 2, 2] = z_e = max(0.042, h - 0.008)
            else:
                lower[j, 2, 2] = np.clip(h - 0.008 if deep else h - 0.016, 0.036, h + 0.004)
                z_e = np.clip(h - 0.016, 0.036, h - 0.004)
            y_end = np.clip(0.068 + 0.5 * wy + 0.016, 0.18, 0.52)
            end[j, 2] = [tx, y_end, z_e, 0.0, 0.068, 0.0, 0.0]
        drv.move_to(stage, steps=10, active=do_push)
        drv.move_to(approach, steps=12, active=do_push)
        drv.move_to(lower, steps=8, active=do_push, guard_wrist=28.0, guard_link=10.0, guard_arms=[2])

        # 1d. Unwind the wrist over both pulls, starting from the guarded pose.
        mid = 0.5 * (drv.pose + end)
        drv.move_to(mid, steps=20, active=do_push, guard_wrist=42.0, guard_link=10.5, guard_arms=[2])
        drv.move_to(end, steps=22, active=do_push, guard_wrist=42.0, guard_link=10.5, guard_arms=[2])

        # 1e. Back off +4 cm in +Y before lifting straight up & parking cleanly to REST_V2
        p_out = drv.pose.copy()
        p_out[do_push, 2, 1] += 0.042
        p_out[do_push, 2, 2] += 0.015
        drv.move_to(p_out, steps=5, active=do_push)
        for j in np.flatnonzero(do_push):
            p_out[j, 2, 2] = max(0.42, obs_now[j][4] + 0.14)
        drv.move_to(p_out, steps=8, active=do_push)
        drv.park_arms(arms=(2,), steps=10, active=do_push, lift_first=False)

    # --- Phase 2: Closed-Loop Bimanual Centering & Squaring on Worktable ---
    box_infos = center_and_square_carton(drv, sen, valid, target_xy=(0.0, 0.035), iters=3)
    placed = np.array([
        valid[j] and box_infos[j] is not None
        and abs(box_infos[j]["box"][0]) < 0.030
        and abs(box_infos[j]["box"][1] - 0.035) < 0.030
        for j in range(drv.N)
    ], dtype=bool)
    return placed, box_infos


def center_and_square_carton(drv, sen, active, target_xy=(0.0, 0.035), iters=3):
    """Closed-loop visual-feedback bimanual centering (x->tx, y->ty, yaw->0) using banked Work Arms 0 & 1."""
    act = np.asarray(active, dtype=bool).copy()
    tx, ty = target_xy
    infos = [None] * drv.N

    for it in range(iters):
        sen.sync(drv.sim.cur_bodies)
        need_y = np.zeros(drv.N, dtype=bool)
        square_y = np.zeros(drv.N, dtype=bool)
        dual_y = np.zeros(drv.N, dtype=bool)
        need_x = np.zeros(drv.N, dtype=bool)
        for j in np.flatnonzero(act):
            info = sen.observe_worktable_carton(j, expected_xy=target_xy)
            infos[j] = info
            if info is None:
                continue
            px, py, l, w, h, yaw = info["box"]
            square_y[j] = l >= 0.24 and abs(yaw) > 0.055
            dual_y[j] = l >= 0.28 or square_y[j]
            if abs(py - ty) > 0.012 or abs(yaw) > 0.035:
                need_y[j] = True
            if abs(px - tx) > 0.012:
                need_x[j] = True

        # 1. Use both arms for yaw correction down to 240 mm cartons.
        if need_y.any():
            p = drv.pose.copy()
            for j in np.flatnonzero(need_y):
                px, py, l, w, h, yaw = infos[j]["box"]
                wy = abs(l * np.sin(yaw)) + abs(w * np.cos(yaw))
                sgn = 1.0 if py >= ty else -1.0
                y_start = float(np.clip(py + sgn * (0.5 * wy + 0.048), -0.36, 0.56))
                zh = max(0.36, h + 0.10)
                if dual_y[j]:
                    span_x = float(np.clip(0.28 * l, min(0.115, 0.38 * l), 0.195))
                    # yaw=0 puts 68mm wide rubber faces flat against +-Y carton wall!
                    p[j, 0] = [px - span_x, y_start, zh, 0.0, 0.010, 0.0, 0.0]
                    p[j, 1] = [px + span_x, y_start, zh, 0.0, 0.010, 0.0, 0.0]
                else:
                    # Single arm with wide 68mm rubber flat face -> zero arm-to-arm collision!
                    a_use = 1 if px >= 0.0 else 0
                    a_oth = 1 - a_use
                    p[j, a_use] = [px, y_start, zh, 0.0, 0.010, 0.0, 0.0]
                    p[j, a_oth] = REST_V2[a_oth]
            drv.move_to(p, steps=10, active=need_y)
            for j in np.flatnonzero(need_y):
                px, py, l, w, h, yaw = infos[j]["box"]
                zd = float(np.clip(h - 0.014, 0.040, max(0.044, h - 0.004)))
                if dual_y[j]:
                    p[j, 0, 2] = zd
                    p[j, 1, 2] = zd
                else:
                    a_use = 1 if px >= 0.0 else 0
                    p[j, a_use, 2] = zd
            drv.move_to(p, steps=7, active=need_y, guard_wrist=22.0, guard_link=9.5, guard_arms=[0, 1])
            # Integrate each arm from the guarded descent so one corner can yield independently.
            y_cur = drv.pose[:, :2, 1].copy()
            pushes = []
            for j in np.flatnonzero(need_y):
                px, py, l, w, h, yaw = infos[j]["box"]
                sgn = 1.0 if py >= ty else -1.0
                # A 6 mm follow-through seats both corners even when already centered.
                follow = 0.006 if square_y[j] else 0.0
                y_end = float(np.clip(ty + sgn * (0.5 * w + 0.014 - follow), -0.32, 0.40))
                arms = (0, 1) if dual_y[j] else (1 if px >= 0.0 else 0,)
                for a in arms:
                    pushes.append((j, a, sgn, y_end))
            for _ in range(22):
                p = drv.pose.copy()
                telem = drv.last_telem
                for j, a, sgn, y_end in pushes:
                    fw = telem["wrist_peak"][j, a] if telem is not None else 0.0
                    fl = telem["link_peak"][j, a] if telem is not None else 0.0
                    if fw > 42.0 or fl > 10.5:
                        y_cur[j, a] += sgn * 0.004
                    elif fw < 32.0 and fl < 9.5:
                        advance = 0.012 if fw < 18.0 else 0.005
                        y_cur[j, a] += np.clip(y_end - y_cur[j, a], -advance, advance)
                    p[j, a, 1] = y_cur[j, a]
                drv.step_block(p)

            p = drv.pose.copy()
            for j, a, sgn, _ in pushes:
                p[j, a, 1] += sgn * 0.032
            drv.move_to(p, steps=5, active=need_y)
            drv.park_arms(arms=(0, 1), steps=9, active=need_y, lift_first=True)

        # 2. Adjust X with opposing work arm push from left (-X) or right (+X) upper wall
        if need_x.any():
            sen.sync(drv.sim.cur_bodies)
            do_x = np.zeros(drv.N, dtype=bool)
            for j in np.flatnonzero(need_x):
                info = sen.observe_worktable_carton(j, expected_xy=target_xy)
                if info is not None:
                    infos[j] = info
                    if abs(info["box"][0] - tx) > 0.012:
                        do_x[j] = True
            if do_x.any():
                p = drv.pose.copy()
                for j in np.flatnonzero(do_x):
                    px, py, l, w, h, yaw = infos[j]["box"]
                    wx = abs(l * np.cos(yaw)) + abs(w * np.sin(yaw))
                    arm_i = 1 if px >= tx else 0
                    sgn = 1.0 if arm_i == 1 else -1.0
                    x_st = float(np.clip(px + sgn * (0.5 * wx + 0.056), -0.54, 0.54))
                    # yaw=pi/2 puts 68mm wide rubber faces flat against +-X carton wall (only ~12mm thick along X!)
                    p[j, arm_i] = [x_st, py, max(0.36, h + 0.10), np.pi * 0.5, 0.010, 0.0, 0.0]
                    p[j, 1 - arm_i] = REST_V2[1 - arm_i]
                drv.move_to(p, steps=9, active=do_x)
                for j in np.flatnonzero(do_x):
                    px, py, l, w, h, yaw = infos[j]["box"]
                    arm_i = 1 if px >= tx else 0
                    p[j, arm_i, 2] = float(np.clip(h - 0.014, 0.040, max(0.044, h - 0.004)))
                drv.move_to(p, steps=7, active=do_x, guard_wrist=22.0, guard_link=9.5, guard_arms=[0, 1])
                for j in np.flatnonzero(do_x):
                    px, py, l, w, h, yaw = infos[j]["box"]
                    arm_i = 1 if px >= tx else 0
                    sgn = 1.0 if arm_i == 1 else -1.0
                    p[j, arm_i, 0] = float(np.clip(tx + sgn * (0.5 * l + 0.015), -0.48, 0.48))
                drv.move_to(p, steps=18, active=do_x, guard_wrist=34.0, guard_link=9.5, guard_arms=[0, 1])
                p = drv.pose.copy()
                for j in np.flatnonzero(do_x):
                    arm_i = 1 if infos[j]["box"][0] >= tx else 0
                    sgn = 1.0 if arm_i == 1 else -1.0
                    p[j, arm_i, 0] += sgn * 0.035
                drv.move_to(p, steps=5, active=do_x)
                drv.park_arms(arms=(0, 1), steps=9, active=do_x, lift_first=True)

    sen.sync(drv.sim.cur_bodies)
    for j in np.flatnonzero(act):
        infos[j] = sen.observe_worktable_carton(j, expected_xy=target_xy)
    return infos


def pivot_90_closed_loop(drv, sen, box_infos, active, direction=-1.0):
    """Smooth closed-loop 90-degree in-place carton rotation on the worktable (direction=-1 => -90 deg CW).
    Uses opposite diagonal outer-wall contact (Arm 0 stays on -X, Arm 1 stays on +X throughout the full 90 deg turn!)
    so even 600mm wide boxes pivot cleanly with <15 N wrist force and 0 N link force.
    """
    act = np.array([active[j] and box_infos[j] is not None for j in range(drv.N)], dtype=bool)
    if not act.any():
        return box_infos

    cxy = np.zeros((drv.N, 2), dtype=float)
    y0 = np.zeros(drv.N, dtype=float)
    rad_u = np.zeros(drv.N, dtype=float)
    dep_v = np.zeros(drv.N, dtype=float)
    z_push = np.zeros(drv.N, dtype=float)

    def _corner_pose(j, yaw_t, dr, dz_off):
        # For direction=-1 (CW): Arm 0 (s=-1) pushes near-left corner (-rad_u, -dep_v),
        # Arm 1 (s=+1) pushes far-right corner (+rad_u, +dep_v); as yaw rotates -90 deg, Arm 0 stays in -X, Arm 1 in +X!
        out = np.zeros((2, 7), dtype=float)
        h = box_infos[j]["box"][4]
        for a, s in enumerate((-1.0, 1.0)):
            ru = s * rad_u[j]
            dv = s * (-direction) * (dep_v[j] + dr)
            ox, oy = _rot2d(ru, dv, yaw_t)
            out[a] = [
                cxy[j, 0] + ox,
                cxy[j, 1] + oy,
                float(np.clip(h + dz_off, 0.028, 0.50)),
                float(np.angle(np.exp(1j * (yaw_t + a * np.pi * 0.5)))),
                0.019, 0.0, 0.0
            ]
        return out

    p = drv.pose.copy()
    for j in np.flatnonzero(act):
        px, py, l, w, h, yaw = box_infos[j]["box"]
        cxy[j] = [px, py]
        y0[j] = yaw
        rad_u[j] = max(0.04, 0.5 * l - 0.032)
        dep_v[j] = 0.5 * w + 0.018
        z_push[j] = float(np.clip(h - 0.008, 0.042, max(0.046, h - 0.002)))
        p[j, :2] = _corner_pose(j, yaw, dr=0.048, dz_off=0.130)
    drv.move_to(p, steps=10, active=act)

    # Descend cleanly outside the walls, then close in to contact walls
    for j in np.flatnonzero(act):
        p[j, :2] = _corner_pose(j, y0[j], dr=0.036, dz_off=z_push[j] - box_infos[j]["box"][4])
    drv.move_to(p, steps=7, active=act, guard_wrist=22.0, guard_link=9.5, guard_arms=[0, 1])
    for j in np.flatnonzero(act):
        p[j, :2] = _corner_pose(j, y0[j], dr=0.002, dz_off=z_push[j] - box_infos[j]["box"][4])
    drv.move_to(p, steps=6, active=act, guard_wrist=24.0, guard_link=10.0, guard_arms=[0, 1])

    # Smooth 28-step cosine-eased 90-deg rotation (+1.5 deg slight over-turn for springback)
    n_rot = 28
    target_turn = direction * (np.pi * 0.5 + 0.024)
    for s in range(1, n_rot + 1):
        alpha = 0.5 * (1.0 - np.cos(np.pi * s / n_rot))
        p = drv.pose.copy()
        for j in np.flatnonzero(act):
            ang = y0[j] + alpha * target_turn
            p[j, :2] = _corner_pose(j, ang, dr=0.0, dz_off=z_push[j] - box_infos[j]["box"][4])
        drv.step_block(p)
    drv.settle(3)

    # Release outward before lifting & parking
    p = drv.pose.copy()
    for j in np.flatnonzero(act):
        p[j, :2] = _corner_pose(j, y0[j] + target_turn, dr=0.045, dz_off=z_push[j] - box_infos[j]["box"][4] + 0.015)
    drv.move_to(p, steps=6, active=act)
    drv.park_arms(arms=(0, 1), steps=10, active=act, lift_first=True)
    return center_and_square_carton(drv, sen, act, target_xy=(0.0, 0.035), iters=2)


def slit_tape_closed_loop(drv, sen, box_infos, active):
    """Slit tape with 20 Hz Z-admittance at a 3.8 N setpoint, then return the tool to its observed dock."""
    # A pivot can swap the measured seam axes. Require a fresh taped lid.
    sen.sync(drv.sim.cur_bodies)
    act = np.zeros(drv.N, dtype=bool)
    for j in np.flatnonzero(active):
        fresh = sen.observe_worktable_carton(j)
        if fresh is not None:
            box_infos[j] = fresh
            act[j] = fresh["seal"] == "tape"
    if not act.any():
        return np.zeros(drv.N, dtype=bool)

    # Shift long cartons to bring the left seam end within Arm 1's reach.
    long_box = np.array([act[j] and box_infos[j]["box"][2] > 0.42 for j in range(drv.N)], dtype=bool)

    def recenter_long_boxes():
        recentered = center_and_square_carton(drv, sen, long_box, target_xy=(0.0, 0.035), iters=1)
        for j in np.flatnonzero(long_box):
            if recentered[j] is not None:
                box_infos[j]["box"][:2] = recentered[j]["box"][:2]
                box_infos[j]["box"][5] = recentered[j]["box"][5]

    if long_box.any():
        shifted = center_and_square_carton(drv, sen, long_box, target_xy=(0.15, 0.035), iters=1)
        for j in np.flatnonzero(long_box):
            if shifted[j] is not None:
                box_infos[j] = shifted[j]
            act[j] = shifted[j] is not None and shifted[j]["seal"] == "tape"
        if not act.any():
            recenter_long_boxes()
            return act

    sen.sync(drv.sim.cur_bodies)
    dock_poses = np.zeros((drv.N, 4), dtype=float)
    for j in np.flatnonzero(act):
        dock_poses[j] = sen.observe_slitter(j)

    # 1. Pick up guarded slitter from dock with Right Arm 1 (finger-force-regulated gentle clamp!)
    p = drv.pose.copy()
    for j in np.flatnonzero(act):
        sx, sy, sz, syaw = dock_poses[j]
        p[j, 1] = [sx, sy, 0.24, syaw, 0.044, 0.0, 0.0]
    drv.move_to(p, steps=12, active=act)
    for j in np.flatnonzero(act):
        p[j, 1, 2] = 0.050  # z_tip = 0.033 (center of slitter grip block z in [0.018, 0.064])
    drv.move_to(p, steps=8, active=act, guard_wrist=20.0, guard_link=9.0, guard_arms=[1])
    drv.force_clamp_single(1, target_force=16.0, min_gap=0.0268, step_gap=0.0018, max_steps=16, active=act)
    preload = drv.pose.copy()
    preload[act, 1, 4] -= 0.0018
    drv.step_block(preload)
    # Lift straight up
    p = drv.pose.copy()
    for j in np.flatnonzero(act):
        h = box_infos[j]["box"][4]
        p[j, 1, 2] = max(0.36, h + 0.16)
    drv.move_to(p, steps=10, active=act)

    # 2. Safe high arc waypoint AROUND Arm 1's shoulder (+0.52, +0.05) -> avoids r < 0.20 shoulder singularity!
    p = drv.pose.copy()
    for j in np.flatnonzero(act):
        h = box_infos[j]["box"][4]
        p[j, 1, 0] = 0.50
        p[j, 1, 1] = 0.06
        p[j, 1, 2] = max(0.36, h + 0.16)
    drv.move_to(p, steps=10, active=act)

    # 3. Position slitter safely INSIDE right end of lid (22mm from edge) for tactile touchdown,
    #    then sweep 5 mm beyond each seam end to cover both edge segments.
    starts = np.zeros((drv.N, 2), dtype=float)
    ends = np.zeros((drv.N, 2), dtype=float)
    land_pts = np.zeros((drv.N, 2), dtype=float)
    lat_dir = np.zeros((drv.N, 2), dtype=float)
    slit_yaw = np.zeros(drv.N, dtype=float)
    centers = np.zeros((drv.N, 2), dtype=float)
    span = np.zeros(drv.N, dtype=float)
    p = drv.pose.copy()
    for j in np.flatnonzero(act):
        px, py, l, w, h, yaw = box_infos[j]["box"]
        off = box_infos[j]["seam_offset"]
        is_dep = (box_infos[j]["seam_axis"] == "depth")
        centers[j] = px, py
        span[j] = w if is_dep else l
        if is_dep:
            u0, v0 = off, -0.5 * w - 0.005
            u1, v1 = off,  0.5 * w + 0.005
            ul, vl = off, -0.5 * w + 0.022
            lx, ly = _rot2d(1.0, 0.0, yaw)
            slit_yaw[j] = float(np.angle(np.exp(1j * (yaw + np.pi * 0.5))))
        else:
            u0, v0 =  0.5 * l + 0.005, off
            u1, v1 = -0.5 * l - 0.005, off
            ul, vl =  0.5 * l - 0.022, off
            lx, ly = _rot2d(0.0, 1.0, yaw)
            slit_yaw[j] = yaw
        dx0, dy0 = _rot2d(u0, v0, yaw)
        dx1, dy1 = _rot2d(u1, v1, yaw)
        dxl, dyl = _rot2d(ul, vl, yaw)
        starts[j] = [px + dx0, py + dy0]
        ends[j] = [px + dx1, py + dy1]
        land_pts[j] = [px + dxl, py + dyl]
        lat_dir[j] = [lx, ly]
        p[j, 1, 0] = land_pts[j, 0]
        p[j, 1, 1] = land_pts[j, 1]
        p[j, 1, 2] = max(0.32, h + 0.14)
        p[j, 1, 3] = slit_yaw[j]
        p[j, 1, 5] = 0.0
        p[j, 1, 6] = 0.0
    drv.move_to(p, steps=12, active=act)
    for j in np.flatnonzero(act):
        h = box_infos[j]["box"][4]
        p[j, 1, 2] = h + 0.050 + 0.018
    drv.move_to(p, steps=8, active=act, guard_wrist=20.0, guard_link=9.0, guard_arms=[1])

    # Gentle tactile Z touchdown safely ON TOP of flat lid until wrist feels >= 2.8 N upward reaction
    landed = np.zeros(drv.N, dtype=bool)
    for _ in range(24):
        go = act & (~landed)
        if not go.any():
            break
        p = drv.pose.copy()
        p[go, 1, 2] -= 0.0018
        telem = drv.step_block(p)
        fz = np.abs(telem["wrist_force"][:, 1, 2])
        landed |= go & ((fz >= 2.8) | (telem["wrist_peak"][:, 1] >= 10.0))
    z_touch = drv.pose[:, 1, 2].copy()
    cutting = act & landed
    seam_dir = np.column_stack((np.cos(slit_yaw), np.sin(slit_yaw)))

    def sweep(start, end, steps, gain, limit):
        for step in range(1, steps + 1):
            xy = start + (step / steps) * (end - start)
            dist_along = np.abs(np.sum((xy - centers) * seam_dir, axis=1))
            inside_lid = dist_along < 0.5 * span - 0.006
            p = drv.pose.copy()
            telem = drv.last_telem
            if telem is not None:
                # Latch overloads through all passes to avoid a catch-up move.
                cutting[(telem["wrist_peak"][:, 1] > 48.0) | (telem["link_peak"][:, 1] > 11.0)] = False
                fz = np.abs(telem["wrist_force"][:, 1, 2])
                dz = np.clip((fz - 3.8) * gain, -limit, limit)
                dz[~inside_lid] = np.maximum(0.0, dz[~inside_lid])
                p[cutting, 1, 2] += dz[cutting]
            p[cutting, 1, :2] = xy[cutting]
            z_floor = z_touch[act] - np.where(inside_lid[act], 0.0060, 0.0018)
            p[act, 1, 2] = np.clip(p[act, 1, 2], z_floor, z_touch[act] + 0.012)
            drv.step_block(p)

    # 4. Glide to the seam start, then raster at 3.8 N with lateral offsets of ±1.5 mm.
    sweep(land_pts, starts, steps=6, gain=0.00025, limit=0.0008)
    for pass_dir, lat_off in [(1, 0.0), (-1, 0.0015), (1, -0.0015)]:
        p_a = (starts if pass_dir == 1 else ends) + lat_off * lat_dir
        p_b = (ends if pass_dir == 1 else starts) + lat_off * lat_dir
        sweep(p_a, p_b, steps=28, gain=0.00028, limit=0.0010)

    # 5. Lift slitter cleanly, arc AROUND shoulder back to observed dock position
    p = drv.pose.copy()
    for j in np.flatnonzero(act):
        p[j, 1, 2] = max(0.36, box_infos[j]["box"][4] + 0.16)
    drv.move_to(p, steps=8, active=act)

    p = drv.pose.copy()
    for j in np.flatnonzero(act):
        p[j, 1, 0] = 0.50
        p[j, 1, 1] = 0.06
        p[j, 1, 2] = max(0.36, box_infos[j]["box"][4] + 0.16)
        p[j, 1, 3] = dock_poses[j, 3]
    drv.move_to(p, steps=10, active=act)

    p = drv.pose.copy()
    for j in np.flatnonzero(act):
        sx, sy, sz, syaw = dock_poses[j]
        p[j, 1, 0] = sx
        p[j, 1, 1] = sy
        p[j, 1, 2] = 0.24
        p[j, 1, 3] = syaw
    drv.move_to(p, steps=12, active=act)
    p[act, 1, 2] = 0.0495
    drv.move_to(p, steps=12, active=act, guard_wrist=10.0, guard_link=9.0, guard_arms=[1])
    # Hold the actual touchdown pose while releasing, then clear the handle vertically.
    p = drv.pose.copy()
    p[act, 1, 4] = 0.044
    drv.move_to(p, steps=6, active=act)
    p[act, 1, 4] = 0.072
    drv.move_to(p, steps=4, active=act)
    drv.park_arms(arms=(1,), steps=10, active=act, lift_first=True)

    # Re-center long cartons back to (0.0, 0.035) after slitting!
    if long_box.any():
        recenter_long_boxes()
    return cutting


_TIP_DZ = 0.0164


def _measure_z_err(drv, z_nom, arms=(0, 1)):
    """TCP height error from the latest onboard joint encoders, in metres."""
    import robot  # install_v2() configures the mounted arms before the first move.

    encoders = drv.last_telem["arm_q"]
    err = np.zeros((drv.N, 2))
    for a in arms:
        joints = encoders[:, 0:6] if a == 0 else encoders[:, 8:14]
        for j, q_act in enumerate(joints):
            err[j, a] = z_nom[j] - robot.ARMS[a].fk_tcp(q_act)[0][2]
    return err


class _FlapSweep:
    """Latch each overloaded lane at its last pre-contact command until withdrawal."""

    def __init__(self, drv):
        self.drv = drv
        self.frozen = np.zeros(drv.N, dtype=bool)
        self.hold = drv.pose.copy()

    def step(self, p):
        self.hold[~self.frozen] = self.drv.pose[~self.frozen]
        p[self.frozen] = self.hold[self.frozen]
        telem = self.drv.step_block(p)
        self.frozen |= ((telem["wrist_peak"][:, :2].max(axis=1) > 50.0)
                        | (telem["link_peak"][:, :2].max(axis=1) > 11.0))
        return telem


def _trim_entry_z(drv, z_nom, selected, sweep):
    """Correct tracking lag on the working fingers only, leaving braces parked."""
    lanes, arms = np.nonzero(selected)
    trim = np.zeros((drv.N, 2))
    for _ in range(3):
        err = _measure_z_err(drv, z_nom, arms=np.unique(arms))
        trim[selected] = np.clip(trim[selected] + 0.85 * err[selected], -0.002, 0.010)
        p = drv.pose.copy()
        p[lanes, arms, 2] = z_nom[lanes] + trim[selected]
        sweep.step(p)
    return trim


def _drag_carton_forward(drv, box_infos, side_drag, delta):
    """Move deep cartons by the side walls without reaching behind the pedestals."""
    center = np.zeros((drv.N, 2))
    yaw = np.zeros(drv.N)
    z = np.zeros(drv.N)
    high = drv.pose.copy()
    for j in np.flatnonzero(side_drag):
        px, py, l, _, h, yaw[j] = box_infos[j]["box"]
        y = max(-0.20, py)
        z[j] = np.clip(h - 0.022, 0.042, 0.24)
        for a, sign in enumerate((-1, 1)):
            high[j, a] = [px + sign * (0.5 * l + 0.040), y, max(0.36, h + 0.10),
                          yaw[j], 0.004, 0.0, 0.0]
        # The yaw-aligned clamp moves one wrist toward -Y. Reserve room for
        # the initial span and up to 3 mm of force relief per drag step.
        center[j] = [px, max(y, -0.265 + (0.5 * l + 0.061) * abs(np.sin(yaw[j])))]
    drv.move_to(high, steps=10, active=side_drag)
    low = high.copy()
    low[side_drag, :2, 2] = z[side_drag, None]
    hit, _ = drv.move_to(low, steps=7, active=side_drag, guard_wrist=22.0, guard_link=9.0, guard_arms=[0, 1])
    drag = side_drag & ~hit
    if drag.any():
        sep, _, _ = drv.force_clamp_dual(center, yaw, target_force=16.0, step_sep=0.003,
                                         max_steps=34, active=drag)
        for s in range(1, 15):
            xy = center.copy()
            xy[:, 1] += delta * (0.5 - 0.5 * np.cos(np.pi * s / 14.0))
            if np.any(sep[drag] > 0.55):
                # The driver's force loop caps separation at 550 mm. Apply its
                # 16 N feedback here for wider cartons to avoid a sudden pinch.
                wf = drv.last_telem["wrist_force"][:, :2, :2]
                axis = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
                normal = (wf * axis[:, None, :]).sum(axis=2) * [-1, 1]
                force = np.maximum(normal, 0.0).mean(axis=1)
                relief = drv.last_telem["wrist_peak"][:, :2].max(axis=1) > 48.0
                adjust = np.where(relief, 0.003, np.clip((force - 16.0) * 0.00018, -0.0025, 0.0025))
                sep[drag] += adjust[drag]
                sep, _ = drv.dual_arc_step(xy, z, yaw, sep, hold_force=0.0, active=drag)
            else:
                sep, _ = drv.dual_arc_step(xy, z, yaw, sep, hold_force=16.0, active=drag)
    release = drv.pose.copy()
    release[side_drag, 0, 0] -= 0.045
    release[side_drag, 1, 0] += 0.045
    drv.move_to(release, steps=5, active=side_drag)
    drv.park_arms((0, 1), steps=10, active=side_drag, lift_first=True)


def _slide_y_closed(drv, sen, box_infos, active_mask, y_targets):
    """Slide from a reachable wall, then refresh geometry without reclassifying the lid."""
    tracked = np.asarray(active_mask, dtype=bool).copy()
    targets = np.broadcast_to(y_targets, (drv.N,))
    delta = np.zeros(drv.N)
    wall_push = np.zeros(drv.N, dtype=bool)
    for j in np.flatnonzero(tracked):
        _, py, _, w, _, _ = box_infos[j]["box"]
        delta[j] = targets[j] - py
        wall_push[j] = py - 0.5 * w - 0.048 >= -0.265

    side_drag = tracked & (delta > 0) & ~wall_push
    if side_drag.any():
        _drag_carton_forward(drv, box_infos, side_drag, delta)

    for backward in (True, False):
        act = tracked & ((delta < 0) if backward else ((delta > 0) & wall_push))
        if not act.any():
            continue
        arms = [2] if backward else [0, 1]
        high = drv.pose.copy()
        low = drv.pose.copy()
        push = drv.pose.copy()
        moving = np.zeros(drv.pose.shape[:2], dtype=bool)
        for j in np.flatnonzero(act):
            px, py, l, w, h, yaw = box_infos[j]["box"]
            if backward:
                contacts = [(2, px)]
                y_start = py + 0.5 * w + 0.055
                y_end = targets[j] + 0.5 * w + 0.015
                z = np.clip(h - 0.018, 0.040, h - 0.006)
            else:
                span = np.clip(0.28 * l, 0.115, 0.19)
                contacts = [(0, px - span), (1, px + span)] if l >= 0.28 else [(0, px)]
                y_start = py - 0.5 * w - 0.048
                y_end = targets[j] - 0.5 * w - 0.014
                z = np.clip(h - 0.016, 0.040, h - 0.005)
            for a, x in contacts:
                moving[j, a] = True
                high[j, a] = [x, y_start, max(0.36, h + 0.10), yaw if backward else 0.0, 0.010, 0.0, 0.0]
                low[j, a] = high[j, a]
                low[j, a, 2] = z
                push[j, a] = low[j, a]
                push[j, a, 1] = y_end
        drv.move_to(high, steps=10, active=act)
        hit, _ = drv.move_to(low, steps=7, active=act, guard_wrist=22.0, guard_link=9.0, guard_arms=arms)
        # A first-tick contact retreats from y_start, before the push has
        # created any additional clearance from the pedestal.
        retreat = 0.006 if backward else min(0.006, float(low[moving, 1].min()) + 0.265)
        drv.move_to(push, steps=14, active=act & ~hit, guard_wrist=52.0 if backward else 38.0, guard_link=10.5,
                    guard_arms=arms, retreat_mm=retreat)
        p = drv.pose.copy()
        p[moving, 1] += 0.050 if backward else -0.045
        if not backward:
            p[moving, 1] = np.maximum(-0.265, p[moving, 1])
        drv.move_to(p, steps=5, active=act)
        drv.park_arms(arms, steps=10, active=act, lift_first=True)

    moved = tracked & (delta != 0)
    if moved.any():
        sen.sync(drv.sim.cur_bodies)
        for j in np.flatnonzero(moved):
            px = box_infos[j]["box"][0]
            obs = sen.observe_worktable_carton(j, expected_xy=(px, targets[j]))
            if obs is None:
                tracked[j] = False
            else:
                box_infos[j]["box"] = obs["box"].copy()
    return tracked


def _open_outer_flap_edge(drv, box_infos, active_mask, flap_side):
    """Pinch only the outer edges and follow their hinge arc under wrist feedback."""
    act = np.asarray(active_mask, dtype=bool)
    lanes = np.flatnonzero(act)
    if not lanes.size:
        return
    front = flap_side == -1
    bank = 0.21
    a_end = 2.50 if front else 2.75
    dz = _TIP_DZ
    length = np.zeros(drv.N)
    sep = np.zeros(drv.N)
    rad = np.zeros(drv.N)
    maxp = np.zeros(drv.N)
    is_mailer = np.zeros(drv.N, dtype=bool)
    z_nom = np.zeros(drv.N)
    trim = np.zeros((drv.N, 2))
    for j in lanes:
        info = box_infos[j]
        _, _, l, w, h_top, _ = info["box"]
        length[j] = l
        is_mailer[j] = info["shell"] == "mailer"
        depth = 0.5 * w - flap_side * info["seam_offset"]
        if front:
            frac = 0.48
            maxp[j] = 0.62 if h_top < 0.11 else 0.80
        else:
            frac = 0.36 if is_mailer[j] else (0.46 if h_top <= 0.25 else 0.40)
            maxp[j] = 0.44 if l > 0.48 else 0.52
        r_max = 0.085 if front else 0.078
        rad[j] = np.clip(depth * frac, 0.010, min(r_max, max(0.011, depth - 0.004)))
        z_base = h_top - (0.0026 if h_top > 0.20 else 0.0018)
        z_nom[j] = z_base + dz * np.cos(bank) - 0.008 * np.sin(bank)
        sep[j] = l + 2 * (0.008 * np.cos(bank) + dz * np.sin(bank) + 0.014)

    def edge_pose(mask, a, rise=0.0, spread=0.0):
        p = drv.pose.copy()
        for j in np.flatnonzero(mask):
            px, py, _, w, _, yaw = box_infos[j]["box"]
            tilt = min(maxp[j], a)
            r = rad[j]
            half_u = 0.5 * (sep[j] + spread) + dz * (np.cos(tilt) - 1.0) * np.sin(bank)
            r_pull = min(0.004, r * 0.08)
            r -= r_pull * np.sin(min(a, np.pi / 2))
            a_eff = a - 0.035 * np.clip((a - 0.55) / 0.70, 0.0, 1.0)
            along = flap_side * (0.5 * w - r * np.cos(a_eff) + dz * np.sin(tilt))
            zt = z_nom[j] + dz * (np.cos(tilt) - 1.0) * np.cos(bank) + r * np.sin(a_eff) + rise
            if not front:
                prog = np.clip((a - 0.33) / 0.66, 0.0, 1.0)
                down = squeeze = 0.0022 * prog
                along -= down * np.sin(a)
                zt -= down * np.cos(a)
                half_u -= squeeze
            for arm, sgn_u in enumerate((-1, 1)):
                dx, dy = _rot2d(sgn_u * half_u, along, yaw)
                yw = yaw + sgn_u * np.pi if front else yaw
                p[j, arm] = [px + dx, py + dy, min(0.55, zt + trim[j, arm]),
                             yw, 0.003, -tilt, flap_side * sgn_u * bank]
        return p

    drv.move_to(edge_pose(act, 0.0, rise=0.09), steps=10, active=act)
    drv.move_to(edge_pose(act, 0.0), steps=7, active=act, guard_wrist=18.0, guard_link=9.0, guard_arms=[0, 1])
    sweep = _FlapSweep(drv)
    trim = _trim_entry_z(drv, z_nom, np.repeat(act[:, None], 2, axis=1), sweep)

    # The front requires a width check to reject early dust-flap contact.
    locked = ~act
    lock_force = np.where(is_mailer, 20.0, 17.0)
    for _ in range(56):
        go = act & ~locked & ~sweep.frozen
        if not go.any():
            break
        sep[go] -= 0.0014
        forces = sweep.step(edge_pose(go, 0.0))["wrist_peak"][:, :2]
        fmin, fmax = forces.min(axis=1), forces.max(axis=1)
        if front:
            contact = ((sep <= length + 0.0075) & (fmin >= lock_force)) | (fmax >= 28.0)
        else:
            contact = (fmin >= 24.0) | (fmax >= 42.0)
        locked |= go & (contact | (sep <= length - 0.025))

    clamp = sep.copy()
    if front:
        sep[act & (length > 0.45)] -= 0.002
        sep[act & is_mailer] -= 0.0025
    else:
        sep[act] -= 0.0022
    for a in np.linspace(0.05, a_end, 29 if front else 28):
        forces = drv.last_telem["wrist_peak"][:, :2]
        fmin, fmax = forces.min(axis=1), forces.max(axis=1)
        if front:
            change = np.where(fmax > 28.0, 0.0018, np.where(fmin < 15.5, -0.0014, 0.0))
            sep[act] = np.clip(sep[act] + change[act], clamp[act] - 0.007, clamp[act] + 0.015)
        else:
            change = np.where(fmax > 48.0, 0.0016, np.where(fmin < 34.0, -0.0016, 0.0))
            sep[act] = np.clip(sep[act] + change[act], clamp[act] - 0.011, clamp[act] + 0.012)
        sweep.step(edge_pose(act, a))
    # A stalled lane must not jump to the end of the hinge arc during release.
    release = act & ~sweep.frozen
    drv.move_to(edge_pose(release, a_end, rise=0.06, spread=0.11), steps=6, active=release)
    drv.park_arms((0, 1), steps=10, active=act, lift_first=True)
    drv.settle(4)


def _retry_back_spatula(drv, box_infos, active_mask):
    """Insert Arm 0 at the observed seam and scoop toward the back hinge."""
    act = np.asarray(active_mask, dtype=bool)
    lanes = np.flatnonzero(act)
    if not lanes.size:
        return
    dz = _TIP_DZ
    radius = np.zeros(drv.N)
    z_nom = np.zeros(drv.N)
    high = drv.pose.copy()
    for j in lanes:
        px, py, _, w, h_top, yaw = box_infos[j]["box"]
        off = box_infos[j]["seam_offset"]
        v_tip = off - 0.014
        dx, dy = _rot2d(0.0, v_tip - dz * np.sin(0.95), yaw)
        z_nom[j] = h_top - 0.005 + dz * np.cos(0.95)
        # Leave 26 mm of blade travel beyond the seam, within vertical reach.
        radius[j] = np.clip(0.5 * w - off - 0.026, 0.025, max(0.025, 0.525 - h_top))
        high[j, 0] = [px + dx, py + dy, min(0.54, h_top + 0.11), yaw, 0.003, 0.95, 0.0]
        high[j, 1] = REST_V2[1]
    drv.move_to(high, steps=10, active=act)
    p = drv.pose.copy()
    p[act, 0, 2] = z_nom[act]
    drv.move_to(p, steps=7, active=act, guard_wrist=20.0, guard_link=9.0, guard_arms=[0])
    selected = np.zeros((drv.N, 2), dtype=bool)
    selected[act, 0] = True
    sweep = _FlapSweep(drv)
    trim = _trim_entry_z(drv, z_nom, selected, sweep)

    def scoop_pose(a):
        pitch = 0.95 - 0.60 * a / np.deg2rad(130.0)
        p = drv.pose.copy()
        for j in lanes:
            px, py, _, w, h_top, yaw = box_infos[j]["box"]
            v_tip = 0.5 * w - radius[j] * np.cos(a)
            z_tip = h_top - 0.005 + radius[j] * np.sin(a)
            dx, dy = _rot2d(0.0, v_tip - dz * np.sin(pitch), yaw)
            p[j, 0] = [px + dx, py + dy, z_tip + dz * np.cos(pitch) + trim[j, 0],
                       yaw, 0.003, pitch, 0.0]
        return p

    drv.move_to(scoop_pose(0.0), steps=8, active=act & ~sweep.frozen, guard_wrist=24.0, guard_link=10.0, guard_arms=[0])
    for a in np.linspace(0.05, np.deg2rad(130.0), 22):
        sweep.step(scoop_pose(a))
    drv.park_arms((0,), steps=10, active=act, lift_first=True)
    drv.settle(4)


def _flip_mailers(drv, sen, box_infos, retry):
    """Track the original carton axes through two camera-referenced quarter turns."""
    flipped = retry.copy()
    current = box_infos
    for _ in range(2):
        if not flipped.any():
            return flipped
        current = pivot_90_closed_loop(drv, sen, current, flipped, direction=-1.0)
        for j in np.flatnonzero(flipped):
            if current[j] is None:
                flipped[j] = False

    # fit_rect_2d folds yaw into +/-45 degrees. Restore the half-turn in the
    # stored carton frame, but present the lid to the front opener in world -Y.
    front_infos = list(box_infos)
    for j in np.flatnonzero(flipped):
        box = current[j]["box"].copy()
        front_infos[j] = dict(box_infos[j], box=box.copy(), seam_offset=-box_infos[j]["seam_offset"])
        box[5] = np.angle(np.exp(1j * (box[5] - np.pi)))
        box_infos[j]["box"] = box
    _open_outer_flap_edge(drv, front_infos, flipped, flap_side=-1)
    return flipped


def _world_arm(yaw, inner, side):
    """Map a local hinge normal to the negative or positive world-side arm."""
    dx, dy = _rot2d(side, 0.0, yaw) if inner else _rot2d(0.0, side, yaw)
    return int((dx if abs(dx) >= abs(dy) else dy) > 0.0)


def _open_inner_flap(drv, box_infos, active_mask, sgn_u):
    """Wedge one local dust flap, using an opposing arm only within its reach."""
    act = np.asarray(active_mask, dtype=bool)
    lanes = np.flatnonzero(act)
    if not lanes.size:
        return
    dz = _TIP_DZ
    arm_for = np.zeros(drv.N, dtype=int)
    z_nom = np.zeros(drv.N)
    high = drv.pose.copy()
    low = drv.pose.copy()
    for j in lanes:
        px, py, l, w, h_top, yaw = box_infos[j]["box"]
        same = _world_arm(yaw, True, sgn_u)
        opposing = l <= 0.42
        arm_i = 1 - same if opposing else same
        arm_for[j] = arm_i
        other_a = 1 - arm_i
        u_tip_start = sgn_u * max(0.0, 0.5 * l - min(l, w) * 0.48 - 0.012)
        dx, dy = _rot2d(u_tip_start - sgn_u * dz * np.sin(0.88), 0.0, yaw)
        high[j, arm_i] = [px + dx, py + dy, min(0.54, h_top + 0.11), yaw, 0.002, 0.0, -sgn_u * 0.88]
        z_nom[j] = h_top - 0.0028
        low[j, arm_i] = high[j, arm_i]
        low[j, arm_i, 2] = z_nom[j]
        if opposing and h_top > 0.085:
            dx, dy = _rot2d(sgn_u * (0.5 * l + 0.045), 0.0, yaw)
            high[j, other_a] = [px + dx, py + dy, min(0.54, h_top + 0.08), yaw, 0.060, 0.0, 0.0]
            dx, dy = _rot2d(sgn_u * (0.5 * l + 0.031), 0.0, yaw)
            low[j, other_a] = [px + dx, py + dy, max(0.042, h_top - 0.032), yaw, 0.060, 0.0, 0.0]
        else:
            high[j, other_a] = low[j, other_a] = REST_V2[other_a]

    drv.move_to(high, steps=10, active=act)
    drv.move_to(low, steps=8, active=act, guard_wrist=20.0, guard_link=9.0, guard_arms=[0, 1])
    selected = np.zeros((drv.N, 2), dtype=bool)
    selected[lanes, arm_for[lanes]] = True
    sweep = _FlapSweep(drv)
    trim = _trim_entry_z(drv, z_nom, selected, sweep)
    p = drv.pose.copy()
    for j in lanes:
        p[j, arm_for[j], :2] += _rot2d(sgn_u * 0.024, 0.0, box_infos[j]["box"][5])
    drv.move_to(p, steps=5, active=act & ~sweep.frozen, guard_wrist=24.0, guard_link=10.0, guard_arms=[0, 1])

    for a in np.linspace(0.12, 2.28, 18):
        lead = 0.014 * min(a / 0.75, 1.0)
        tilt = 0.88 * (1.0 - 0.55 * min(1.0, a / 1.5))
        p = drv.pose.copy()
        for j in lanes:
            px, py, l, w, _, yaw = box_infos[j]["box"]
            arm_i = arm_for[j]
            rad_in = max(0.025, min(l, w) * 0.32)
            u_tip = sgn_u * (0.5 * l - rad_in * np.cos(a) - lead)
            dx, dy = _rot2d(u_tip - sgn_u * dz * np.sin(tilt), 0.0, yaw)
            z_tcp = z_nom[j] + rad_in * np.sin(a) + dz * (np.cos(tilt) - np.cos(0.88))
            p[j, arm_i] = [px + dx, py + dy, min(0.55, z_tcp + trim[j, arm_i]),
                           yaw, 0.002, 0.0, -sgn_u * tilt]
        sweep.step(p)
    drv.park_arms((0, 1), steps=10, active=act, lift_first=True)
    drv.settle(3)


def open_carton_all_styles(drv, sen, box_infos, active):
    """Open ALL closed carton styles using closed-loop circular hinge-arc sweeps:
      - open return: no-op
      - lift lid: dual-arm pick lid -> stage at (0, -0.44)
      - regular / offset seam (and pivoted end seam): sweep outer back/front flaps -> sweep inner left/right flaps
      - mailer: lift main lid -> sweep side dust flaps
    """
    act = np.array([active[j] and box_infos[j] is not None for j in range(drv.N)], dtype=bool)
    if not act.any():
        return np.zeros(drv.N, dtype=bool)

    # --- A. Lift-lid boxes: dual-arm grasp lid lip & place on front staging pad ---
    is_lift = np.array([act[j] and box_infos[j]["shell"] == "lift lid" for j in range(drv.N)], dtype=bool)
    if is_lift.any():
        cxy = np.zeros((drv.N, 2), dtype=float)
        y0 = np.zeros(drv.N, dtype=float)
        z_grip = np.zeros(drv.N, dtype=float)
        p = drv.pose.copy()
        for j in np.flatnonzero(is_lift):
            px, py, l, w, h, yaw = box_infos[j]["box"]
            cxy[j] = [px, py]
            y0[j] = yaw
            z_grip[j] = max(0.025, h - 0.008)
            sep0 = l + 0.055
            cs, sn = np.cos(yaw), np.sin(yaw)
            for a, sgn in enumerate((-1.0, 1.0)):
                p[j, a] = [px + sgn * 0.5 * sep0 * cs, py + sgn * 0.5 * sep0 * sn, max(0.36, h + 0.12), yaw, 0.020, 0.0, 0.0]
        drv.move_to(p, steps=10, active=is_lift)
        for j in np.flatnonzero(is_lift):
            p[j, 0, 2] = z_grip[j]
            p[j, 1, 2] = z_grip[j]
        drv.move_to(p, steps=8, active=is_lift, guard_wrist=22.0, guard_link=8.0, guard_arms=[0, 1])
        sep, _, _ = drv.force_clamp_dual(cxy, y0, target_force=11.0, sep_min=0.10, step_sep=0.003, max_steps=18, active=is_lift)
        # Lift straight up & carry to front staging pad (0, -0.44)
        z_hi = np.array([max(0.36, (box_infos[j]["box"][4] if is_lift[j] else 0.15) + 0.15) for j in range(drv.N)])
        for s in range(1, 12):
            zt = z_grip + (s / 11.0) * (z_hi - z_grip)
            sep, _ = drv.dual_arc_step(cxy, zt, y0, sep, hold_force=11.0, active=is_lift)
        stg = np.tile(STAGE_XY, (drv.N, 1)).astype(float)
        for s in range(1, 15):
            alpha = 0.5 * (1.0 - np.cos(np.pi * s / 14.0))
            xy = cxy + alpha * (stg - cxy)
            ang = y0 * (1.0 - alpha)
            sep, _ = drv.dual_arc_step(xy, z_hi, ang, sep, hold_force=11.0, active=is_lift)
        z_lo = np.full(drv.N, 0.025)
        for s in range(1, 13):
            zt = z_hi + (s / 12.0) * (z_lo - z_hi)
            sep, _ = drv.dual_arc_step(stg, zt, np.zeros(drv.N), sep, hold_force=10.0, active=is_lift)
        # Release outward & park
        p = drv.pose.copy()
        for j in np.flatnonzero(is_lift):
            p[j, 0, 0] -= 0.045
            p[j, 1, 0] += 0.045
        drv.move_to(p, steps=6, active=is_lift)
        drv.park_arms(arms=(0, 1), steps=10, active=is_lift, lift_first=True)

    # B1. Make room for the back hinge while the front wall is still closed.
    is_flap = np.array([
        act[j] and box_infos[j]["shell"] in ("regular", "offset seam", "end seam", "mailer")
        for j in range(drv.N)
    ], dtype=bool)
    if is_flap.any():
        targets = np.zeros(drv.N)
        for j in np.flatnonzero(is_flap):
            _, py, _, w, _, _ = box_infos[j]["box"]
            targets[j] = np.clip(0.07 - 0.5 * w, -0.17, -0.02) if py + 0.5 * w > 0.095 else py
        tracked = _slide_y_closed(drv, sen, box_infos, is_flap, targets)
        _open_outer_flap_edge(drv, box_infos, tracked, flap_side=1)

        retry = np.zeros(drv.N, dtype=bool)
        flip = np.zeros(drv.N, dtype=bool)
        sen.sync(drv.sim.cur_bodies)
        for j in np.flatnonzero(tracked):
            info = box_infos[j]
            obs = sen.observe_worktable_carton(j, known_box=info["box"])
            if obs is not None and obs["fill"] > 0.72:
                if info["shell"] == "mailer":
                    flip[j] = True
                elif info["box"][2] > 0.30:
                    retry[j] = True
        _retry_back_spatula(drv, box_infos, retry)
        mailer_flipped = _flip_mailers(drv, sen, box_infos, flip)
        tracked &= ~flip | mailer_flipped

        # B2. Push on the closed front wall. A flipped mailer's lid was just opened.
        forward = tracked & ~mailer_flipped
        for j in np.flatnonzero(forward):
            py = box_infos[j]["box"][1]
            targets[j] = 0.035 if py < -0.01 else py
        tracked = mailer_flipped | _slide_y_closed(drv, sen, box_infos, forward, targets)
        front_mask = tracked & ~mailer_flipped
        for j in np.flatnonzero(front_mask):
            info = box_infos[j]
            if info["shell"] == "mailer" and 0.5 * info["box"][3] + info["seam_offset"] < 0.025:
                front_mask[j] = False
        _open_outer_flap_edge(drv, box_infos, front_mask, flap_side=-1)

        # B3. Confirm access again before each side in case the lid fell back.
        for sgn_u in (1, -1):
            sen.sync(drv.sim.cur_bodies)
            accessible = np.zeros(drv.N, dtype=bool)
            for j in np.flatnonzero(tracked):
                obs = sen.observe_worktable_carton(j, known_box=box_infos[j]["box"])
                accessible[j] = obs is not None and obs["fill"] < 0.72
            if accessible.any():
                _open_inner_flap(drv, box_infos, accessible, sgn_u)
        act[is_flap] = tracked[is_flap]

    # Verify opened via overhead RGB-D
    sen.sync(drv.sim.cur_bodies)
    opened = np.zeros(drv.N, dtype=bool)
    for j in np.flatnonzero(act):
        info = sen.observe_worktable_carton(j, known_box=box_infos[j]["box"])
        if info is not None and (info["is_open"] or info["fill"] < 0.35):
            opened[j] = True
    return opened


def _close_hinged_flap(drv, box_infos, active_mask, inner, sgn_local):
    """Approach outside the free tip, scoop underneath, then fold over the hinge."""
    act = np.asarray(active_mask, dtype=bool).copy()
    half = np.zeros(drv.N)
    depth = np.zeros(drv.N)
    top = np.zeros(drv.N)
    arm_for = np.zeros(drv.N, dtype=int)
    for j in np.flatnonzero(act):
        px, py, l, w, h_top, yaw = box_infos[j]["box"]
        if abs(px) > 0.22 or abs(py) > 0.26:
            act[j] = False
            continue
        off = box_infos[j]["seam_offset"]
        half[j] = 0.5 * (l if inner else w)
        depth[j] = min(l, w) * 0.44 if inner else max(0.04, 0.5 * w - sgn_local * off)
        top[j] = h_top
        arm_for[j] = _world_arm(yaw, inner, sgn_local)
    lanes = np.flatnonzero(act)
    if not lanes.size:
        return

    # move_to can back up 6 mm in any direction and adds 2 mm of vertical
    # clearance on contact. Keep the resulting retreat inside the bounds too.
    retreat = 0.006
    lower = np.array([-0.56 + retreat, -0.26 + retreat, 0.038])
    upper = np.array([0.56 - retreat, 0.44 - retreat, 0.535 - retreat - 0.002])

    def pose_at(offset, z):
        p = drv.pose.copy()
        for j in lanes:
            px, py, _, _, _, yaw = box_infos[j]["box"]
            dist = sgn_local * (half[j] + offset[j])
            dx, dy = _rot2d(dist, 0.0, yaw) if inner else _rot2d(0.0, dist, yaw)
            arm = arm_for[j]
            xyz = np.clip([px + dx, py + dy, z[j]], lower, upper)
            p[j, arm] = [*xyz, yaw + np.pi / 2 if inner else yaw,
                         0.060 if inner else 0.068, 0.0, 0.0]
            p[j, 1 - arm] = REST_V2[1 - arm]
        return p

    # Keep a tripped lane out of all remaining inward moves for this flap.
    moving = act.copy()

    def guarded_move(offset, z, steps, wrist):
        hit, _ = drv.move_to(pose_at(offset, z), steps=steps, active=moving,
                             guard_wrist=wrist, guard_link=9.0, guard_arms=[0, 1], retreat_mm=retreat)
        moving[hit] = False

    outside = depth + 0.065
    z_under = np.maximum(0.040, top + 0.018)
    drv.move_to(pose_at(outside, top + 0.15), steps=10, active=act)
    guarded_move(outside, z_under, 9, 20.0)
    guarded_move(depth + 0.045, z_under, 3, 20.0)
    start = np.full(drv.N, 0.018)
    guarded_move(start, top + 0.045, 12, 20.0)

    # Ease up to the crest and down onto the lid, with zero vertical speed at the crest.
    end = -np.minimum(0.65 * depth, 0.11)
    for theta in np.linspace(0.0, np.pi, 17)[1:]:
        if not moving.any():
            break
        offset = start + (end - start) * (0.5 - 0.5 * np.cos(theta))
        drop = 0.025 if theta <= np.pi / 2 else 0.048
        z = top + 0.070 - drop * np.cos(theta) ** 2
        guarded_move(offset, z, 1, 22.0)
    drv.park_arms((0, 1), steps=10, active=act, lift_first=True)


def close_carton_all_styles(drv, sen, box_infos, active):
    """Close ALL opened carton styles (inner flaps first, then outer flaps; or replace lift-lid)."""
    act = np.array([
        active[j] and box_infos[j] is not None and box_infos[j]["shell"] != "open return"
        for j in range(drv.N)
    ], dtype=bool)
    if not act.any():
        return np.ones(drv.N, dtype=bool)

    # A. Lift-lid replacement from staging pad
    is_lift = np.array([act[j] and box_infos[j]["shell"] == "lift lid" for j in range(drv.N)], dtype=bool)
    if is_lift.any():
        sen.sync(drv.sim.cur_bodies)
        stg_obs = [sen.observe_staging_pad(j) if is_lift[j] else None for j in range(drv.N)]
        has_lid = np.array([is_lift[j] and stg_obs[j] is not None for j in range(drv.N)], dtype=bool)
        if has_lid.any():
            cxy = np.zeros((drv.N, 2))
            y0 = np.zeros(drv.N)
            p = drv.pose.copy()
            for j in np.flatnonzero(has_lid):
                sx, sy, sl, sw, sh, syaw = stg_obs[j]
                cxy[j] = [sx, sy]
                y0[j] = syaw
                cs, sn = np.cos(syaw), np.sin(syaw)
                for a, sgn in enumerate((-1.0, 1.0)):
                    p[j, a] = [sx + sgn * (0.5 * sl + 0.032) * cs, sy + sgn * (0.5 * sl + 0.032) * sn, 0.25, syaw, 0.020, 0.0, 0.0]
            drv.move_to(p, steps=10, active=has_lid)
            for j in np.flatnonzero(has_lid):
                p[j, 0, 2] = 0.020
                p[j, 1, 2] = 0.020
            drv.move_to(p, steps=8, active=has_lid)
            sep, _, _ = drv.force_clamp_dual(cxy, y0, target_force=11.0, sep_min=0.10, step_sep=0.003, max_steps=18, active=has_lid)
            z_hi = np.array([max(0.36, (box_infos[j]["box"][4] if has_lid[j] else 0.15) + 0.15) for j in range(drv.N)])
            for s in range(1, 12):
                sep, _ = drv.dual_arc_step(cxy, 0.020 + (s / 11.0) * (z_hi - 0.020), y0, sep, hold_force=11.0, active=has_lid)
            dst_xy = np.array([[box_infos[j]["box"][0], box_infos[j]["box"][1]] if has_lid[j] else [0, 0] for j in range(drv.N)])
            dst_yaw = np.array([box_infos[j]["box"][5] if has_lid[j] else 0.0 for j in range(drv.N)])
            for s in range(1, 15):
                alpha = 0.5 * (1.0 - np.cos(np.pi * s / 14.0))
                xy = cxy + alpha * (dst_xy - cxy)
                ang = y0 + alpha * np.angle(np.exp(1j * (dst_yaw - y0)))
                sep, _ = drv.dual_arc_step(xy, z_hi, ang, sep, hold_force=11.0, active=has_lid)
            z_dst = np.array([(box_infos[j]["box"][4] - 0.004) if has_lid[j] else 0.15 for j in range(drv.N)])
            for s in range(1, 13):
                sep, _ = drv.dual_arc_step(dst_xy, z_hi + (s / 12.0) * (z_dst - z_hi), dst_yaw, sep, hold_force=10.0, active=has_lid)
            p = drv.pose.copy()
            for j in np.flatnonzero(has_lid):
                cs, sn = np.cos(dst_yaw[j]), np.sin(dst_yaw[j])
                p[j, 0, 0] -= 0.040 * cs; p[j, 0, 1] -= 0.040 * sn
                p[j, 1, 0] += 0.040 * cs; p[j, 1, 1] += 0.040 * sn
            drv.move_to(p, steps=6, active=has_lid)
            drv.park_arms(arms=(0, 1), steps=10, active=has_lid, lift_first=True)

    # Close in local order. A half-turn swaps the working arms, not the hinges.
    is_flap = act & ~is_lift
    if is_flap.any():
        for inner, side in ((True, -1), (True, 1), (False, 1), (False, -1)):
            _close_hinged_flap(drv, box_infos, is_flap, inner, side)

    drv.settle(6)
    sen.sync(drv.sim.cur_bodies)
    closed = np.ones(drv.N, dtype=bool)
    for j in np.flatnonzero(act):
        info = sen.observe_worktable_carton(j)
        closed[j] = bool(info is not None and info["fill"] > 0.78 and not info.get("has_splayed", False))
    return closed


def dispatch_to_outfeed(drv, sen, box_infos, signs, labels, active):
    """Universal outfeed dispatch onto widened 480mm Done (+1) or Review (-1) belt.
    1. Auto-pivots 90 deg if carton Y-width > 0.43 m so narrow axis aligns with the 480mm belt.
    2. Coordinated force-guarded push onto outbound belt (x -> sign * 0.66 m, y -> OUT_ORIGIN).
    3. Closed-loop outbound belt run until trailing edge clears |x| - rx > 0.92 m, plus exit QR verification.
    """
    act = np.array([active[j] and box_infos[j] is not None for j in range(drv.N)], dtype=bool)
    cleared = np.zeros(drv.N, dtype=bool)
    exit_codes = [""] * drv.N
    if not act.any():
        return cleared, exit_codes

    # 1. Auto-pivot any carton wider than 430 mm in Y so its narrow axis (<= 402 mm) aligns along Y!
    need_rot = np.array([
        act[j] and (box_infos[j]["box"][3] > 0.430 and box_infos[j]["box"][2] < box_infos[j]["box"][3])
        for j in range(drv.N)
    ], dtype=bool)
    if need_rot.any():
        rot_infos = pivot_90_closed_loop(drv, sen, box_infos, need_rot, direction=-1.0)
        for j in np.flatnonzero(need_rot):
            if rot_infos[j] is not None:
                box_infos[j] = rot_infos[j]

    # 2. Align Y gently to OUT_ORIGIN (-0.005) if offset > 36 mm
    need_y_align = np.array([
        act[j] and box_infos[j] is not None and abs(box_infos[j]["box"][1] - OUT_ORIGIN) > 0.036
        for j in range(drv.N)
    ], dtype=bool)
    if need_y_align.any():
        al = center_and_square_carton(drv, sen, need_y_align, target_xy=(0.0, OUT_ORIGIN), iters=1)
        for j in np.flatnonzero(need_y_align):
            if al[j] is not None:
                box_infos[j] = al[j]

    # Save the full observed dimensions before the belt camera can crop the rear wall.
    wx_full = np.zeros(drv.N, dtype=float)
    h_full = np.zeros(drv.N, dtype=float)
    for j in np.flatnonzero(act):
        _, _, l, w, h, yaw = box_infos[j]["box"]
        wx_full[j] = abs(l * np.cos(yaw)) + abs(w * np.sin(yaw))
        h_full[j] = h

    # 3. Push from the table, then let the near-belt arm finish if needed.
    for push_stage in range(3):
        sen.sync(drv.sim.cur_bodies)
        do_p = np.zeros(drv.N, dtype=bool)
        cur_box = [None] * drv.N
        wx_obs = np.zeros(drv.N)
        front_s = np.zeros(drv.N)
        for j in np.flatnonzero(act):
            s = int(signs[j])
            # The belt camera crops the trailing edge of cartons still on the table.
            if push_stage > 0:
                cur_box[j] = sen.observe_outfeed(j, s, x_hint=0.52)
                if cur_box[j] is None:
                    cur_box[j] = sen.observe_outfeed(j, s, x_hint=0.72)
            if cur_box[j] is None:
                info = sen.observe_worktable_carton(j)
                if info is None:
                    continue  # Never push from a stale pre-dispatch pose.
                cur_box[j] = info["box"]
            px, _, l, w, _, yaw = cur_box[j]
            wx_obs[j] = abs(l * np.cos(yaw)) + abs(w * np.sin(yaw))
            front_s[j] = s * px + 0.5 * wx_obs[j]
            do_p[j] = s * px < 0.46 and front_s[j] < 0.72
        if not do_p.any():
            break

        lanes = np.flatnonzero(do_p)
        p = drv.pose.copy()
        arms = np.zeros(drv.N, dtype=int)
        x_goal = np.zeros(drv.N, dtype=float)
        z_push = np.zeros(drv.N, dtype=float)
        belt_assist = np.zeros((drv.N, 2), dtype=np.float32)
        for j in lanes:
            s = int(signs[j])
            _, py, _, _, h, _ = cur_box[j]
            wx_eff = max(wx_obs[j], wx_full[j])
            back_edge_s = front_s[j] - wx_eff
            x_back = float(np.clip(s * (back_edge_s - 0.065), -0.56, 0.56))
            h_use = max(h, h_full[j])
            z_push[j] = float(np.clip(h_use - 0.018, 0.042, 0.28))
            push_arm = 0 if s > 0 else 1
            help_arm = 1 - push_arm
            use_helper = s * x_back > 0.06
            active_a = help_arm if use_helper else push_arm
            arms[j] = active_a
            # Present the vertical 68 mm rubber face square to the rear wall.
            p[j, active_a] = [x_back, py, max(0.38, h_use + 0.10), np.pi * 0.5, 0.010, 0.0, 0.0]
            p[j, 1 - active_a] = REST_V2[1 - active_a]
            reach = 0.66 if use_helper else 0.44
            goal = 0.72 if use_helper else 0.66
            x_goal[j] = np.clip(s * (goal - 0.5 * wx_eff + 0.015), -reach, reach)
            belt_assist[j, 1 if s > 0 else 0] = 0.32
        drv.move_to(p, steps=10, active=do_p)
        for j in lanes:
            p[j, arms[j], 2] = z_push[j]
        drv.move_to(p, steps=7, active=do_p, guard_wrist=20.0, guard_link=9.0, guard_arms=[0, 1])

        # Integrate from the guarded pose so a held lane never has to catch up.
        x_cur, y_cur = drv.pose[np.arange(drv.N), arms, :2].T
        for _ in range(42):
            nxt = drv.pose.copy()
            telem = drv.last_telem
            for j in lanes:
                s = int(signs[j])
                active_a = arms[j]
                f_w = telem["wrist_peak"][j, active_a]
                f_l = telem["link_peak"][j, active_a]
                if f_w > 50.0 or f_l > 11.5:
                    x_cur[j] -= s * 0.005
                elif f_w < 38.0 and f_l < 10.0:
                    advance = 0.014 if f_w < 24.0 else 0.006
                    x_cur[j] += s * np.clip(s * (x_goal[j] - x_cur[j]), 0.0, advance)
                y_cur[j] += np.clip(OUT_ORIGIN - y_cur[j], -0.006, 0.006)
                nxt[j, active_a, :2] = x_cur[j], y_cur[j]
            drv.step_block(nxt, belt_vel=belt_assist)

        p_ret = drv.pose.copy()
        for j in lanes:
            p_ret[j, arms[j], 0] -= int(signs[j]) * 0.065
            p_ret[j, arms[j], 2] += 0.025
        drv.move_to(p_ret, steps=6, active=do_p)
        drv.park_arms(arms=(0, 1), steps=10, active=do_p, lift_first=True)

        # Let the belt take over before deciding whether another push is needed.
        belt_v = np.zeros((drv.N, 2), dtype=np.float32)
        for j in lanes:
            s = int(signs[j])
            belt_v[j, 1 if s > 0 else 0] = 0.34
        for _ in range(10):
            drv.step_block(belt_vel=belt_v)

    # 4. Run outbound belt closed-loop until parcel trailing edge clears |x| - rx > 0.92 m
    running = act.copy()
    x_track = np.full(drv.N, 0.66, dtype=float)
    for k in range(30):
        sen.sync(drv.sim.cur_bodies)
        belt_v = np.zeros((drv.N, 2), dtype=np.float32)
        for j in np.flatnonzero(running):
            s = int(signs[j])
            ob = sen.observe_outfeed(j, s, x_hint=x_track[j])
            if ob is None:
                # Check further down the belt
                ob = sen.observe_outfeed(j, s, x_hint=x_track[j] + 0.35)
            if ob is not None:
                px, py, l, w, h, yaw = ob
                x_track[j] = abs(px)
                rx = 0.5 * (abs(l * np.cos(yaw)) + abs(w * np.sin(yaw)))
                if abs(px) - rx > 0.92:
                    running[j] = False
                    cleared[j] = True
                    continue
            belt_v[j, 1 if s > 0 else 0] = 0.34
        if not np.any(belt_v > 0):
            break
        for _ in range(3):
            drv.step_block(belt_vel=belt_v)
    drv.settle(4)

    # 5. Final exit barcode & clearance verification
    sen.sync(drv.sim.cur_bodies)
    for j in np.flatnonzero(act):
        s = int(signs[j])
        ob = sen.observe_outfeed(j, s, x_hint=x_track[j])
        if ob is not None:
            rx = 0.5 * (abs(ob[2] * np.cos(ob[5])) + abs(ob[3] * np.sin(ob[5])))
            if abs(ob[0]) - rx > 0.88:
                cleared[j] = True
                code, _, _ = sen.scan_qr(j, ob, cx=ob[0])
                exit_codes[j] = code
    return cleared, exit_codes
