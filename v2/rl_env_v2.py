"""V2 GPU-Batched Closed-Loop Manipulation Environment & Shared Policy Executor.

Works seamlessly with BOTH:
  - OpenCartonSim (N=48..64 parallel worlds on RTX 5090 for fast Actor-Critic PPO training)
  - LaneSim (N=20 full 6-parcel continuous workcell for deployed end-to-end inference)

Strict zero-cheating invariant:
  - build_candidate_features(...) and execute_manipulation_policy(...) consume ONLY
    SceneSensor RGB-D observations and CompliantDriver 20 Hz force/encoder telemetry.
  - Ground-truth body poses are touched ONLY in score_open_carton_episode(...) during
    RL training / offline benchmarking to compute exact physical rewards & pass rates.
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from env_config import REST_V2, STAGE_XY
from rl_policy_v2 import VEC_DIM, FORCE_DIM, N_MODES

_DUAL_YAW_LIMIT = np.deg2rad(89.5)


def _quat_yaw(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_upright(q):
    # z-component of body local +Z axis in world frame: 1 - 2*(qx^2 + qy^2)
    return 1.0 - 2.0 * (q[..., 0] ** 2 + q[..., 1] ** 2)


def _norm_arm_angle(ang):
    """Canonicalize dual-arm grasp axis angle to (-pi/2, +pi/2] so +axis always points toward +X (Arm 1)."""
    a = float(np.angle(np.exp(1j * ang)))
    if a > np.pi * 0.5:
        a -= np.pi
    elif a <= -np.pi * 0.5:
        a += np.pi
    return a


def _wall_clear_along(wx, wy, span, ang, box_obs):
    """Free space beyond the negative and positive item ends in the measured carton."""
    px, py, lb, wb, _, yaw = box_obs
    cs, sn = np.cos(yaw), np.sin(yaw)
    u = (wx - px) * cs + (wy - py) * sn
    v = -(wx - px) * sn + (wy - py) * cs
    du, dv = np.cos(ang - yaw), np.sin(ang - yaw)
    hu, hv = lb * 0.5 - 0.015, wb * 0.5 - 0.015

    def clearance(sgn):
        tu = (hu - np.sign(sgn * du) * u) / abs(du) if abs(du) > 1e-9 else np.inf
        tv = (hv - np.sign(sgn * dv) * v) / abs(dv) if abs(dv) > 1e-9 else np.inf
        return max(0.0, min(tu, tv) - 0.5 * span)

    return clearance(-1.0), clearance(1.0)


def build_candidate_features(cand, box_obs, task_id=0):
    """Build strictly sensor-only (hmap[3,32,32], vec[VEC_DIM], mode_mask[N_MODES]) for a segmented candidate.
    task_id: 0 = examine (lift+turn+return), 1 = unpack (lift->staging), 2 = refill (staging->carton)
    """
    wx, wy, lo, wo, z_top, wyaw = cand["pose"]
    cu, cv_, _, _, _, yo = cand["local"]
    _, _, lb, wb, hb, _ = box_obs
    wc = cand["wall_clear"]  # [+u, -u, +v, -v]
    col = cand["color"]

    # Physically valid grasp modes from Big YAM 96 mm max jaw opening & clearances
    valid_sv = (wo <= 0.090)
    valid_su = (lo <= 0.090)
    valid_rim = bool(cand["is_hollow"]) or (min(lo, wo) > 0.082 and z_top > 0.032 and cand["solidity"] < 0.80)
    # Clip the commanded angle in the executor so exact Y remains selectable.
    valid_du = (lo >= 0.055)
    valid_dv = (wo >= 0.055)
    mask = np.array([valid_sv, valid_su, valid_rim, valid_du, valid_dv], dtype=bool)

    vec = np.array([
        lo, wo, z_top,
        float(np.clip(lo / max(wo, 0.015), 0.1, 10.0)) / 5.0,
        cand["solidity"],
        1.0 if cand["is_hollow"] else 0.0,
        cu / max(lb, 0.10),
        cv_ / max(wb, 0.10),
        lb, wb, hb,
        wc[0], wc[1], wc[2], wc[3],
        min(wc[0], wc[1]),
        min(wc[2], wc[3]),
        np.sin(wyaw), np.cos(wyaw), wyaw / np.pi,
        col[0], col[1], col[2],
        cand["below_mid"], cand["below_floor"],
        float(task_id) * 0.5,
        1.0 if valid_sv else 0.0,
        1.0 if valid_su else 0.0,
        1.0 if valid_rim else 0.0,
        float(mask[3]),
        float(mask[4]),
        wx, wy,
        float(np.clip(z_top / max(hb, 0.05), 0.0, 2.0)),
    ], dtype=np.float32)
    assert vec.shape == (VEC_DIM,), vec.shape
    return cand["hmap"].astype(np.float32), vec, mask


def heuristic_grasp_prior(cand, box_obs, task_id=0):
    """Clean, collision-aware 3D depth heuristic used ONLY to generate initial BC warm-start rollouts
    (only trajectories that physically PASS real 240Hz Newton Steel are kept as BC demonstrations!).
    Returns (mode_idx, phys_cont[8]).
    """
    wx, wy, lo, wo, z_top, wyaw = cand["pose"]
    wc = cand["wall_clear"]  # [+u, -u, +v, -v]
    _, _, mask = build_candidate_features(cand, box_obs, task_id)

    # Prefer single-arm parallel pinch when narrow enough and clear, rim pinch for hollow, else dual-arm along clearest axis
    min_u = min(wc[0], wc[1])
    min_v = min(wc[2], wc[3])
    if mask[0] and (not mask[1] or wo <= lo) and min_v >= 0.004:
        mode = 0
    elif mask[1] and min_u >= 0.004:
        mode = 1
    elif cand["is_hollow"] and mask[2] and max(wc) >= 0.010:
        mode = 2
    elif mask[3] or mask[4]:
        # The local obstacle probes saturate at 45 mm. Measure distant walls separately.
        def axis_score(span, ang, min_obs_clear):
            c0, c1 = _wall_clear_along(wx, wy, span, ang, box_obs)
            return min(min(c0, c1), 0.14) + 0.5 * min_obs_clear - (0.025 if span > 0.34 else 0.0)

        score_u = axis_score(lo, wyaw, min_u)
        score_v = axis_score(wo, wyaw + np.pi * 0.5, min_v)
        mode = 3 if (mask[3] and (not mask[4] or score_u >= score_v)) else 4
    else:
        # Neither dual axis is valid. Stay within the single-arm mask even in tight packing.
        mode = 0 if mask[0] and (not mask[1] or min_v >= min_u) else 1

    z_frac = 0.48
    f_clamp = 15.0 if mode <= 2 else 17.0
    jaw_pad = 0.018 if mode <= 2 else 0.012
    lift_extra = 0.025 if task_id == 0 else 0.045
    phys = np.array([0.0, 0.0, z_frac, 0.0, f_clamp, jaw_pad, lift_extra, 0.0], dtype=np.float32)
    return mode, phys


def execute_manipulation_batch(
    drv,
    cands,
    box_obs_list,
    active,
    policy=None,
    device="cpu",
    task_id=0,
    deterministic=True,
    override_stage0=None,
    dst_poses=None,
    capture_cb=None,
):
    """Execute 2-stage closed-loop manipulation in parallel across all active worlds.
    Supports:
      - task_id=0 (examine): pickup -> tactile adapt -> lift -> +25.2 deg -> -25.2 deg -> return -> release
      - task_id=1 (unpack):  pickup -> tactile adapt -> lift (+220mm) -> carry to STAGE_XY -> place -> release
      - task_id=2 (refill):  pickup from staging -> tactile adapt -> lift (+220mm) -> carry to dst_poses -> place -> release

    capture_cb (optional): callable(phase_name, active_mask) invoked at 'forward', 'reverse', 'rest' for inspection photos!
    Returns rollout dict (for PPO training and/or diagnostics).
    """
    N = drv.N
    act = np.array([active[j] and cands[j] is not None and box_obs_list[j] is not None for j in range(N)], dtype=bool)
    if not act.any():
        return dict(active=act)

    # --- 1. Build Stage-0 Sensor Observations ---
    hmaps = np.zeros((N, 3, 32, 32), dtype=np.float32)
    vecs = np.zeros((N, VEC_DIM), dtype=np.float32)
    masks = np.zeros((N, N_MODES), dtype=bool)
    masks[:, 3] = True
    for j in np.flatnonzero(act):
        hm, vc, mk = build_candidate_features(cands[j], box_obs_list[j], task_id=task_id)
        hmaps[j] = hm
        vecs[j] = vc
        masks[j] = mk

    # --- 2. Query Stage-0 Policy (or BC override) ---
    if override_stage0 is not None:
        modes, phys_c = override_stage0
        modes = np.asarray(modes, dtype=np.int64)
        phys_c = np.asarray(phys_c, dtype=np.float32)
        raw_c = np.zeros_like(phys_c)
        logp0 = np.zeros(N, dtype=np.float32)
        val0 = np.zeros(N, dtype=np.float32)
        h_feat = None
    else:
        with torch.no_grad():
            t_hm = torch.from_numpy(hmaps).to(device)
            t_vc = torch.from_numpy(vecs).to(device)
            t_mk = torch.from_numpy(masks).to(device)
            out0 = policy.act_stage0(t_hm, t_vc, mode_mask=t_mk, deterministic=deterministic)
            modes = out0["mode"].cpu().numpy()
            raw_c = out0["raw_c"].cpu().numpy()
            phys_c = out0["phys_c"].cpu().numpy()
            logp0 = out0["logp"].cpu().numpy()
            val0 = out0["value"].cpu().numpy()
            h_feat = out0["h"]

    # --- 3. Compute Object-Frame Grasp Geometry (strictly from sensor cand + policy params) ---
    # Per-world grasp plan
    is_single = act & (modes <= 2)
    is_dual = act & (modes >= 3)
    pitch_d = np.zeros(N, dtype=float)
    bank_perp = np.zeros(N, dtype=float)
    z_top_arr = np.zeros(N, dtype=float)
    cover_heights = np.zeros(N, dtype=float)
    arm_sel = np.zeros(N, dtype=np.int64)      # which arm executes single-arm grasp (0 or 1)
    cxy = np.zeros((N, 2), dtype=float)        # grasp center XY
    g_yaw = np.zeros(N, dtype=float)           # grasp axis yaw
    z_grip = np.zeros(N, dtype=float)          # grasp height Z
    z_pre = np.zeros(N, dtype=float)
    zh_app = np.zeros(N, dtype=float)
    z_hi = np.zeros(N, dtype=float)            # travel/inspection height Z
    f_clamp = np.zeros(N, dtype=float)
    span_init = np.zeros(N, dtype=float)

    for j in np.flatnonzero(act):
        wx, wy, lo, wo, z_top, wyaw = cands[j]["pose"]
        hb = box_obs_list[j][4]
        du, dv, z_frac, dyaw, fc, jaw_pad, lift_extra, _ = phys_c[j]
        cs, sn = np.cos(wyaw), np.sin(wyaw)
        gx = wx + du * cs - dv * sn
        gy = wy + du * sn + dv * cs
        m = int(modes[j])
        z_top_arr[j] = z_top
        floor_z = 0.009 if task_id != 2 else 0.003
        h_obj = max(0.012, z_top - floor_z)
        if task_id == 1:
            h_cov = max(0.014, min(z_top - 0.009, z_top - cands[j]["below_mid"] + 0.008))
            cover_heights[j] = h_cov
        if is_single[j]:
            if task_id == 1 and m in (0, 1):
                z_tip_tgt = np.clip(z_top - min(0.50 * h_cov, 0.014) + (z_frac - 0.50) * 0.016,
                                    0.012, max(0.016, z_top - 0.003))
            else:
                z_tip_tgt = np.clip(floor_z + z_frac * h_obj, floor_z + 0.003, max(floor_z + 0.010, z_top - 0.003))
            z_grip[j] = np.clip(z_tip_tgt + 0.017, 0.028 if task_id != 2 else 0.022, 0.36)
        elif task_id == 1:
            z_grip[j] = np.clip(z_top - min(0.35 * h_cov, 0.007) + (z_frac - 0.50) * 0.020,
                                0.024, max(0.026, z_top - 0.002))
        else:
            z_grip[j] = np.clip(z_top - min(0.40 * h_obj, 0.014) + (z_frac - 0.50) * 0.025,
                                0.024 if task_id != 2 else 0.018, max(0.026, z_top - 0.004))

        f_clamp[j] = float(fc)
        if task_id == 0:
            z_hi[j] = np.clip(max(0.285, hb + 0.110, z_top + 0.145) + lift_extra, 0.285, 0.495)
        else:
            z_hi[j] = float(np.clip(max(0.320, hb + 0.175, z_top + 0.225) + lift_extra, 0.310, 0.515))

        zh_app[j] = max(0.38, hb + 0.14, z_hi[j] + 0.04)
        z_pre[j] = min(zh_app[j], max(z_grip[j] + 0.048, z_top + 0.045))
        wc = cands[j]["wall_clear"]
        clear_axis = min(wc[0], wc[1]) if m in (1, 3) else min(wc[2], wc[3])
        if m in (0, 1):
            # Single-arm parallel jaw pinch across V (m=0) or U (m=1)
            arm_sel[j] = 0 if gx <= 0.0 else 1
            cxy[j] = [gx, gy]
            g_yaw[j] = float(np.angle(np.exp(1j * (wyaw + (np.pi * 0.5 if m == 1 else 0.0) + dyaw))))
            dim_jaw = wo if m == 0 else lo
            span_init[j] = np.clip(dim_jaw + min(jaw_pad, max(0.008, clear_axis - 0.005)), 0.022, 0.094)
        elif m == 2:
            # Hollow rim pinch: pick edge with largest wall_clear
            side = int(np.argmax(wc))
            if side in (0, 1):
                sgn = 1.0 if side == 0 else -1.0
                ru, rv = sgn * max(0.012, 0.5 * lo - 0.008), 0.0
                g_yaw[j] = float(np.angle(np.exp(1j * (wyaw + np.pi * 0.5 + dyaw))))
            else:
                sgn = 1.0 if side == 2 else -1.0
                ru, rv = 0.0, sgn * max(0.012, 0.5 * wo - 0.008)
                g_yaw[j] = float(np.angle(np.exp(1j * (wyaw + dyaw))))
            rx = gx + ru * cs - rv * sn
            ry = gy + ru * sn + rv * cs
            arm_sel[j] = 0 if rx <= 0.0 else 1
            cxy[j] = [rx, ry]
            span_init[j] = float(np.clip(0.050 + jaw_pad, 0.042, 0.090))
        else:
            # Dual-arm opposing friction pinch along U (m=3) or V (m=4)
            cxy[j] = [gx, gy]
            axis = _norm_arm_angle(wyaw + (np.pi * 0.5 if m == 4 else 0.0))
            g_yaw[j] = np.clip(axis + dyaw, -_DUAL_YAW_LIMIT, _DUAL_YAW_LIMIT)
            dim_span = lo if m == 3 else wo
            # A refill starts on the staging pad, outside the destination carton.
            min_c = (min(_wall_clear_along(gx, gy, dim_span, g_yaw[j], box_obs_list[j]))
                     if task_id != 2 else clear_axis)
            base_pitch = 0.15 if (hb > z_top + 0.040 and min_c < 0.055) else 0.21
            pitch_d[j] = np.clip(base_pitch + phys_c[j, 7] * 0.5, 0.08, 0.28)
            bank_perp[j] = np.clip((0.145 - dim_span) * 3.0, 0.0, 0.22)
            pad_safe = np.clip(min(jaw_pad, max(0.004, min_c - 0.010)), 0.004, 0.016)
            span_init[j] = np.clip(dim_span + 2.0 * (0.010 + pad_safe), 0.075, 0.56)

    def _set_dual_pose(pose, j, xy, z, yaw, separation):
        # Keep the 40 mm paddle faces opposed along the rotating grasp axis.
        cs, sn = np.cos(yaw), np.sin(yaw)
        fyaw = float(np.angle(np.exp(1j * (yaw + np.pi * 0.5))))
        for a, sgn in ((0, -1.0), (1, 1.0)):
            tx = xy[0] + sgn * 0.5 * separation * cs
            ty = xy[1] + sgn * 0.5 * separation * sn
            pose[j, a] = [tx, ty, z, fyaw, 0.004, sgn * pitch_d[j], sgn * bank_perp[j]]

    # --- 4a. Approach over the carton and splayed flaps ---
    if is_dual.any():
        # Complete the wrist rotation at the starting XY before moving inward.
        ready = drv.pose.copy()
        ready[is_dual, :2, 3] = np.angle(np.exp(1j * (g_yaw[is_dual, None] + np.pi * 0.5)))
        ready[is_dual, :2, 4] = 0.004
        for a, sgn in ((0, -1.0), (1, 1.0)):
            ready[is_dual, a, 5] = sgn * pitch_d[is_dual]
            ready[is_dual, a, 6] = sgn * bank_perp[is_dual]
        drv.move_to(ready, steps=5, active=is_dual)

    p = drv.pose.copy()
    for j in np.flatnonzero(is_single):
        a = int(arm_sel[j])
        other = 1 - a
        p[j, a] = [cxy[j, 0], cxy[j, 1], zh_app[j], g_yaw[j], span_init[j], 0.0, 0.0]
        p[j, other] = REST_V2[other]
    for j in np.flatnonzero(is_dual):
        _set_dual_pose(p, j, cxy[j], zh_app[j], g_yaw[j], span_init[j])
    drv.move_to(p, steps=10, active=act)

    # Latch link contact through the retreat and any other lanes' clamp steps.
    link_stop = np.zeros(N, dtype=bool)

    def _check_links(telem):
        link_stop[is_dual & (telem["link_peak"][:, :2].max(axis=1) >= 11.0)] = True

    def _descend_step(z_target, moving, guard_wrist, guard_link):
        target = drv.pose.copy()
        target[moving, arm_sel[moving], 2] = z_target[moving]
        target[moving & is_dual, 1, 2] = z_target[moving & is_dual]
        hit, telem = drv.move_to(target, steps=1, active=moving, guard_wrist=guard_wrist,
                                 guard_link=guard_link, guard_arms=[0, 1], retreat_mm=0.006)
        _check_links(telem)
        # On a final-tick trip move_to has no next tick to apply its retreat.
        # Yield only if the working arm is still at the contact target.
        retreat = hit & np.isclose(drv.pose[np.arange(N), arm_sel, 2], z_target, rtol=0.0, atol=1e-8)
        if retreat.any():
            back = drv.pose.copy()
            back[retreat, arm_sel[retreat], 2] += 0.006
            back[retreat & is_dual, 1, 2] += 0.006
            _check_links(drv.step_block(back))
        return hit

    # Use linear, single-tick targets so the driver's cosine easing cannot exceed
    # either descent speed limit. A guard trip stops that world for both stages.
    tripped = np.zeros(N, dtype=bool)

    def _descend(z_start, z_end, steps, guard_wrist, guard_link):
        for s in range(1, steps + 1):
            moving = act & ~tripped
            if not moving.any():
                break
            zt = z_start + (s / steps) * (z_end - z_start)
            hit = _descend_step(zt, moving, guard_wrist, guard_link)
            tripped[hit] = True

    # 4b. Stop above the observed surface.
    max_dz_pre = np.max(zh_app - z_pre, where=act, initial=0.0)
    n_pre = max(10, int(np.ceil(max_dz_pre / 0.022)))
    _descend(zh_app, z_pre, n_pre, guard_wrist=28.0, guard_link=11.0)

    # 4c. Slow final approach to the grip height.
    max_dz = np.max(z_pre - z_grip, where=act & ~tripped, initial=0.0)
    n_fin = max(8, int(np.ceil(max_dz / 0.0055)))
    _descend(z_pre, z_grip, n_fin, guard_wrist=24.0, guard_link=11.0)
    z_grip[tripped] = drv.pose[tripped, arm_sel[tripped], 2]
    air_abort = is_dual & (z_grip > z_top_arr + 0.045)
    # Retain aborted attempts in the PPO batch, but only park those arms.
    dual_motion = is_dual & ~air_abort
    moving_act = act & ~air_abort

    # --- 5. Real-Time Force-Regulated Tactile Clamp ---
    # Single-arm clamp (arm 0 and arm 1 batches)
    for a_idx in (0, 1):
        sub = is_single & (arm_sel == a_idx)
        if sub.any():
            # Per-world target force clamp
            gap = drv.pose[:, a_idx, 4].copy()
            done_c = np.zeros(N, dtype=bool)
            for _ in range(32):
                go = sub & (~done_c)
                if not go.any():
                    break
                gap[go] = np.maximum(0.002, gap[go] - 0.0022)
                nxt = drv.pose.copy()
                nxt[go, a_idx, 4] = gap[go]
                telem = drv.step_block(nxt)
                _check_links(telem)
                wf = np.maximum(telem["wrist_peak"][:, a_idx], telem.get("finger_peak", telem["wrist_peak"])[:, a_idx])
                done_c |= go & ((wf >= f_clamp) | (gap <= 0.0025) |
                                (telem["link_peak"][:, a_idx] >= 11.0))
            # Hold 2 blocks to stabilize grip
            for _ in range(2):
                _check_links(drv.step_block(drv.pose))

    # Dual-arm clamp along object-frame axis g_yaw
    sep = span_init.copy()
    sep_min = 0.055
    if dual_motion.any():
        def _clamp_step(target):
            telem = drv.step_block(target)
            _check_links(telem)
            return telem["wrist_peak"]

        done_d = link_stop.copy()
        step_sep = 0.0018
        for _ in range(26):
            go = dual_motion & ~done_d
            if not go.any():
                break
            sep[go] = np.maximum(sep_min, sep[go] - step_sep)
            nxt = drv.pose.copy()
            for j in np.flatnonzero(go):
                _set_dual_pose(nxt, j, cxy[j], z_grip[j], g_yaw[j], sep[j])
            wrist = _clamp_step(nxt)
            f0, f1 = wrist[:, 0], wrist[:, 1]
            f_min = np.minimum(f0, f1)
            f_max = np.maximum(f0, f1)
            done_d |= go & (link_stop | (f_min >= f_clamp * 0.90) | (f_max >= f_clamp * 1.55) | (sep <= sep_min))
        # A link can also make contact while the grip settles.
        for _ in range(2):
            _clamp_step(drv.pose)
        # Apply preload at grip height before the probe starts moving vertically.
        tighten = dual_motion & ~link_stop & (sep > sep_min)
        if tighten.any():
            sep[tighten] = np.maximum(sep_min, sep[tighten] - 0.0012)
            nxt = drv.pose.copy()
            for j in np.flatnonzero(tighten):
                _set_dual_pose(nxt, j, cxy[j], z_grip[j], g_yaw[j], sep[j])
            _clamp_step(nxt)

    # --- 6. Tactile Probe Lift (+3.5 cm) & Read Real 3D Wrist Weight/Force Telemetry ---
    z_probe = np.minimum(z_hi, z_grip + 0.035)
    for s in range(1, 6):
        zt = z_grip + (s / 5.0) * (z_probe - z_grip)
        nxt = drv.pose.copy()
        for j in np.flatnonzero(is_single):
            nxt[j, int(arm_sel[j]), 2] = zt[j]
        nxt[dual_motion, :2, 2] = zt[dual_motion, None]
        telem = drv.step_block(nxt)
        _check_links(telem)

    # Build Stage-1 Tactile Force Observation (100% real sensor forces & jaw/sep delta!)
    force_obs = np.zeros((N, FORCE_DIM), dtype=np.float32)
    wf_m = telem["wrist_force"]   # (N, n_arms, 3)
    wf_p = telem["wrist_peak"]    # (N, n_arms)
    lp_p = telem["link_peak"]     # (N, n_arms)
    for j in np.flatnonzero(act):
        f0 = wf_m[j, 0] / 25.0
        f1 = wf_m[j, 1] / 25.0
        force_obs[j] = np.array([
            f0[0], f0[1], f0[2], wf_p[j, 0] / 35.0, lp_p[j, 0] / 15.0,
            f1[0], f1[1], f1[2], wf_p[j, 1] / 35.0, lp_p[j, 1] / 15.0,
            (wf_p[j, 0] - wf_p[j, 1]) / 25.0,
            (wf_m[j, 0, 2] + wf_m[j, 1, 2]) / 25.0,
            (span_init[j] - sep[j]) if is_dual[j] else (span_init[j] - drv.pose[j, int(arm_sel[j]), 4]),
            1.0 if is_dual[j] else 0.0,
        ], dtype=np.float32)

    # --- 7. Query Stage-1 Closed-Loop Tactile Adaptation Head ---
    if override_stage0 is not None or policy is None:
        raw_a = np.zeros((N, 3), dtype=np.float32)
        phys_a = np.zeros((N, 3), dtype=np.float32)
        logp1 = np.zeros(N, dtype=np.float32)
        val1 = np.zeros(N, dtype=np.float32)
    else:
        with torch.no_grad():
            out1 = policy.act_stage1(
                h_feat,
                torch.from_numpy(modes).to(device),
                torch.from_numpy(raw_c).to(device),
                torch.from_numpy(force_obs).to(device),
                deterministic=deterministic,
            )
            raw_a = out1["raw_a"].cpu().numpy()
            phys_a = out1["phys_a"].cpu().numpy()
            logp1 = out1["logp"].cpu().numpy()
            val1 = out1["value"].cpu().numpy()

    df_hold = phys_a[:, 0]
    lift_trim = phys_a[:, 1]
    place_dz = phys_a[:, 2]
    f_hold = np.clip(f_clamp + df_hold, 6.0, 38.0)
    z_hi_adj = (np.clip(z_hi + lift_trim, 0.285, 0.495) if task_id == 0
                else np.clip(z_hi + lift_trim, 0.245, 0.525))

    # Adapt separation once. Sustained payload weight must not feed an opening loop.
    f_max = wf_p[:, :2].max(axis=1)
    trim = dual_motion & ~link_stop & (f_max < 48.0)
    d_sep = np.clip(-0.00022 * df_hold, -0.0028, 0.0025)
    sep[trim] = np.clip(sep[trim] + d_sep[trim], sep_min, 0.56)

    # Rotate the stagger with the clamp axis throughout lift, turn and placement.
    def _dual_step_aligned(xy_t, z_t, ang_t, cur_sep):
        nxt = drv.pose.copy()
        new_sep = cur_sep.copy()
        if drv.last_telem is not None:
            f_max = drv.last_telem["wrist_peak"][:, :2].max(axis=1)
            relieve = dual_motion & (f_max > 58.0)
            new_sep[relieve] = np.minimum(0.56, cur_sep[relieve] + 0.0015)
        for j in np.flatnonzero(dual_motion):
            _set_dual_pose(nxt, j, xy_t[j], z_t[j], ang_t[j], new_sep[j])
        return nxt, new_sep

    # --- 8. Lift to Travel / Inspection Height ---
    for s in range(1, 11):
        alpha = 0.5 * (1.0 - np.cos(np.pi * s / 10.0))
        zt = z_probe + alpha * (z_hi_adj - z_probe)
        nxt, sep = _dual_step_aligned(cxy, zt, g_yaw, sep)
        for j in np.flatnonzero(is_single):
            a = int(arm_sel[j])
            nxt[j, a, 2] = zt[j]
            # Slight single-arm re-tighten if force dropped below hold
            if drv.last_telem is not None and drv.last_telem["wrist_peak"][j, a] < f_hold[j] * 0.6:
                nxt[j, a, 4] = max(0.002, nxt[j, a, 4] - 0.0012)
        drv.step_block(nxt)

    # --- 9. Task Execution ---
    if task_id == 0:
        # EXAMINE: sweep through both inspection views and return to the grasp yaw.
        turn_rad = 0.44
        # 9a. Turn to +25.2 deg
        for s in range(1, 15):
            alpha = 0.5 * (1.0 - np.cos(np.pi * s / 14.0))
            ang = g_yaw + alpha * turn_rad
            nxt, sep = _dual_step_aligned(cxy, z_hi_adj, ang, sep)
            for j in np.flatnonzero(is_single):
                nxt[j, int(arm_sel[j]), 3] = ang[j]
            drv.step_block(nxt)
        drv.settle(2)
        if capture_cb is not None:
            capture_cb("forward", moving_act)

        # 9b. Turn to -25.2 deg
        for s in range(1, 21):
            alpha = 0.5 * (1.0 - np.cos(np.pi * s / 20.0))
            ang = (g_yaw + turn_rad) - alpha * (2.0 * turn_rad)
            nxt, sep = _dual_step_aligned(cxy, z_hi_adj, ang, sep)
            for j in np.flatnonzero(is_single):
                nxt[j, int(arm_sel[j]), 3] = ang[j]
            drv.step_block(nxt)
        drv.settle(2)
        if capture_cb is not None:
            capture_cb("reverse", moving_act)

        # 9c. Return to 0 deg
        for s in range(1, 15):
            alpha = 0.5 * (1.0 - np.cos(np.pi * s / 14.0))
            ang = (g_yaw - turn_rad) + alpha * turn_rad
            nxt, sep = _dual_step_aligned(cxy, z_hi_adj, ang, sep)
            for j in np.flatnonzero(is_single):
                nxt[j, int(arm_sel[j]), 3] = ang[j]
            drv.step_block(nxt)

        # 9d. Smooth tactile descent back to exact original pose
        z_place = np.maximum(0.028, z_grip + place_dz)
        for s in range(1, 14):
            alpha = 0.5 * (1.0 - np.cos(np.pi * s / 13.0))
            zt = z_hi_adj + alpha * (z_place - z_hi_adj)
            nxt, sep = _dual_step_aligned(cxy, zt, g_yaw, sep)
            for j in np.flatnonzero(is_single):
                nxt[j, int(arm_sel[j]), 2] = zt[j]
            drv.step_block(nxt)
        drv.settle(2)

        # 9e. Gentle release before lifting out
        p = drv.pose.copy()
        for j in np.flatnonzero(is_single):
            p[j, int(arm_sel[j]), 4] = min(0.092, span_init[j] + 0.015)
        for j in np.flatnonzero(dual_motion):
            _set_dual_pose(p, j, cxy[j], z_place[j], g_yaw[j], sep[j] + 0.036)
        drv.move_to(p, steps=5, active=act)
        drv.park_arms(arms=(0, 1), steps=10, active=act, lift_first=True)
        drv.settle(4)
        if capture_cb is not None:
            capture_cb("rest", moving_act)

    else:
        # UNPACK (task_id=1 -> STAGE_XY) or REFILL (task_id=2 -> dst_poses)
        dst_xy = np.zeros((N, 2), dtype=float)
        dst_ang = g_yaw.copy()
        dst_z = np.full(N, 0.025, dtype=float)
        for j in np.flatnonzero(moving_act):
            if task_id == 1:
                dst_xy[j] = STAGE_XY
                h_cov = cover_heights[j]
                if is_dual[j]:
                    dst_ang[j] = 0.0
                    dst_z[j] = float(np.clip(0.022 + min(0.55 * h_cov, 0.018), 0.024, 0.055))
                else:
                    dst_z[j] = float(np.clip(0.017 + min(0.55 * h_cov, 0.020), 0.024, 0.055))
            else:
                # dst_poses[j] = (wx, wy, z_grip_orig, yaw_orig)
                dx, dy, dz_orig, dyaw_orig = dst_poses[j]
                dst_xy[j] = [dx, dy]
                dst_z[j] = float(np.clip(dz_orig + place_dz[j], 0.028, 0.36))
                if is_dual[j]:
                    dst_ang[j] = _norm_arm_angle(dyaw_orig)
                else:
                    dst_ang[j] = float(dyaw_orig)

        # Carry across at z_hi_adj
        for s in range(1, 17):
            alpha = 0.5 * (1.0 - np.cos(np.pi * s / 16.0))
            xy_t = cxy + alpha * (dst_xy - cxy)
            dang = np.angle(np.exp(1j * (dst_ang - g_yaw)))
            ang_t = g_yaw + alpha * dang
            nxt, sep = _dual_step_aligned(xy_t, z_hi_adj, ang_t, sep)
            for j in np.flatnonzero(is_single):
                a = int(arm_sel[j])
                nxt[j, a, 0] = xy_t[j, 0]
                nxt[j, a, 1] = xy_t[j, 1]
                nxt[j, a, 3] = ang_t[j]
            drv.step_block(nxt)

        # Lower gently to dst_z
        for s in range(1, 15):
            alpha = 0.5 * (1.0 - np.cos(np.pi * s / 14.0))
            zt = z_hi_adj + alpha * (dst_z - z_hi_adj)
            nxt, sep = _dual_step_aligned(dst_xy, zt, dst_ang, sep)
            for j in np.flatnonzero(is_single):
                nxt[j, int(arm_sel[j]), 2] = zt[j]
            drv.step_block(nxt)
        drv.settle(2)

        # Release & park
        p = drv.pose.copy()
        for j in np.flatnonzero(is_single):
            p[j, int(arm_sel[j]), 4] = min(0.092, span_init[j] + 0.018)
        for j in np.flatnonzero(dual_motion):
            _set_dual_pose(p, j, dst_xy[j], dst_z[j], dst_ang[j], sep[j] + 0.040)
        drv.move_to(p, steps=5, active=act)
        drv.park_arms(arms=(0, 1), steps=10, active=act, lift_first=True)
        drv.settle(4)

    return dict(
        active=act,
        hmaps=hmaps,
        vecs=vecs,
        masks=masks,
        modes=modes,
        raw_c=raw_c,
        phys_c=phys_c,
        logp0=logp0,
        val0=val0,
        force_obs=force_obs,
        raw_a=raw_a,
        phys_a=phys_a,
        logp1=logp1,
        val1=val1,
        z_grip=z_grip,
        g_yaw=g_yaw,
        cxy=cxy,
    )


def score_open_carton_episode(q_trace, r_trace, ix, cs, task_id=0, target_piece_idx=None):
    """Exact physical audit & shaped dense RL reward from 240 Hz OpenCartonSim traces.
    ONLY used during offline training / evaluation (NEVER seen by policy).

    OpenCartonSim joint_q layout per world starting at q0 = ix[j, 0]:
      0..15: Arm 0 & 1 | 16..22: carton base (7) | 23..26: 4 flaps
      27..33: primary item (7) | 34..35: primary sub-links | 36+7*m..42+7*m: extra piece m (7)
    """
    T, N = r_trace.shape[0], r_trace.shape[1]
    rewards = np.zeros(N, dtype=np.float32)
    passed = np.zeros(N, dtype=bool)
    metrics = []

    for j in range(N):
        M = len(cs[j]["pieces"])
        q0 = int(ix[j, 0])
        b_cart = q_trace[:, q0 + 16 : q0 + 23]
        b_main = q_trace[:, q0 + 27 : q0 + 34]
        b_extras = [q_trace[:, q0 + 36 + 7 * m : q0 + 43 + 7 * m] for m in range(M)]

        wf = r_trace[:, j, :6].reshape(T, 2, 3)
        peak_wrist = float(np.linalg.norm(wf, axis=-1).max())
        peak_link = float(r_trace[:, j, 6:8].max())
        safe_force = (peak_wrist <= 75.0) and (peak_link <= 15.0)
        carton_drift = float(np.linalg.norm(b_cart[:, :2] - b_cart[0, :2], axis=-1).max())

        if task_id == 0:
            # EXAMINE main product
            p = b_main
            yaw = np.unwrap(_quat_yaw(p[:, 3:7]))
            yaw = yaw - yaw[0]
            lift_dz = float(p[:, 2].max() - p[0, 2])
            z_max = float(p[:, 2].max())
            # Peak elevated forward & reverse yaw while lifted > 70 mm above rest
            elev = p[:, 2] > (p[0, 2] + 0.070)
            fwd_yaw = float(yaw[elev].max()) if elev.any() else 0.0
            rev_yaw = float(yaw[elev].min()) if elev.any() else 0.0
            ret_xy = float(np.linalg.norm(p[-1, :2] - p[0, :2]))
            ret_3d = float(np.linalg.norm(p[-1, :3] - p[0, :3]))
            ret_z = float(abs(p[-1, 2] - p[0, 2]))
            ret_yaw = float(abs(np.angle(np.exp(1j * yaw[-1]))))
            upright = float(_quat_upright(p[-1, 3:7]))
            quiet = float(np.linalg.norm(p[-1, :3] - p[max(0, T - 31), :3]))

            other_drift = 0.0
            other_lift = 0.0
            for be in b_extras:
                other_drift = max(other_drift, float(np.linalg.norm(be[-1, :3] - be[0, :3])))
                other_lift = max(other_lift, float(be[:, 2].max() - be[0, 2]))

            turned = (lift_dz > 0.095) and (z_max > 0.224) and (0.26 < fwd_yaw < 0.92) and (-0.92 < rev_yaw < -0.26)
            replaced = (ret_3d < 0.022) and (ret_z < 0.010) and (ret_yaw < 0.225) and (upright > 0.95) and (quiet < 0.003)
            clean_others = (other_drift < 0.030) and (other_lift <= 0.050) and (carton_drift < 0.022)
            ok = bool(safe_force and turned and replaced and clean_others)
            passed[j] = ok

            # Smooth shaped dense reward + big sparse completion bonus
            r = 0.0
            r += 1.5 * float(np.clip(lift_dz / 0.11, 0.0, 1.0))
            r += 1.2 * float(np.clip(fwd_yaw / 0.45, 0.0, 1.0))
            r += 1.2 * float(np.clip(-rev_yaw / 0.45, 0.0, 1.0))
            if lift_dz > 0.06:
                r += 1.5 * float(np.exp(-ret_3d / 0.025))
                r += 0.6 * float(np.exp(-ret_yaw / 0.25))
                r += 0.5 * float(np.clip((upright - 0.85) / 0.15, 0.0, 1.0))
            # Safety penalties
            r -= 2.5 * float(max(0.0, (peak_wrist - 65.0) / 25.0))
            r -= 2.5 * float(max(0.0, (peak_link - 12.0) / 10.0))
            r -= 1.5 * float(max(0.0, (carton_drift - 0.018) / 0.03))
            r -= 1.5 * float(max(0.0, (other_drift - 0.025) / 0.04))
            if ok:
                r += 4.5
            rewards[j] = r
            metrics.append(dict(
                passed=ok, safe=safe_force, turned=turned, replaced=replaced, clean=clean_others,
                lift_mm=lift_dz * 1000, fwd_deg=np.rad2deg(fwd_yaw), rev_deg=np.rad2deg(rev_yaw),
                ret_mm=ret_3d * 1000, wrist_N=peak_wrist, link_N=peak_link,
                carton_mm=carton_drift * 1000, other_mm=other_drift * 1000,
            ))
        else:
            # UNPACK (task_id=1) of target_piece_idx[j] to STAGE_XY
            m_idx = int(target_piece_idx[j]) if target_piece_idx is not None else 0
            p = b_extras[m_idx]
            lift_dz = float(p[:, 2].max() - p[0, 2])
            stage_err = float(np.linalg.norm(p[-1, :2] - STAGE_XY))
            upright = float(_quat_upright(p[-1, 3:7]))
            main_drift = float(np.linalg.norm(b_main[:, :3] - b_main[0, :3], axis=-1).max())
            ok = bool(safe_force and lift_dz > 0.20 and stage_err < 0.055 and upright > 0.90
                      and main_drift < 0.023 and carton_drift < 0.022)
            passed[j] = ok
            r = 1.5 * float(np.clip(lift_dz / 0.22, 0.0, 1.0))
            r += 2.5 * float(np.exp(-stage_err / 0.12))
            r -= 2.5 * float(max(0.0, (peak_wrist - 65.0) / 25.0))
            r -= 2.5 * float(max(0.0, (peak_link - 12.0) / 10.0))
            r -= 1.5 * float(max(0.0, (main_drift - 0.020) / 0.03))
            if ok:
                r += 4.5
            rewards[j] = r
            metrics.append(dict(
                passed=ok, safe=safe_force, lift_mm=lift_dz * 1000,
                stage_mm=stage_err * 1000, main_mm=main_drift * 1000,
                wrist_N=peak_wrist, link_N=peak_link,
            ))
    return rewards, passed, metrics
