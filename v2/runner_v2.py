"""V2 Continuous 6-Parcel Multi-Lane End-to-End Workcell Runner.

100% pure Newton Steel 240 Hz contact physics, 100% sensor-only perception & control,
zero simulator-state leaks, zero resets between consecutive parcels on each lane.
Archives full-rate 240 Hz (q, f) traces + cryptographic SQLite inventory & multi-view photos
for independent physical auditing by audit_v2.py.
"""
import sys, os, json, time, hashlib, argparse
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from env_config import install_v2, STAGE_XY
install_v2()

from inventory import Inventory
from sim_v2 import LaneSim
from control_v2 import CompliantDriver
from perception_v2 import SceneSensor, look_down
from inspect_v2 import ComparatorV2, NAMES as COND_NAMES
from rl_policy_v2 import SurfaceSelectorNet, GraspManipPolicyV2, VEC_DIM
from rl_env_v2 import build_candidate_features, execute_manipulation_batch
import skills_v2 as sk


def _refill_hmap(sl, sw, sh):
    """Isolated rectangular cover on a flat pad, in SceneSensor's object frame."""
    span = 1.65 * max(sl, sw, 0.12)
    grid = np.linspace(-0.5 * span, 0.5 * span, 32, dtype=np.float32)
    u, v = np.meshgrid(grid, grid)
    cover = (np.abs(u) <= 0.5 * sl) & (np.abs(v) <= 0.5 * sw)
    # Channels match _extract_local_hmap: height relative to top, obstacles, support.
    relative_z = np.where(cover, 0.0, np.clip(-sh / 0.12, -1.0, 0.0))
    return np.stack((relative_z, np.zeros_like(cover), cover)).astype(np.float32)


def init_db(out_dir: Path, orders: list):
    db_path = out_dir / "inventory.sqlite3"
    if db_path.exists():
        db_path.unlink()
    inv = Inventory(db_path)
    inv.seed([(o["code"], o["expected"], int(o["open_required"])) for o in orders])
    with inv.db:
        inv.db.execute("""
            CREATE TABLE IF NOT EXISTS judgements(
                run TEXT NOT NULL, seq INTEGER NOT NULL, stage TEXT NOT NULL,
                decision TEXT NOT NULL, sha TEXT NOT NULL, sensor BLOB NOT NULL,
                PRIMARY KEY(run, seq, stage),
                FOREIGN KEY(run, seq) REFERENCES attempts(run, seq)
            )
        """)
    return inv


def record_judgement(inv: Inventory, run_name: str, seq: int, stage: str, decision: str, payload_dict: dict):
    blob = json.dumps(payload_dict, sort_keys=True, allow_nan=False).encode("utf-8")
    sha = hashlib.sha256(blob).hexdigest()
    with inv.db:
        inv.db.execute(
            "INSERT OR REPLACE INTO judgements(run, seq, stage, decision, sha, sensor) VALUES(?,?,?,?,?,?)",
            (run_name, seq, stage, decision, sha, blob),
        )


def save_stage_trace(order_dir: Path, drv: CompliantDriver, name: str, sim: LaneSim):
    q, r, _ = drv.pop_trace()
    if q is None:
        return 0
    np.savez(order_dir / f"{name}.npz", q=q.astype(np.float32), f=r.astype(np.float32), tick=np.int64(sim.tick))
    return len(q)


def _fuse_verdict(s_arr, s_ret, confidence):
    """Prefer a confident arrival view when handling may have shifted the item."""
    arr_c = max(COND_NAMES, key=lambda c: s_arr[c])
    arr_p = s_arr[arr_c]
    ret_c = max(COND_NAMES, key=lambda c: s_ret[c])
    ret_p = s_ret[ret_c]
    if arr_c == ret_c:
        fused = {c: 0.5 * (s_arr[c] + s_ret[c]) for c in COND_NAMES}
    elif arr_p >= 0.85 and (ret_c == "mismatch" or arr_p >= ret_p - 0.08):
        fused = dict(s_arr)
    else:
        fused = dict(s_arr) if arr_p >= ret_p else dict(s_ret)
    best_c = max(COND_NAMES, key=lambda c: fused[c])
    verdict = best_c if fused[best_c] >= confidence else "uncertain"
    return fused, verdict


def run_queue(catalog_dir: Path, out_dir: Path, inspect_dir: Path, rl_ckpt: Path, surf_ckpt: Path, max_orders: int = 6):
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cs = json.loads((catalog_dir / "cases.json").read_text())
    orders = json.loads((catalog_dir / "orders.json").read_text())
    stock_npz = np.load(catalog_dir / "stock.npz")
    stock_map = {
        str(stock_npz["code"][i]): (stock_npz["image"][i], stock_npz["depth"][i])
        for i in range(len(stock_npz["code"]))
    }
    N = len(cs)
    print(f"=== V2 Continuous Queue Runner: catalog={catalog_dir} (N={N} lanes x {max_orders} orders) ===", flush=True)

    # Load trained V2 models (comparator, surface selector, PPO manipulation policy)
    comparator = ComparatorV2(inspect_dir, device=str(device))
    surf_net = SurfaceSelectorNet(VEC_DIM).to(device)
    surf_net.load_state_dict(torch.load(surf_ckpt, map_location=device, weights_only=False)["state_dict"])
    surf_net.eval()
    rl_policy = GraspManipPolicyV2().to(device)
    rl_policy.load_state_dict(torch.load(rl_ckpt, map_location=device, weights_only=False)["state_dict"])
    rl_policy.eval()

    inv = init_db(out_dir, orders)
    sim = LaneSim(cs, block=12)
    sen = SceneSensor(cs, open_only=False)
    drv = CompliantDriver(sim, record_traces=True)

    # Initial settle once at t=0 (ZERO resets between orders k=0..5!)
    drv.settle(4)
    lane_alive = np.ones(N, dtype=bool)
    total_rows = 0

    for k in range(max_orders):
        t_ord = time.monotonic()
        run_name = f"order{k:02d}"
        order_dir = out_dir / run_name
        order_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n--- Order slot {k+1}/{max_orders} ({run_name}, alive={lane_alive.sum()}/{N}) ---", flush=True)

        rows = [dict(
            lane=j + 1, slot=k, stage="start", stop="" if lane_alive[j] else "blocked by earlier parcel",
            label="", open_required=False, shell="", seal="", pivoted=False, pivot_code="",
            unpacked=False, verdict="", route="", outfeed={}, commands=[],
        ) for j in range(N)]

        photos_buf = [dict() for _ in range(N)]
        order_rec = [None] * N
        # Carry start settle frames into first trace of order00
        if k == 0:
            save_stage_trace(order_dir, drv, "00_start", sim)
        else:
            drv.clear_trace()

        # 1. INDEX ROLLERS
        aligned, r_obs = sk.index_rollers(drv, sen, lane_alive)
        save_stage_trace(order_dir, drv, "01_index", sim)
        for j in range(N):
            if lane_alive[j] and not aligned[j]:
                rows[j]["stop"] = "index failed"

        # 2. INTAKE TO WORKTABLE + QR SCAN + TOP-LID CLASSIFICATION
        intake_act = lane_alive & aligned
        placed, box_infos = sk.intake_to_worktable(drv, sen, intake_act, r_obs)
        save_stage_trace(order_dir, drv, "02_intake", sim)

        sen.sync(sim.cur_bodies)
        need_inspect = np.zeros(N, dtype=bool)
        need_pivot = np.zeros(N, dtype=bool)
        scan_ok = np.zeros(N, dtype=bool)

        # sqlite3 binds NumPy integer indices as BLOBs. Use Python ints for lane IDs.
        for j in np.flatnonzero(lane_alive):
            j = int(j)
            info = box_infos[j]
            if info is None:
                rows[j]["stop"] = rows[j]["stop"] or "intake missing"
                continue
            rows[j]["shell"] = info["shell"]
            rows[j]["seal"] = info["seal"]
            code, view_name, qr_rgb = sen.scan_qr(j, info["box"])
            rows[j]["label"] = code
            rows[j]["commands"].append(["intake", info["box"].tolist()])
            rec = inv.scan(run_name, j, code)
            order_rec[j] = rec
            if rec is None:
                rows[j]["stop"] = "unread QR" if not code else "unknown order code"
                continue
            scan_ok[j] = True
            rows[j]["open_required"] = bool(rec["open_required"])
            if rec["open_required"]:
                need_inspect[j] = True
                if info["shell"] == "end seam":
                    need_pivot[j] = True
            else:
                # Scan-only order: record directly & route to Done!
                inv.record(run_name, j, "scan_only")
                rows[j]["verdict"] = "scan_only"
                rows[j]["stage"] = "ready_route"

        # 3. PIVOT -90 DEG FOR END-SEAM INSPECTION CARTONS
        if need_pivot.any():
            rot_infos = sk.pivot_90_closed_loop(drv, sen, box_infos, need_pivot, direction=-1.0)
            save_stage_trace(order_dir, drv, "03_pivot", sim)
            sen.sync(sim.cur_bodies)
            for j in np.flatnonzero(need_pivot):
                j = int(j)
                if rot_infos[j] is not None:
                    box_infos[j] = rot_infos[j]
                    pcode, _, _ = sen.scan_qr(j, box_infos[j]["box"])
                    rows[j]["pivoted"] = True
                    rows[j]["pivot_code"] = pcode
                    rows[j]["commands"].append(["pivot", box_infos[j]["box"].tolist()])
                else:
                    rows[j]["stop"] = "pivot lost box"
                    need_inspect[j] = False

        # 4. SLIT TAPE FOR TAPED INSPECTION CARTONS
        need_slit = np.array([
            need_inspect[j] and box_infos[j] is not None and box_infos[j]["seal"] == "tape"
            for j in range(N)
        ], dtype=bool)
        if need_slit.any():
            sk.slit_tape_closed_loop(drv, sen, box_infos, need_slit)
            save_stage_trace(order_dir, drv, "04_slit", sim)
            for j in np.flatnonzero(need_slit):
                j = int(j)
                rows[j]["commands"].append(["slit"])

        # 5. OPEN ALL INSPECTION CARTONS (ALL 6 SHELLS!)
        if need_inspect.any():
            opened = sk.open_carton_all_styles(drv, sen, box_infos, need_inspect)
            save_stage_trace(order_dir, drv, "05_open", sim)
            for j in np.flatnonzero(need_inspect):
                j = int(j)
                rows[j]["commands"].append(["open", box_infos[j]["shell"]])
                if not opened[j] and box_infos[j]["shell"] != "open return":
                    rows[j]["stop"] = "open failed"
                    need_inspect[j] = False

        # 6. INSIDE 3D PERCEPTION + SURFACE SELECTOR -> UNPACK TOP COVER IF PRESENT
        sen.sync(sim.cur_bodies)
        unpack_act = np.zeros(N, dtype=bool)
        unpack_cands = [None] * N
        saved_cover_dst = [None] * N
        box_obs_only = [box_infos[j]["box"] if box_infos[j] is not None else None for j in range(N)]

        for j in np.flatnonzero(need_inspect):
            j = int(j)
            ins = sen.observe_inside_3d(j, box_obs_only[j])
            cands = ins["candidates"]
            if not cands:
                continue
            hms, vcs = [], []
            for cd in cands:
                hm, vc, _ = build_candidate_features(cd, box_obs_only[j], task_id=0)
                hms.append(hm); vcs.append(vc)
            with torch.no_grad():
                probs = F.softmax(surf_net(
                    torch.from_numpy(np.stack(hms)).to(device),
                    torch.from_numpy(np.stack(vcs)).to(device),
                ), dim=-1).cpu().numpy()
            best_cov = int(np.argmax(probs[:, 1]))
            if probs[best_cov, 1] > 0.48:
                unpack_act[j] = True
                unpack_cands[j] = cands[best_cov]

        if unpack_act.any():
            roll_u = execute_manipulation_batch(
                drv, unpack_cands, box_obs_only, unpack_act,
                policy=rl_policy, device=device, task_id=1, deterministic=True,
            )
            save_stage_trace(order_dir, drv, "06_unpack", sim)
            sen.sync(sim.cur_bodies)
            for j in np.flatnonzero(unpack_act):
                j = int(j)
                rows[j]["unpacked"] = True
                rows[j]["commands"].append(["unpack"])
                # Save sensor-measured original pose for refill!
                saved_cover_dst[j] = (
                    float(roll_u["cxy"][j, 0]),
                    float(roll_u["cxy"][j, 1]),
                    float(roll_u["z_grip"][j]),
                    float(roll_u["g_yaw"][j]),
                )
                rev_rgb, _ = sen.observe_inspection_frame(j)
                photos_buf[j]["revealed"] = rev_rgb
                # Capture real staging-pad photo
                photos_buf[j]["staged"] = sen.cam_stage.get([look_down(STAGE_XY[0], STAGE_XY[1], 1.15)], j)[0]

        # 7. ARRIVAL VISUAL INSPECTION (EXPOSED PRODUCT — AFTER OPEN & POST-UNPACK!)
        sen.sync(sim.cur_bodies)
        arr_preds = [None] * N
        main_cands = [None] * N
        exam_act = np.zeros(N, dtype=bool)
        for j in np.flatnonzero(need_inspect):
            j = int(j)
            obs_rgb, obs_d16 = sen.observe_inspection_frame(j)
            photos_buf[j]["inside"] = obs_rgb
            code = rows[j]["label"]
            if code in stock_map:
                ref_rgb, ref_d16 = stock_map[code]
                arr_preds[j] = comparator.predict(ref_rgb, ref_d16, obs_rgb, obs_d16)
            else:
                arr_preds[j] = dict(decision="uncertain", scores={c: 0.25 for c in COND_NAMES})

            # Segment exposed main product for PPO examine!
            ins = sen.observe_inside_3d(j, box_obs_only[j])
            cands = ins["candidates"]
            if cands:
                hms, vcs = [], []
                for cd in cands:
                    hm, vc, _ = build_candidate_features(cd, box_obs_only[j], task_id=0)
                    hms.append(hm); vcs.append(vc)
                with torch.no_grad():
                    probs = F.softmax(surf_net(
                        torch.from_numpy(np.stack(hms)).to(device),
                        torch.from_numpy(np.stack(vcs)).to(device),
                    ), dim=-1).cpu().numpy()
                main_cands[j] = cands[int(np.argmax(probs[:, 2]))]
                exam_act[j] = True
            else:
                rows[j]["stop"] = "no visible item"

        # 8. PPO CLOSED-LOOP EXAMINE (LIFT + +32/-32 TURN + MULTI-VIEW PHOTOS + RETURN!)
        def capture_multi_view(phase_name, mask_act):
            sen.sync(sim.cur_bodies)
            for j in np.flatnonzero(mask_act):
                j = int(j)
                ab_rgb, _ = sen.observe_inspection_frame(j)
                lf_rgb, rt_rgb = sen.observe_wrists(j, sim.cur_bodies[j])
                photos_buf[j][f"{phase_name}_above"] = ab_rgb
                photos_buf[j][f"{phase_name}_left"] = lf_rgb
                photos_buf[j][f"{phase_name}_right"] = rt_rgb

        if exam_act.any():
            execute_manipulation_batch(
                drv, main_cands, box_obs_only, exam_act,
                policy=rl_policy, device=device, task_id=0, deterministic=True,
                capture_cb=capture_multi_view,
            )
            save_stage_trace(order_dir, drv, "07_examine", sim)
            for j in np.flatnonzero(exam_act):
                j = int(j)
                rows[j]["commands"].append(["examine"])

        # 9. POST-RETURN VISUAL INSPECTION (BEFORE REFILLING COVER!)
        sen.sync(sim.cur_bodies)
        ret_preds = [None] * N
        for j in np.flatnonzero(need_inspect):
            j = int(j)
            obs_rgb, obs_d16 = sen.observe_inspection_frame(j)
            code = rows[j]["label"]
            if code in stock_map:
                ref_rgb, ref_d16 = stock_map[code]
                ret_preds[j] = comparator.predict(ref_rgb, ref_d16, obs_rgb, obs_d16)
            else:
                ret_preds[j] = dict(decision="uncertain", scores={c: 0.25 for c in COND_NAMES})

        # 10. REFILL STAGED TOP COVER BACK INTO CARTON
        if unpack_act.any():
            refill_cands = [None] * N
            refill_act = np.zeros(N, dtype=bool)
            for j in np.flatnonzero(unpack_act):
                j = int(j)
                st_obs = sen.observe_staging_pad(j)
                if st_obs is not None and saved_cover_dst[j] is not None:
                    sx, sy, sl, sw, sh, syaw = st_obs
                    refill_cands[j] = dict(
                        pose=st_obs, local=np.array([0.0, 0.0, sl, sw, sh, 0.0]),
                        area=sl * sw, solidity=0.9, is_hollow=False,
                        wall_clear=np.array([0.10, 0.10, 0.10, 0.10], dtype=np.float32),
                        hmap=_refill_hmap(sl, sw, sh),
                        color=np.array([0.6, 0.5, 0.4], dtype=np.float32),
                        below_mid=0.005, below_floor=0.002,
                    )
                    refill_act[j] = True
            if refill_act.any():
                execute_manipulation_batch(
                    drv, refill_cands, box_obs_only, refill_act,
                    policy=rl_policy, device=device, task_id=2, deterministic=True,
                    dst_poses=saved_cover_dst,
                )
                save_stage_trace(order_dir, drv, "08_refill", sim)
                sen.sync(sim.cur_bodies)
                for j in np.flatnonzero(refill_act):
                    j = int(j)
                    rows[j]["commands"].append(["refill"])
                    photos_buf[j]["refilled"] = sen.observe_inspection_frame(j)[0]
                    photos_buf[j]["stage_after"] = sen.cam_stage.get([look_down(STAGE_XY[0], STAGE_XY[1], 1.15)], j)[0]

        # 11. CLOSE CARTON ALL STYLES (INNER FIRST, THEN OUTER; OR REPLACE LIFT-LID)
        if need_inspect.any():
            closed = sk.close_carton_all_styles(drv, sen, box_infos, need_inspect)
            save_stage_trace(order_dir, drv, "09_close", sim)
            sen.sync(sim.cur_bodies)
            for j in np.flatnonzero(need_inspect):
                j = int(j)
                if box_infos[j]["shell"] != "open return":
                    photos_buf[j]["closure"] = sen.observe_inspection_frame(j)[0]
                    rows[j]["commands"].append(["close", bool(closed[j])])

        # 12. COMMIT EVIDENCE & FUSED ARRIVAL+RETURNED JUDGEMENTS TO SQLITE INVENTORY
        route_signs = np.full(N, -1, dtype=int)  # Default Review (-1) for safety/exceptions
        for j in np.flatnonzero(lane_alive):
            j = int(j)
            if not scan_ok[j]:
                continue
            if not rows[j]["open_required"]:
                route_signs[j] = +1 if not rows[j]["stop"] else -1
                if rows[j]["stop"]:
                    inv.exception(run_name, j, rows[j]["stop"])
                continue
            # Inspection order
            if rows[j]["stop"] or not exam_act[j] or not photos_buf[j]:
                inv.exception(run_name, j, rows[j]["stop"] or "inspection incomplete")
                route_signs[j] = -1
                continue
            # Fuse arrival & returned probability distributions cleanly
            s_arr = arr_preds[j]["scores"]
            s_ret = ret_preds[j]["scores"]
            fused, verdict = _fuse_verdict(s_arr, s_ret, comparator.confidence)
            inv.evidence(run_name, j, dict(shell=rows[j]["shell"], seal=rows[j]["seal"], fused=fused), photos_buf[j])
            record_judgement(inv, run_name, j, "arrival", arr_preds[j]["decision"], arr_preds[j])
            record_judgement(inv, run_name, j, "returned", ret_preds[j]["decision"], ret_preds[j])
            if verdict == "uncertain":
                inv.exception(run_name, j, "uncertain visual verdict")
                rows[j]["stop"] = "uncertain visual verdict"
                route_signs[j] = -1
            else:
                inv.record(run_name, j, verdict)
                rows[j]["verdict"] = verdict
                route_signs[j] = +1 if verdict == "match" else -1

        # 13. UNIVERSAL OUTFEED DISPATCH (CLEARS WORKTABLE FOR NEXT PARCEL EVEN ON EXCEPTIONS!)
        disp_act = np.array([lane_alive[j] and box_infos[j] is not None for j in range(N)], dtype=bool)
        labels_list = [rows[j]["label"] for j in range(N)]
        cleared, exit_codes = sk.dispatch_to_outfeed(drv, sen, box_infos, route_signs, labels_list, disp_act)
        save_stage_trace(order_dir, drv, "10_dispatch", sim)

        for j in np.flatnonzero(lane_alive):
            j = int(j)
            dest = "done" if route_signs[j] > 0 else "review"
            rows[j]["route"] = dest
            rows[j]["outfeed"] = dict(passed=bool(cleared[j]), code=exit_codes[j], sign=int(route_signs[j]))
            if cleared[j] and scan_ok[j] and not rows[j]["stop"] and rows[j]["verdict"]:
                inv.routed(run_name, j, dest)
                rows[j]["stage"] = "routed"
            elif cleared[j]:
                rows[j]["stage"] = "exception_cleared"
            else:
                rows[j]["stop"] = rows[j]["stop"] or "outfeed blocked"
                lane_alive[j] = False  # Only block lane if carton physically failed to clear worktable!

        (order_dir / "rows.json").write_text(json.dumps(rows, indent=2))
        total_rows += N
        n_routed = sum(r["stage"] == "routed" for r in rows)
        n_clear = sum(r["outfeed"].get("passed", False) for r in rows)
        print(f"  Completed {run_name}: routed={n_routed}/{N}, cleared={n_clear}/{N}, alive_next={lane_alive.sum()}/{N} ({time.monotonic()-t_ord:.1f}s)", flush=True)

    inv.close()
    summary = dict(ticks=int(sim.tick), rows=total_rows, elapsed_s=round(time.monotonic() - t0, 1))
    (out_dir / "finished.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== V2 Runner Finished: {total_rows} orders, {sim.tick} ticks in {summary['elapsed_s']}s ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="flow/queue_56")
    ap.add_argument("--out", default="flow/live_v2_56")
    ap.add_argument("--inspect-dir", default="v2/checkpoints/inspect_v2")
    ap.add_argument("--rl-ckpt", default="v2/checkpoints/rl_v2/best_policy.pt")
    ap.add_argument("--surf-ckpt", default="v2/checkpoints/rl_v2/surface_selector.pt")
    ap.add_argument("--max-orders", type=int, default=6)
    args = ap.parse_args()
    run_queue(Path(args.catalog), Path(args.out), Path(args.inspect_dir), Path(args.rl_ckpt), Path(args.surf_ckpt), args.max_orders)


if __name__ == "__main__":
    main()
