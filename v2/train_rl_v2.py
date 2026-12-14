"""V2 Manipulation Training Pipeline on RTX 5090:
  Stage 1: SurfaceSelectorNet (RGB-D 3D heightmap + geometry top-cover vs main-product classifier)
  Stage 2: GraspManipPolicyV2 (Verified-Pass BC Warm-Start + True GPU-Parallel Actor-Critic PPO)

Trains on unique randomized open-carton folds (excluding odd20.DEV reserved families and queue_56),
evaluates deterministically on a fixed blind held-out set containing unseen odd20.DEV families.
"""
import sys, os, json, time, glob, argparse, copy
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["surface", "ppo", "both"], default="both")
    ap.add_argument("--surface-folds", type=int, default=10)
    ap.add_argument("--bc-folds", type=int, default=5)
    ap.add_argument("--ppo-iters", type=int, default=18)
    ap.add_argument("--continuous", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="Load latest_policy.pt if present and run the requested additional PPO iterations")
    return ap.parse_args()

# Allow CLI help on machines without the simulation stack.
if __name__ == "__main__":
    cli_args = parse_args()

from checkpoint_v2 import atomic_file, score
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_config import install_v2, STAGE_XY
install_v2()

from sim_v2 import OpenCartonSim
from control_v2 import CompliantDriver
from perception_v2 import SceneSensor
from rl_policy_v2 import SurfaceSelectorNet, GraspManipPolicyV2, VEC_DIM, N_MODES, CONT_DIM
from rl_env_v2 import (
    build_candidate_features,
    heuristic_grasp_prior,
    execute_manipulation_batch,
    score_open_carton_episode,
)


CKPT_DIR = Path("v2/checkpoints/rl_v2")


def checked_folds(train, dev, reserved):
    if not reserved or len(train) < 4 or not dev:
        raise ValueError("Missing training folds, DEV folds or odd20.DEV")
    for path in train:
        leaked = {c["family"] for c in json.loads(Path(path).read_text())} & reserved
        if leaked:
            raise ValueError(f"Reserved DEV families in {path}: {sorted(leaked)}")
    if not reserved.intersection(c["family"] for c in json.loads(Path(dev[-1]).read_text())):
        raise ValueError("Blind evaluation fold contains no odd20.DEV families")
    return train, dev


def save_checkpoint(data, path):
    with atomic_file(path) as file:
        torch.save(data, file)


def discover_folds():
    """Find pre-generated unique mixdraw22 training folds (fold0, fold1) and blind dev folds (fold2 with odd20.DEV)."""
    train_paths = sorted(glob.glob("varied/cycle*_input/fold[01]/setup.json"))
    dev_paths = sorted(glob.glob("varied/cycle*_input/fold2/setup.json"))
    return train_paths, dev_paths


def find_top_pieces(c):
    """Ground-truth helper (TRAINING / AUDIT LABELS ONLY, never used by deployed policy)."""
    return [m for m, p in enumerate(c["pieces"]) if p["xyz"][2] - p["dims"][2] * 0.5 > 0.013]


def move_top_cover_to_stage(c):
    """Return a copy of carton spec c with any top cover already staged at STAGE_XY (post-unpack state)."""
    c2 = copy.deepcopy(c)
    top = find_top_pieces(c2)
    if top:
        sx, sy, deg = c2["start"]
        yaw = np.deg2rad(deg)
        cs, sn = np.cos(-yaw), np.sin(-yaw)
        dx, dy = STAGE_XY[0] - sx, STAGE_XY[1] - sy
        lx = dx * cs - dy * sn
        ly = dx * sn + dy * cs
        for m in top:
            p = c2["pieces"][m]
            p["xyz"] = [float(lx), float(ly), float(p["dims"][2] * 0.5 + 0.002)]
            p["angle"] = float(-yaw)
    return c2


def observe_batch_candidates(sim, sen, cs):
    """Sync sensor with OpenCartonSim settled state and extract sensor-only worktable box & 3D candidates."""
    # Read latest body transforms directly from physics state
    body_q = sim.a.body_q.numpy().copy()
    sen.sync(body_q)
    box_obs_list = []
    cands_list = []
    for j in range(len(cs)):
        binfo = sen.observe_worktable_carton(j)
        box_obs = binfo["box"] if binfo is not None else np.array([0.0, 0.035, cs[j]["dims"][0], cs[j]["dims"][1], cs[j]["dims"][2], 0.0])
        box_obs_list.append(box_obs)
        ins = sen.observe_inside_3d(j, box_obs)
        cands_list.append(ins["candidates"])
    return box_obs_list, cands_list


def label_candidates_gt(sim, cs, cands_list):
    """Match each sensor candidate to true body positions (ONLY for supervised SurfaceSelectorNet training)."""
    raw_q = sim.a.joint_q.numpy()
    labels_per_world = []
    for j, c in enumerate(cs):
        q0 = int(sim.ix[j, 0])
        main_pos = raw_q[q0 + 27 : q0 + 30]
        M = len(c["pieces"])
        top_set = set(find_top_pieces(c))
        ex_pos = [raw_q[q0 + 36 + 7 * m : q0 + 39 + 7 * m] for m in range(M)]
        labs = []
        for cand in cands_list[j]:
            cx, cy = cand["pose"][0], cand["pose"][1]
            cz = cand["pose"][4]
            # Find nearest physical piece center in XY (with slight Z tie-break for stacked covers)
            d_main = np.hypot(cx - main_pos[0], cy - main_pos[1]) + 0.25 * max(0.0, cz - (main_pos[2] + c["item"][2] * 0.5 + 0.015))
            best_cls = 2  # main product
            best_d = d_main
            for m in range(M):
                p = c["pieces"][m]
                ep = ex_pos[m]
                d_m = np.hypot(cx - ep[0], cy - ep[1])
                if m in top_set:
                    # Top cover sits above main product at similar XY -> distinguish by top Z
                    z_top_m = ep[2] + p["dims"][2] * 0.5
                    if abs(cz - z_top_m) < 0.025 and d_m < max(p["dims"][0], p["dims"][1]) * 0.55 + 0.02:
                        d_m *= 0.45
                if d_m < best_d:
                    best_d = d_m
                    best_cls = 1 if m in top_set else 0
            labs.append(best_cls)
        labels_per_world.append(labs)
    return labels_per_world


def select_target_candidate(cands, box_obs, surf_net, device, task_id=0):
    """Sensor-only target candidate selection using trained SurfaceSelectorNet (or geometry fallback)."""
    if not cands:
        return None
    if surf_net is None:
        return cands[0]
    hms, vcs = [], []
    for cd in cands:
        hm, vc, _ = build_candidate_features(cd, box_obs, task_id=task_id)
        hms.append(hm)
        vcs.append(vc)
    with torch.no_grad():
        logits = surf_net(
            torch.from_numpy(np.stack(hms)).to(device),
            torch.from_numpy(np.stack(vcs)).to(device),
        )
        probs = F.softmax(logits, dim=-1).cpu().numpy()  # (K, 3): [side, cover, main]
    target_cls = 1 if task_id == 1 else 2
    idx = int(np.argmax(probs[:, target_cls]))
    return cands[idx]


# ==============================================================================
# STAGE 1: Train SurfaceSelectorNet (RGB-D Top-Cover vs Main-Product Classifier)
# ==============================================================================
def train_surface_selector(train_paths, dev_paths, device, n_train_folds=10):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n=== STAGE 1: Collecting RGB-D candidates for SurfaceSelectorNet ({n_train_folds} train folds + 2 dev folds) ===", flush=True)

    def collect_split(paths):
        X_hm, X_vc, Y = [], [], []
        world_groups = []  # for exact per-carton top-1 accuracy
        for p in paths:
            cs = json.load(open(p))
            sim = OpenCartonSim(cs, block=12)
            sen = SceneSensor(cs, open_only=True)
            drv = CompliantDriver(sim)
            drv.settle(3)
            box_list, cands_list = observe_batch_candidates(sim, sen, cs)
            labs_list = label_candidates_gt(sim, cs, cands_list)
            for j in range(len(cs)):
                if not cands_list[j]:
                    continue
                start_i = len(Y)
                for cd, lb in zip(cands_list[j], labs_list[j]):
                    hm, vc, _ = build_candidate_features(cd, box_list[j], task_id=0)
                    X_hm.append(hm)
                    X_vc.append(vc)
                    Y.append(lb)
                world_groups.append((start_i, len(Y), len(find_top_pieces(cs[j])) > 0))
            del drv, sen, sim
        return np.stack(X_hm), np.stack(X_vc), np.array(Y, dtype=np.int64), world_groups

    rng = np.random.default_rng(42)
    sel_train = list(train_paths[:n_train_folds])
    sel_dev = list(dev_paths[-2:])
    tr_hm, tr_vc, tr_y, tr_grp = collect_split(sel_train)
    dv_hm, dv_vc, dv_y, dv_grp = collect_split(sel_dev)
    print(f"Collected candidates: train={len(tr_y)} ({np.bincount(tr_y, minlength=3)}) | dev={len(dv_y)} ({np.bincount(dv_y, minlength=3)})", flush=True)

    model = SurfaceSelectorNet(VEC_DIM).to(device)
    counts = np.maximum(np.bincount(tr_y, minlength=3), 1).astype(np.float32)
    weights = torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
    epochs = 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t_tr_hm = torch.from_numpy(tr_hm).to(device)
    t_tr_vc = torch.from_numpy(tr_vc).to(device)
    t_tr_y = torch.from_numpy(tr_y).to(device)
    t_dv_hm = torch.from_numpy(dv_hm).to(device)
    t_dv_vc = torch.from_numpy(dv_vc).to(device)

    best_score = -1.0
    best_state = None
    bs = 64
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_y), device=device)
        for i in range(0, len(tr_y), bs):
            idx = perm[i : i + bs]
            hm_b = t_tr_hm[idx]
            # Mild dihedral flip augmentation on heightmaps (flipping along u or v preserves class)
            if torch.rand(1).item() < 0.5:
                hm_b = torch.flip(hm_b, dims=[-1])
            if torch.rand(1).item() < 0.5:
                hm_b = torch.flip(hm_b, dims=[-2])
            logits = model(hm_b, t_tr_vc[idx])
            loss = F.cross_entropy(logits, t_tr_y[idx], weight=weights, label_smoothing=0.03)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                dv_logits = model(t_dv_hm, t_dv_vc)
                dv_prob = F.softmax(dv_logits, dim=-1).cpu().numpy()
                dv_pred = dv_prob.argmax(axis=-1)
                cand_acc = float((dv_pred == dv_y).mean())
                # Evaluate carton-level accuracy: (1) cover vs exposed detection, (2) main/cover argmax pick
                cov_ok = 0
                pick_ok = 0
                for s0, s1, has_cov in dv_grp:
                    sub_p = dv_prob[s0:s1]
                    sub_y = dv_y[s0:s1]
                    pred_cov = bool(sub_p[:, 1].max() > 0.45)
                    if pred_cov == has_cov:
                        cov_ok += 1
                    tgt = 1 if has_cov else 2
                    if tgt in sub_y and sub_y[int(np.argmax(sub_p[:, tgt]))] == tgt:
                        pick_ok += 1
                cov_rate = cov_ok / max(1, len(dv_grp))
                pick_rate = pick_ok / max(1, len(dv_grp))
                score = 0.5 * cov_rate + 0.5 * pick_rate
                if score > best_score:
                    best_score = score
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                if ep % 15 == 0 or ep == epochs:
                    print(f"  ep {ep:2d}: cand_acc={cand_acc*100:.1f}% | cover_detect={cov_rate*100:.1f}% | target_pick={pick_rate*100:.1f}%", flush=True)

    model.load_state_dict(best_state)
    out_p = CKPT_DIR / "surface_selector.pt"
    save_checkpoint(dict(state_dict=best_state, best_score=best_score), out_p)
    print(f"Saved SurfaceSelectorNet -> {out_p} (best carton score={best_score*100:.1f}%)", flush=True)
    return model


# ==============================================================================
# STAGE 2: BC Warm-Start + True GPU-Parallel Actor-Critic PPO
# ==============================================================================
def run_eval_fold(cs_raw, policy, surf_net, device, task_id=0, label="DEV"):
    """Deterministic zero-cheat evaluation on a blind 48-carton fold."""
    if task_id == 0:
        cs = [move_top_cover_to_stage(c) for c in cs_raw]
        tgt_idx = None
    else:
        cs = [copy.deepcopy(c) for c in cs_raw if len(find_top_pieces(c)) == 1]
        tgt_idx = [find_top_pieces(c)[0] for c in cs]
    if not cs:
        return dict(pass_rate=0.0, n=0)

    def _eval_chunk(cs_chunk, tgt_chunk):
        sim = OpenCartonSim(cs_chunk, block=12)
        sen = SceneSensor(cs_chunk, open_only=True)
        drv = CompliantDriver(sim, record_traces=True)
        drv.settle(3)
        drv.clear_trace()
        box_list, cands_list = observe_batch_candidates(sim, sen, cs_chunk)
        sel_cands = [select_target_candidate(cands, box, surf_net, device, task_id=task_id)
                     for cands, box in zip(cands_list, box_list)]
        active = np.array([cd is not None for cd in sel_cands], dtype=bool)
        execute_manipulation_batch(drv, sel_cands, box_list, active, policy=policy,
                                   device=device, task_id=task_id, deterministic=True)
        q_tr, r_tr, _ = drv.pop_trace()
        return score_open_carton_episode(q_tr, r_tr, sim.ix, cs_chunk, task_id=task_id,
                                         target_piece_idx=tgt_chunk)

    def _eval_range(lo, hi):
        try:
            return _eval_chunk(cs[lo:hi], None if tgt_idx is None else tgt_idx[lo:hi])
        except ArithmeticError as e:
            if hi - lo == 1:
                print(f"WARNING: [EVAL {label} task={task_id}] world {lo} scored as failed: {e}",
                      file=sys.stderr, flush=True)
                return np.array([-20.0]), np.array([False]), [
                    dict(safe=False, turned=False, replaced=False, clean=False,
                         wrist_N=200.0, link_N=50.0)
                ]

        # Release the failed simulation traceback before retrying smaller batches.
        mid = (lo + hi) // 2
        r1, p1, m1 = _eval_range(lo, mid)
        r2, p2, m2 = _eval_range(mid, hi)
        return np.concatenate((r1, r2)), np.concatenate((p1, p2)), m1 + m2

    policy.eval()
    t0 = time.monotonic()
    rew, passed, mets = _eval_range(0, len(cs))
    dt = time.monotonic() - t0
    n = len(cs)
    res = dict(
        n=n,
        pass_rate=float(passed.mean()),
        passed=int(passed.sum()),
        mean_rew=float(rew.mean()),
        safe_rate=float(np.mean([m["safe"] for m in mets])),
        wrist_p95=float(np.percentile([m["wrist_N"] for m in mets], 95)),
        link_p95=float(np.percentile([m["link_N"] for m in mets], 95)),
        dt_s=dt,
    )
    if task_id == 0:
        res["turned"] = int(sum(m["turned"] for m in mets))
        res["replaced"] = int(sum(m["replaced"] for m in mets))
        res["clean"] = int(sum(m["clean"] for m in mets))
        print(f"  [EVAL {label} examine N={n}] PASS={res['passed']}/{n} ({res['pass_rate']*100:.1f}%) | "
              f"turned={res['turned']} replaced={res['replaced']} clean={res['clean']} safe={res['safe_rate']*100:.0f}% | "
              f"rew={res['mean_rew']:.2f} | W95={res['wrist_p95']:.1f}N L95={res['link_p95']:.1f}N ({dt:.1f}s)", flush=True)
    else:
        print(f"  [EVAL {label} unpack N={n}] PASS={res['passed']}/{n} ({res['pass_rate']*100:.1f}%) | "
              f"safe={res['safe_rate']*100:.0f}% | rew={res['mean_rew']:.2f} | "
              f"W95={res['wrist_p95']:.1f}N L95={res['link_p95']:.1f}N ({dt:.1f}s)", flush=True)
    return res


def train_ppo(train_paths, dev_paths, surf_net, device, bc_folds=5, ppo_iters=24, continuous=False, resume=False):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = CKPT_DIR / "train_log.jsonl"
    best_path = CKPT_DIR / "best_policy.pt"
    latest_path = CKPT_DIR / "latest_policy.pt"

    policy = GraspManipPolicyV2().to(device)
    start_iter = 0
    best_dev_pass = -1.0

    @torch.no_grad()
    def reset_ppo_exploration():
        policy.cont_log_std.fill_(-1.70)
        policy.adapt_log_std.fill_(-1.80)

    resumed = (continuous or resume) and latest_path.exists()
    if resumed:
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        policy.load_state_dict(ck["state_dict"])
        reset_ppo_exploration()
        start_iter = ck.get("iter", 0)
        best_dev_pass = ck.get("best_dev_pass", -1.0)
        if best_path.exists():
            # Older latest checkpoints were written before DEV promotion.
            best = torch.load(best_path, map_location="cpu", weights_only=True)
            best_dev_pass = score(best["eval_ex"], best["eval_un"])
        print(f"Resumed GraspManipPolicyV2 from iter {start_iter} (best_dev={best_dev_pass*100:.1f}%)", flush=True)

    # Fixed blind held-out DEV set (contains unseen reserved odd20.DEV families!)
    dev_cs_raw = json.load(open(dev_paths[-1]))
    # Also gather unpack-eligible dev cartons across last 2 dev folds
    dev_unpack_raw = []
    for dp in dev_paths[-3:]:
        for c in json.load(open(dp)):
            if len(find_top_pieces(c)) == 1 and len(dev_unpack_raw) < 36:
                dev_unpack_raw.append(c)

    # Hall-of-fame verified-pass BC buffer (prevents catastrophic forgetting during PPO)
    hof_hm, hof_vc, hof_mk, hof_md, hof_pc = [], [], [], [], []
    HOF_MAX = 800

    def add_to_hof(roll, passed):
        for j in np.flatnonzero(roll["active"] & passed):
            hof_hm.append(roll["hmaps"][j].copy())
            hof_vc.append(roll["vecs"][j].copy())
            hof_mk.append(roll["masks"][j].copy())
            hof_md.append(int(roll["modes"][j]))
            hof_pc.append(roll["phys_c"][j].copy())
        if len(hof_md) > HOF_MAX:
            del hof_hm[:-HOF_MAX], hof_vc[:-HOF_MAX], hof_mk[:-HOF_MAX], hof_md[:-HOF_MAX], hof_pc[:-HOF_MAX]

    # --- PHASE 2A: Verified-Pass BC Warm-Start ---
    if not resumed and bc_folds > 0:
        print(f"\n=== STAGE 2A: Verified-Pass BC Warm-Start ({bc_folds} folds x 48 worlds) ===", flush=True)
        rng = np.random.default_rng(1234)
        for fi in range(bc_folds):
            raw_cs = json.load(open(train_paths[fi % len(train_paths)]))
            # Alternate 3 examine folds + 2 unpack-mixed folds (or examine on first 4, unpack on 5th)
            is_unp = (fi == bc_folds - 1)
            if is_unp:
                cs = [copy.deepcopy(c) for p in train_paths[fi:fi+3] for c in json.load(open(p)) if len(find_top_pieces(c)) == 1][:48]
                tid = 1
                tgt_idx = [find_top_pieces(c)[0] for c in cs]
            else:
                cs = [move_top_cover_to_stage(c) for c in raw_cs]
                tid = 0
                tgt_idx = None

            sim = OpenCartonSim(cs, block=12)
            sen = SceneSensor(cs, open_only=True)
            drv = CompliantDriver(sim, record_traces=True)
            drv.settle(3)
            box_list, cands_list = observe_batch_candidates(sim, sen, cs)
            sel_cands = [select_target_candidate(cands_list[j], box_list[j], surf_net, device, task_id=tid) for j in range(len(cs))]
            active = np.array([cd is not None for cd in sel_cands], dtype=bool)

            # Try 2 stochastic heuristic variations per fold and keep ONLY verified 240Hz passes!
            for trial in range(2):
                sim.reset()
                drv.reset_state()
                drv.settle(3)
                drv.clear_trace()
                modes = np.zeros(len(cs), dtype=np.int64)
                phys_c = np.zeros((len(cs), CONT_DIM), dtype=np.float32)
                for j in np.flatnonzero(active):
                    m, pc = heuristic_grasp_prior(sel_cands[j], box_list[j], task_id=tid)
                    if trial == 1:
                        # Small jitter in z_frac, f_clamp, jaw_pad, and alternate valid dual/single mode occasionally
                        pc[2] = float(np.clip(pc[2] + rng.uniform(-0.14, 0.14), 0.25, 0.85))
                        pc[4] = float(np.clip(pc[4] + rng.uniform(-4.0, 5.0), 8.5, 25.0))
                        pc[5] = float(np.clip(pc[5] + rng.uniform(-0.004, 0.006), 0.007, 0.026))
                    modes[j] = m
                    phys_c[j] = pc
                try:
                    roll = execute_manipulation_batch(
                        drv, sel_cands, box_list, active,
                        policy=None, device=device, task_id=tid,
                        override_stage0=(modes, phys_c),
                    )
                except ArithmeticError as e:
                    print(f"WARNING: skipping BC fold {fi} trial {trial}: {e}", file=sys.stderr, flush=True)
                    sim.reset()
                    drv.reset_state()
                    continue
                q_tr, r_tr, _ = drv.pop_trace()
                rew, passed, _ = score_open_carton_episode(q_tr, r_tr, sim.ix, cs, task_id=tid, target_piece_idx=tgt_idx)
                add_to_hof(roll, passed)
                print(f"  BC fold {fi} trial {trial} ({'unpack' if tid else 'examine'}): "
                      f"passed={passed.sum()}/{len(cs)} ({passed.mean()*100:.1f}%) | rew={rew.mean():.2f} | hof={len(hof_md)}", flush=True)
            del drv, sen, sim

        # Supervised BC warm-start on verified passing demos
        if len(hof_md) >= 16:
            bc_opt = torch.optim.AdamW(policy.parameters(), lr=8e-4, weight_decay=1e-4)
            t_hm = torch.from_numpy(np.stack(hof_hm)).to(device)
            t_vc = torch.from_numpy(np.stack(hof_vc)).to(device)
            t_mk = torch.from_numpy(np.stack(hof_mk)).to(device)
            t_md = torch.from_numpy(np.array(hof_md, dtype=np.int64)).to(device)
            t_pc = torch.from_numpy(np.stack(hof_pc)).to(device)
            policy.train()
            for ep in range(35):
                perm = torch.randperm(len(hof_md), device=device)
                for i in range(0, len(hof_md), 32):
                    idx = perm[i : i + 32]
                    _, h = policy.encode_stage0(t_hm[idx], t_vc[idx])
                    logits = policy._masked_logits(policy.mode_head(h), t_mk[idx])
                    loss_m = F.cross_entropy(logits, t_md[idx])
                    oh = F.one_hot(t_md[idx], num_classes=N_MODES).float()
                    pred_raw = policy.cont_mean(torch.cat([h, oh], dim=-1))
                    tgt_raw = policy.encode_cont_target(t_pc[idx])
                    loss_c = F.smooth_l1_loss(pred_raw, tgt_raw)
                    loss = loss_m + 1.5 * loss_c
                    bc_opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    bc_opt.step()
            print(f"BC warm-start done on {len(hof_md)} verified passes!", flush=True)

        reset_ppo_exploration()
        # Evaluate BC baseline on blind held-out DEV set!
        ev_ex = run_eval_fold(dev_cs_raw, policy, surf_net, device, task_id=0, label="BC-DEV")
        ev_un = run_eval_fold(dev_unpack_raw, policy, surf_net, device, task_id=1, label="BC-DEV")
        best_dev_pass = score(ev_ex, ev_un)
        save_checkpoint(dict(state_dict=policy.state_dict(), iter=0, best_dev_pass=best_dev_pass, eval_ex=ev_ex, eval_un=ev_un), best_path)
        save_checkpoint(dict(state_dict=policy.state_dict(), iter=0, best_dev_pass=best_dev_pass), latest_path)

    # --- PHASE 2B: True Multi-Epoch Minibatch Actor-Critic PPO ---
    print(f"\n=== STAGE 2B: GPU-Parallel Actor-Critic PPO (iters={ppo_iters}, continuous={continuous}) ===", flush=True)
    opt = torch.optim.AdamW(policy.parameters(), lr=1.2e-4, weight_decay=1e-4)
    gamma = 0.98
    lam = 0.95
    clip_eps = 0.15
    ppo_epochs = 4
    mb_size = 32

    # Pre-collect unpack-eligible pool from training folds for crisp 48-world unpack batches
    train_unpack_pool = []
    for tp in train_paths:
        for c in json.load(open(tp)):
            if len(find_top_pieces(c)) == 1:
                train_unpack_pool.append(c)
    rng = np.random.default_rng(777 + start_iter)

    it = start_iter
    while continuous or it < start_iter + ppo_iters:
        it += 1
        t_it = time.monotonic()

        # Collect 2 batches of N=48 parallel worlds (= 96 full 240Hz episodes per PPO update!)
        # Every 4th iteration includes 1 unpack batch + 1 examine batch; others run 2 examine batches
        buf = {k: [] for k in ["hm", "vc", "mk", "md", "rc", "lp0", "v0", "fo", "ra", "lp1", "v1", "rew", "passed"]}
        batch_pass_rates = []
        batch_rews = []

        for b_idx in range(2):
            use_unpack = (it % 4 == 0 and b_idx == 1 and len(train_unpack_pool) >= 48)
            if use_unpack:
                pick_ids = rng.choice(len(train_unpack_pool), size=48, replace=False)
                cs = [copy.deepcopy(train_unpack_pool[i]) for i in pick_ids]
                tid = 1
                tgt_idx = [find_top_pieces(c)[0] for c in cs]
            else:
                fp = train_paths[int(rng.integers(len(train_paths)))]
                cs = [move_top_cover_to_stage(c) for c in json.load(open(fp))]
                tid = 0
                tgt_idx = None

            sim = OpenCartonSim(cs, block=12)
            sen = SceneSensor(cs, open_only=True)
            drv = CompliantDriver(sim, record_traces=True)
            drv.settle(3)
            drv.clear_trace()
            box_list, cands_list = observe_batch_candidates(sim, sen, cs)
            sel_cands = [select_target_candidate(cands_list[j], box_list[j], surf_net, device, task_id=tid) for j in range(len(cs))]
            active = np.array([cd is not None for cd in sel_cands], dtype=bool)

            policy.eval()
            try:
                roll = execute_manipulation_batch(
                    drv, sel_cands, box_list, active,
                    policy=policy, device=device, task_id=tid, deterministic=False,
                )
            except ArithmeticError as e:
                print(f"WARNING: skipping PPO iteration {it} batch {b_idx}: {e}", file=sys.stderr, flush=True)
                sim.reset()
                drv.reset_state()
                del drv, sen, sim
                continue
            q_tr, r_tr, _ = drv.pop_trace()
            rew, passed, _ = score_open_carton_episode(q_tr, r_tr, sim.ix, cs, task_id=tid, target_piece_idx=tgt_idx)
            add_to_hof(roll, passed)

            ok_idx = np.flatnonzero(roll["active"])
            if len(ok_idx) > 0:
                buf["hm"].append(roll["hmaps"][ok_idx])
                buf["vc"].append(roll["vecs"][ok_idx])
                buf["mk"].append(roll["masks"][ok_idx])
                buf["md"].append(roll["modes"][ok_idx])
                buf["rc"].append(roll["raw_c"][ok_idx])
                buf["lp0"].append(roll["logp0"][ok_idx])
                buf["v0"].append(roll["val0"][ok_idx])
                buf["fo"].append(roll["force_obs"][ok_idx])
                buf["ra"].append(roll["raw_a"][ok_idx])
                buf["lp1"].append(roll["logp1"][ok_idx])
                buf["v1"].append(roll["val1"][ok_idx])
                buf["rew"].append(rew[ok_idx])
                buf["passed"].append(passed[ok_idx])
                batch_pass_rates.append(float(passed[ok_idx].mean()))
                batch_rews.append(float(rew[ok_idx].mean()))
            del drv, sen, sim

        if not buf["rew"]:
            continue

        # Concatenate 2-stage rollout batch
        hm = torch.from_numpy(np.concatenate(buf["hm"])).to(device)
        vc = torch.from_numpy(np.concatenate(buf["vc"])).to(device)
        mk = torch.from_numpy(np.concatenate(buf["mk"])).to(device)
        md = torch.from_numpy(np.concatenate(buf["md"])).to(device)
        rc = torch.from_numpy(np.concatenate(buf["rc"])).to(device)
        old_lp0 = torch.from_numpy(np.concatenate(buf["lp0"])).to(device)
        v0_old = torch.from_numpy(np.concatenate(buf["v0"])).to(device)
        fo = torch.from_numpy(np.concatenate(buf["fo"])).to(device)
        ra = torch.from_numpy(np.concatenate(buf["ra"])).to(device)
        old_lp1 = torch.from_numpy(np.concatenate(buf["lp1"])).to(device)
        v1_old = torch.from_numpy(np.concatenate(buf["v1"])).to(device)
        rew_t = torch.from_numpy(np.concatenate(buf["rew"])).to(device)

        # Exact 2-step GAE (stage 0 has r0=0, next value=v1_old; stage 1 has r1=rew_t, terminal!)
        delta1 = rew_t - v1_old
        adv1 = delta1
        ret1 = rew_t
        delta0 = gamma * v1_old - v0_old
        adv0 = delta0 + gamma * lam * adv1
        ret0 = adv0 + v0_old

        # Normalize advantages cleanly
        adv0 = (adv0 - adv0.mean()) / (adv0.std() + 1e-6)
        adv1 = (adv1 - adv1.mean()) / (adv1.std() + 1e-6)

        # Multi-epoch minibatch clipped PPO update
        policy.train()
        n_samp = len(rew_t)
        ent_coef = max(0.004, 0.014 * (0.96 ** it))
        kl_val = 0.0
        ent_val = 0.0
        for _ in range(ppo_epochs):
            perm = torch.randperm(n_samp, device=device)
            early_stop = False
            for i in range(0, n_samp, mb_size):
                idx = perm[i : i + mb_size]
                lp0, ent0, v0 = policy.eval_stage0(hm[idx], vc[idx], mk[idx], md[idx], rc[idx])
                lp1, ent1, v1 = policy.eval_stage1(hm[idx], vc[idx], md[idx], rc[idx], fo[idx], ra[idx])

                ratio0 = torch.exp((lp0 - old_lp0[idx]).clamp(-4.0, 4.0))
                ratio1 = torch.exp((lp1 - old_lp1[idx]).clamp(-4.0, 4.0))
                surr0 = torch.min(ratio0 * adv0[idx], ratio0.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv0[idx]).mean()
                surr1 = torch.min(ratio1 * adv1[idx], ratio1.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv1[idx]).mean()
                v_loss = 0.5 * (F.smooth_l1_loss(v0, ret0[idx]) + F.smooth_l1_loss(v1, ret1[idx]))
                ent = (ent0.mean() + ent1.mean()) * 0.5

                loss = -(surr0 + surr1) + 0.5 * v_loss - ent_coef * ent

                # Light Hall-of-Fame verified-pass replay anchor (0.06 weight) to stabilize solved families
                if len(hof_md) >= 32:
                    hi = rng.choice(len(hof_md), size=min(24, len(hof_md)), replace=False)
                    h_hm = torch.from_numpy(np.stack([hof_hm[k] for k in hi])).to(device)
                    h_vc = torch.from_numpy(np.stack([hof_vc[k] for k in hi])).to(device)
                    h_mk = torch.from_numpy(np.stack([hof_mk[k] for k in hi])).to(device)
                    h_md = torch.from_numpy(np.array([hof_md[k] for k in hi], dtype=np.int64)).to(device)
                    h_pc = torch.from_numpy(np.stack([hof_pc[k] for k in hi])).to(device)
                    _, hh = policy.encode_stage0(h_hm, h_vc)
                    h_log = policy._masked_logits(policy.mode_head(hh), h_mk)
                    h_oh = F.one_hot(h_md, num_classes=N_MODES).float()
                    bc_anc = F.cross_entropy(h_log, h_md) + F.smooth_l1_loss(
                        policy.cont_mean(torch.cat([hh, h_oh], dim=-1)),
                        policy.encode_cont_target(h_pc),
                    )
                    loss = loss + 0.06 * bc_anc

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
                policy.cont_log_std.data.clamp_(-2.3, -1.35)
                policy.adapt_log_std.data.clamp_(-2.3, -1.40)

                with torch.no_grad():
                    kl = 0.5 * ((old_lp0[idx] - lp0).mean().abs() + (old_lp1[idx] - lp1).mean().abs()).item()
                    kl_val = kl
                    ent_val = ent.item()
                    if kl > 0.060:
                        early_stop = True
                        break
            if early_stop:
                break

        dt_it = time.monotonic() - t_it
        mean_pr = float(np.mean(batch_pass_rates))
        mean_rw = float(np.mean(batch_rews))
        std_mean = float(torch.exp(policy.cont_log_std).mean().item())
        print(f"PPO iter {it:03d} | train_pass={mean_pr*100:5.1f}% | rew={mean_rw:5.2f} | "
              f"std={std_mean:.3f} | kl={kl_val:.4f} | ent={ent_val:.2f} | hof={len(hof_md)} ({dt_it:.1f}s)", flush=True)

        rec = dict(iter=it, ts=time.time(), train_pass=mean_pr, train_rew=mean_rw, std=std_mean, kl=kl_val, ent=ent_val)

        # Periodic blind held-out DEV evaluation (every 3 iters or last iter)
        if it % 3 == 0 or (not continuous and it == start_iter + ppo_iters):
            ev_ex = run_eval_fold(dev_cs_raw, policy, surf_net, device, task_id=0, label=f"DEV-it{it:03d}")
            ev_un = run_eval_fold(dev_unpack_raw, policy, surf_net, device, task_id=1, label=f"DEV-it{it:03d}")
            rec["dev_ex"] = ev_ex
            rec["dev_un"] = ev_un
            # Promote strictly on blind held-out DEV pass rate (weighted 0.8 examine + 0.2 unpack)
            comb = score(ev_ex, ev_un)
            if comb > best_dev_pass:
                best_dev_pass = comb
                save_checkpoint(dict(state_dict=policy.state_dict(), iter=it, best_dev_pass=best_dev_pass, eval_ex=ev_ex, eval_un=ev_un), best_path)
                print(f"  >>> PROMOTED NEW BEST POLICY: dev_examine={ev_ex['pass_rate']*100:.1f}%, dev_unpack={ev_un['pass_rate']*100:.1f}%!", flush=True)

        save_checkpoint(dict(state_dict=policy.state_dict(), iter=it, best_dev_pass=best_dev_pass), latest_path)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def main(args=None):
    if args is None:
        args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_paths, dev_paths = discover_folds()
    if args.resume:
        import odd20
        checked_folds(train_paths, dev_paths, set(odd20.DEV))
    print(f"Found {len(train_paths)} unique training folds, {len(dev_paths)} blind dev folds (with odd20.DEV). Device={device}", flush=True)
    assert len(train_paths) >= 4 and len(dev_paths) >= 1

    surf_net = None
    surf_path = CKPT_DIR / "surface_selector.pt"
    if args.stage in ("surface", "both") or not surf_path.exists():
        # Keep the blind fold out of surface selection in resumed PPO rounds.
        fit, validation = (train_paths[:-2], train_paths[-2:]) if args.resume else (train_paths, dev_paths)
        surf_net = train_surface_selector(fit, validation, device, n_train_folds=args.surface_folds)
    else:
        surf_net = SurfaceSelectorNet(VEC_DIM).to(device)
        ck = torch.load(surf_path, map_location=device, weights_only=False)
        surf_net.load_state_dict(ck["state_dict"])
        surf_net.eval()
        print(f"Loaded SurfaceSelectorNet from {surf_path}", flush=True)

    if args.stage in ("ppo", "both"):
        train_ppo(train_paths, dev_paths, surf_net, device, bc_folds=args.bc_folds, ppo_iters=args.ppo_iters, continuous=args.continuous, resume=args.resume)


if __name__ == "__main__":
    main(cli_args)
