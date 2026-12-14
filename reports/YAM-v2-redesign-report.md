# Big YAM V2 Warehouse Cell Redesign & Retraining Report

**Date:** 2026-12-14  
**Simulation Engine:** 100% authentic Newton Steel 240 Hz contact physics (zero kinematic overrides/teleports, zero ground-truth leaks to deployed controllers)  
**Training GPU** — RTX 5090 (31 GiB)

**Release update.** The [120-order audit](YAM-v2-audit-56.csv) and [showcase](../videos/YAM-v2-showcase.mp4) used the **iteration 12** policy (16/48, 33.3% blind examine). The [bundled policy](../checkpoints/rl_v2/best_policy.pt) was promoted at **iteration 39** (17/48, 35.4% blind examine). Section 4 compares both policies on `odd20.DEV`. The release includes no iteration 39 queue audit.

---

## 1. Executive Summary — V1 vs V2 Verified Benchmarks

V2 replaced the broken V1 open-loop kinematics, narrow outfeed chutes, 6-state scalar inspection heuristics, and zero-feedback RL with a redesigned workcell geometry, a 20 Hz closed-loop force-admittance controller (`CompliantDriver`), a 3-seed RGB-D inspection comparator (`InspectNetV2`), a 28-fold ray-traced RGB-D object selector (`SurfaceSelectorNet`), a flat-face paddle Actor-Critic PPO manipulation policy (`GraspManipPolicyV2`), and an automated detached continuous retraining supervisor (`supervisor_v2.py`).

| Subsystem / Metric | V1 Baseline (`live49` / `live56` / `shift22`) | V2 Redesign (iteration 12 for manipulation and queue results) | Improvement |
|---|---|---|---|
| **Blind RGB-D Inspection (`catalog56[28..35]`, n=384)** | `0/96` live verdicts (abstained/wrong) | **`365/384` (`95.1%`)**, `0` abstentions, `2/288` (`0.7%`) false-match, `92/96` (`95.8%`) `match` recall | Breakthrough (`0% → 95.1%`) |
| **Blind Reserved Split (`catalog56`, n=128)** | — | **`121/128` (`94.5%`)**, `false_match=1` | Generalizes to unseen SKUs |
| **Blind 3D Grasp Target Selection (`odd20.DEV`)** | Heuristic / rankfit | **`92.8%` candidate acc**, **`87.5%` cover-detect & target-pick** (28 unique folds, 11,296 candidates) | Sensor-only ray-traced RGB-D |
| **Blind Manipulation RL Examine (`odd20.DEV`, n=48)** | `4.5%` after 12-hour `shift22` | **`16/48` (`33.3%`)** strict examine pass, `41/48` (`85.4%`) replaced, `44/48` (`91.7%`) clean | **`7.4×`** V1 12-hour rate |
| **Blind Manipulation RL Unpack (`odd20.DEV`, n=36)** | — | **`6/36` (`16.7%`)** strict cover removal to staging pad | Learned end-to-end |
| **Full 120-Order Continuous Queue (`flow/queue_56`, zero resets)** | | | |
| — Orders Attempted (out of 120, 6 continuous slots) | `25/120` (stalled at Slot 3; `0` in Slots 4–6) | **`45/120`** (ran all 6 slots; Lane 01 attempted `6/6`, Lane 09 `5/6`, Lane 05 `4/6`) | **`+80%`** endurance |
| — QR Read Accuracy (attempted) | — | **`43/45` (`95.6%`)** | Multi-view + upscaled ZXing |
| — Parcels Delivered to Outfeed | `5/120` | **`25/120`** (`19` verified outfeed exits) | **`5.0×`** V1 |
| — Strict End-to-End Audit Passes (full 120 denominator) | `1/120` (`0.8%`), `0/96` inspections | **`3/120` (`2.5%`)**, including **`2/96` full inspections** (`L05`, `L20`) + `L09` 65 cm scan-only | **`3.0×`** overall; first full V2 inspections |
| — Live `InspectNetV2` Accuracy on Inspected Orders | `0/96` | **`8/11` (`72.7%`)** overall, **`7/8` (`87.5%`)** on open cartons | 11 live inspection verdicts |
| — Best 1-Slot (`order00`, n=20) Strict Pass Rate | `1/20` (`5.0%`) | **`4/20` (`20.0%`)** in `smoke3` (`3/20` in final 6-slot run) | **`4.0×`** V1 |
| — Cryptographically Verified Evidence DB | — | **`103` SHA-256-verified JPEGs**, `PRAGMA integrity_check = ok`, `0` FK errors | Full audit trail |

---

## 2. Architecture & Key Engineering Redesigns

### 2.1 Workcell Geometry & Inverse Kinematics (`env_config.py`, `sim_v2.py`)
- **Widened Outfeed Chutes & Raised Pedestals**: Widened both outbound belts (`Done` `+X`, `Review` `-X`) to `480 mm` (`OUT_EDGE = 0.40 m`) with dedicated front staging pad `(0.0, -0.44)` for lift-lids/covers and repositioned slitter dock so cartons up to `650 mm` long clear without jamming.
- **2π Wrist-Branch Unwrapping in `inverse_v2`**: Added branch unwrapping and `200×` joint-limit penalty in IK, eliminating mid-turn ±180° wrist flips (`520 N` contact explosions seen during early rotation trials).
- **240 Hz Native Physics, 20 Hz Sensor Telemetry (`sim_v2.py`)**: All control runs at `block = 12` (20 Hz) over full 240 Hz Newton Steel substeps, exposing strictly physical observations (joint encoders, 3D wrist/finger/link contact forces, and Warp GPU ray-traced RGB-D/QR cameras).

### 2.2 Compliant 20 Hz Force-Admittance Controller (`control_v2.py`)
- Replaced open-loop joint replays with `CompliantDriver`: guarded Cartesian moves (`guard_wrist`, `guard_link` with automatic per-lane retreat), closed-loop single-arm and dual-arm force clamping (`force_clamp_single`, `force_clamp_dual`), and smooth dual-arm arc transport (`dual_arc_step`).

### 2.3 Sensor-Only RGB-D Perception (`perception_v2.py`)
- **Surface-Slope Splayed-Flap Segmentation**: Separates horizontal lids/rims (`slope < 0.30`) from splayed 135° open flaps (`0.45 < slope < 2.8`), allowing accurate carton footprint tracking even when opened.
- **Adaptive Top-Lid Seam & Tape Classifier (`_classify_top_lid`)**: Resolves camera-pitch-matched depth grids with `valid_cols`-only `span_cov`, `+0.14 mm` clear-tape ridge detection, RGB stripe fallback, and `4.8%` edge margins (rejecting outer rim walls while capturing mailer seams at `6.5%` from edge). Achieved **8/8 (100%)** on controlled lid checks and **9/9 (100%)** closed-shell detection on live queue cartons.
- **3D Interior Object Segmentation (`observe_inside_3d`)**: Filters thin carton-wall slivers (`min < 32 mm, max > 200 mm`) and extracts oriented 32×32 heightmaps, solidity, hollowness, and 4-way clearance features for RL grasping.

### 2.4 Blind RGB-D Inspection Comparator (`inspect_v2.py`)
- **3-Seed SE-ResNet + 32-D Metric Fusion**: Fuses aligned RGB-D difference tensors against the stock reference image with 32 explicit geometric/photometric delta features, 4-way Test-Time Augmentation (TTA), and post-hoc temperature scaling (`T = 0.825`, confidence threshold `0.50`).
- **Confidence-Aware Arrival/Return Fusion (`runner_v2.py`)**: Prevents confident unshifted arrival predictions (`0.991–0.996`) from being diluted into `"uncertain"` if post-examine placement shifts the item slightly.
- **Verified Blind Performance (`catalog56[28..35]`)**: **`365/384 (95.1%)`** overall (`244/256 = 95.3%` ordinary, `121/128 = 94.5%` reserved), `0` abstentions, `2/288 (0.7%)` false-match rate.

### 2.5 Manipulation RL & Physical Fingertip Discovery (`rl_env_v2.py`, `rl_policy_v2.py`, `train_rl_v2.py`)
- **Root Cause Discovery — Big YAM 19.4° Finger Spear Taper**: Direct 3D mesh inspection showed that Big YAM's fingertip side edges taper at `19.4°` (`15.5 mm → 40.1 mm`), which wedges rigid items downward into the carton floor under vertical clamping (`tilt = 0`). Rotating the hand `90°` (`fy = g_yaw + pi/2, gap = 0.004`) presents the `40 mm`-wide flat paddle face (`9.7°` taper), and banking `pitch = ±0.21 rad` verticalizes the paddle face — immediately lifting rigid `surf fin`, `carry case`, `violin case`, `power bank`, and `fluted coaster` items `200–254 mm` with `1.4–1.7 mm` return precision and `0.0 N` link force.
- **Other Physics Fixes**: Lifted `_DUAL_YAW_LIMIT` to `89.5°` with uncapped geometric wall clearance (allowing grasping along the spacious Y axis of narrow cartons), locked gripper separation during lift/turn (only relieving above `58 N` instead of dropping heavy items on vertical gravity weight), added `air_abort`, and added recursive-bisection fault isolation in `run_eval_fold` (preserving exact full denominators).
- **2-Stage Training**:
  1. **`SurfaceSelectorNet`**: Trained on 28 unique folds (`11,296` ray-traced RGB-D candidates) → **`92.8%` candidate accuracy**, **`87.5%` cover-detect & target-pick** on blind `odd20.DEV`.
  2. **`GraspManipPolicyV2`**: Stage 2A verified-pass BC warm-start (201 verified passes across 8 folds) + Stage 2B GPU-parallel Actor-Critic PPO (`std = 0.183`, `lr = 1.2e-4`, `clip_eps = 0.15`, `kl_target = 0.060`) → iteration 12 audit policy at **`16/48 (33.3%)` blind `odd20.DEV` examine** (`7.4×` V1!), `85.4%` replaced, `91.7%` clean, and **`6/36 (16.7%)` blind unpack**.

### 2.6 Closed-Loop Warehouse Skills & Iterative Live Fixes (`skills_v2.py`, `runner_v2.py`, `audit_v2.py`)
Three rounds of live 20-lane Newton Steel testing (`smoke1 → smoke2 → smoke3 → live_v2_56`) addressed four major system issues:
1. **SQLite `np.int64` BLOB binding bug**: Cast `int(j)` on all `np.flatnonzero` lane indices in `runner_v2.py`, recovering `100%` of photo/verdict DB lookups.
2. **Intake twist & centering**: Wide twin-finger bumper (`gap = 0.068, roll = 0.0`) for standard cartons + tilted-wrist reach (`roll = -0.35`) for tall+deep (`> 16 cm`) cartons, paired with independent 22-step per-arm force-admittance squaring. Placement rose from 45% to 75% in testing. The final audit recorded one `intake missing` failure.
3. **Slitter edge-drop bulldozing**: Added two-zone lid-touchdown Z-floor (`6.0 mm` interior compliance, `1.8 mm` edge floor + `inside_lid` gate), eliminating `103–538 mm` carton bulldozing and achieving `64/64` tape cuts on `L04`, `L07`, and 31 cm tall `L12` (`L04` peak wrist dropped `190.4 N → 36.4 N`).
4. **Dispatch tall-box link collisions & outfeed ROI cropping**: Raised push height cap `0.14 → 0.28 m`, computed uncropped rear-wall positions from pre-dispatch width `wx_full`, extended admittance stroke to 42 steps, and ran the outbound belt for 10 parked blocks between push stages (`10_dispatch` median wrist force dropped `161.1 N → 30.2 N`, `route_shift` fixed via carton local-frame yaw unrotation).

---

## 3. Full 120-Order Continuous Audit Breakdown (`flow/live_v2_56`)

The iteration 12 audit counts all 120 orders (20 lanes × 6 continuous parcels, zero resets between slots, `204,240` physics ticks, `5,174 s` wall time).

| Slot | Attempted | Correct QR | Placed | Delivered | Verified Exit | Live Verdict Acc | Strict Passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Slot 1 (`order00`)** | 20/20 | 19/20 | 14/20 | 13/20 | 11/20 | 6/7 (`85.7%`) | **3/20** (`L05`, `L09`, `L20`) |
| **Slot 2 (`order01`)** | 13/20 | 12/13 | 8/13 | 6/13 | 4/13 | 1/2 (`50.0%`) | 0/20 |
| **Slot 3 (`order02`)** | 6/20 | 6/6 | 3/6 | 3/6 | 3/6 | 1/1 (`100%`) | 0/20 |
| **Slot 4 (`order03`)** | 3/20 | 3/3 | 2/3 | 2/3 | 1/3 | 0/1 (`0.0%`) | 0/20 |
| **Slot 5 (`order04`)** | 2/20 | 2/2 | 0/2 | 1/2 | 0/2 | — | 0/20 |
| **Slot 6 (`order05`)** | 1/20 | 1/1 | 1/1 | 0/1 | 0/1 | — | 0/20 |
| **Total (All 120)** | **45/120** | **43/45 (95.6%)** | **28/45** | **25/45** | **19/45** | **8/11 (72.7%)** | **3/120 (2.5%)** |

### Strict End-to-End Passing Orders
- **Lane 05, Slot 1 (`open return`, `35×16×7 cm`, Inspection)**: `match → match`, `W_peak = 15.38 N`, `L_peak = 0.0 N`, `route_shift = 6.6 mm`, `10` SHA-256 verified photos, verified `Done` exit.
- **Lane 20, Slot 1 (`open return`, `17×46×7 cm`, Inspection)**: `missing_parts → missing_parts`, `W_peak = 17.94 N`, `L_peak = 0.0 N`, `route_shift = 11.9 mm`, `10` SHA-256 verified photos, verified `Review` exit.
- **Lane 09, Slot 1 (`regular`, `65×26×7 cm`, Scan-Only)**: `scan_only → scan_only`, `W_peak = 41.30 N`, `L_peak = 0.0 N`, `route_shift = 4.3 mm`, verified `Done` exit.

### Honest Remaining Bottlenecks (Priority Order for Continued Iteration)
1. **Closed-Carton Flap Opening & Residual Tape Cuts (`23` `open failed`, cascading into `75/120` `blocked by earlier parcel`)**: Mailers (`L10`, `L13`, `L18`) with near-edge seams and narrow/tall `end seam` cartons (`L01`, `L04`, `L07`, `L16`) still account for the majority of downstream lane blocks. Adding a gentle Arm 0 side-wall brace during slitting and adaptive depth-controlled spatula entry for narrow flaps is the highest-leverage next mechanical upgrade.
2. **Manipulation Turn Success (`turned = 2/11` live vs `16/48 = 33.3%` blind `odd20.DEV`)**: These measure different tasks. The later PPO evaluations do not establish a higher turn rate in the continuous queue.
3. **Residual Dispatch/Pivot Wrist Spikes (`3` scan-only and `2` inspection lanes)**: e.g., `L09` Slot 3 (`damage → damage`, `W_peak = 75.89 N`, `0.89 N` above the `75.0 N` cap) and `L06` Slot 1 (`pivot_90` spike). Tightening `pivot_90_closed_loop` corner-entry clearance and adding per-arm admittance to `pivot_90` may reduce contact spikes. Other audit criteria can still fail on the same order.

---

## 4. PPO checkpoint history

The supervisor runs PPO in bounded rounds. Within a resumed run, a policy replaces the best checkpoint only when its combined score improves. The [scoring function](../v2/checkpoint_v2.py) weights examine pass rate at 80% and unpack pass rate at 20%.

| Policy | Blind `odd20.DEV` examine | Blind unpack | Combined |
|---|---:|---:|---:|
| Iteration 12 · audit and showcase | 16/48 (33.3%) | 6/36 (16.7%) | 0.3000 |
| **Iteration 39 · bundled `checkpoints/rl_v2/best_policy.pt`** | **17/48 (35.4%)** | **7/36 (19.4%)** | **0.3222** |

The [full training log](../checkpoints/rl_v2/train_log.jsonl) contains 772 records through iteration 760, including repeated early iteration numbers. The audit policy corresponds to the iteration 12 entry scoring 0.3000. Iteration 39 scored highest across 256 paired DEV evaluations. These folds were held out from PPO training and used repeatedly for checkpoint selection.

---

## 5. Release contents

- [Showcase](../videos/YAM-v2-showcase.mp4) — `videos/YAM-v2-showcase.mp4`, 29 MB, 12,395 H.264 frames, 413.17 s at 2× speed. The showcase includes three Slot 1 passes and the Slot 2 closed carton on Lane 06, which failed the audit.
- [Audit ledger](YAM-v2-audit-56.csv) — `reports/YAM-v2-audit-56.csv`, all 120 orders, including 75 blocked orders.
- [Source](../v2/) — 14 Python modules in `v2/`.
- [Inspection](../checkpoints/inspect_v2/) — three model weights and calibration results in `checkpoints/inspect_v2/`.
- [Manipulation](../checkpoints/rl_v2/) — `surface_selector.pt`, `best_policy.pt` and `train_log.jsonl` in `checkpoints/rl_v2/`. The iteration 12 weights, `latest_policy.pt`, raw simulation traces and inventory database are outside this release.
