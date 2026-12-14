# Big YAM V2 · Three-arm warehouse cell

Two work arms and an intake arm process parcels on a roller table. The cell scans each carton, opens and inspects returns when required, then routes parcels to **Done** or **Review**. The simulation uses 100% authentic Newton Steel contact physics at **240 Hz**, with zero kinematic overrides and zero ground-truth leaks to deployed controllers. Training rewards and offline audits can use simulator state.

**V2 delivered 25 of 120 orders. Three passed every audit check.** The continuous run covered 20 lanes with six parcels each and no resets between slots. Carton opening remained the main bottleneck, with 23 opening failures. Earlier parcels blocked 75 orders, all counted in the denominator.

## Showcase

[Watch the multi-view showcase](videos/YAM-v2-showcase.mp4) · 29 MB · 1080p H.264 · 12,395 frames · 413 s at 2× speed

The **iteration 12** run shows two inspections (`L05:1 PASS`, `L20:1 PASS`), a 65 cm scan-only carton (`L09:1 PASS`) and a continuous Slot 2 closed carton (`L06:2`) that failed the audit.

## V1 vs V2

| Measure | V1 baseline | V2 | Evaluation |
|---|---:|---:|---|
| RGB-D inspection | — | 365/384 (95.1%) | Blind comparator test |
| Reserved product families | — | 121/128 (94.5%) | Subset of the 384 blind pairs |
| Blind examine | 4.5% after 12 h | 16/48 (33.3%) → **17/48 (35.4%)** | Iteration 12 → 39 |
| Blind unpack | — | 6/36 (16.7%) → **7/36 (19.4%)** | Iteration 12 → 39 |
| Orders attempted | 25/120 | 45/120 | Iteration 12 queue |
| Correct QR reads | — | 43/45 (95.6%) | Attempted orders |
| Delivered to outfeed | 5/120 | 25/120 | 19 verified exits in V2 |
| Strict inspection passes | 0/96 | 2/96 | Inspection orders |
| Strict end-to-end passes | 1/120 (0.8%) | **3/120 (2.5%)** | All orders, including blocked lanes |

The [redesign report](reports/YAM-v2-redesign-report.md) gives the V1 baselines and trial conditions. The [inspection config](checkpoints/inspect_v2/config.json) records zero abstentions and two false matches in 288 non-matches. In the [iteration 12 queue audit](reports/YAM-v2-audit-56.csv), 8 of 11 inspection verdicts were correct. A strict pass also requires successful physical handling, evidence and routing.

The [bundled policy](checkpoints/rl_v2/best_policy.pt) scored **0.3222** on blind `odd20.DEV` at PPO iteration 39, up from 0.3000 at iteration 12. The score weights examine at 80% and unpack at 20%. The [training log](checkpoints/rl_v2/train_log.jsonl) runs through iteration 760. Iteration 39 had the highest score across 256 paired evaluations. The audit and video cover iteration 12 only.

## Engineering highlights

- **Grasp geometry.** The Big YAM finger edges taper by 19.4° and can wedge items downward. Rotating the gripper 90° presents the broad, flat paddle face for lifting.
- **Force control.** A 20 Hz admittance loop adjusts motion and grip from measured forces every 12 physics steps.
- **Perception.** Four-camera QR scanning retries cropped, upscaled views. A three-seed SE-ResNet compares aligned RGB-D observations with stock images and 32 geometry and color features.
- **Manipulation.** A surface selector picks a cover or product. A continuous PPO supervisor runs bounded training rounds and promotes improvements on the combined score.

## Repository layout

| Directory | Contents |
|---|---|
| [v2/](v2/) | Simulation, control, perception, training, queue runner, audit and rendering |
| [checkpoints/](checkpoints/) | Inspection ensemble and calibration, surface selector, iteration 39 policy and PPO log |
| [reports/](reports/) | Redesign report, V2 audit ledger and historical queue comparison |
| [videos/](videos/) | Iteration 12 showcase |

## Run with the external simulator

Simulation requires a compatible Newton Steel / Isaac Sim / Warp environment, CUDA, PyTorch, NumPy, SciPy, OpenCV and ZXing-C++. The original cell modules and assets (`flow/`, `relay/`, `varied/`), queue catalog and training folds are external. This release includes results and weights but omits raw traces and the inventory database.

Run from the repository root with those dependencies available. Set `YAM_CELL_ROOT` to the absolute cell workspace if it lives elsewhere. It defaults to the parent of `v2/`. It supplies the `v2/`, `flow/`, `relay/` and `varied/` import paths and the inspection training catalogs under `varied/`.

The runner defaults to `v2/checkpoints/` relative to the working directory. Pass these three overrides to use the release weights under **`checkpoints/`**. Choose a fresh output directory because the runner replaces its inventory database.

```bash
export YAM_CELL_ROOT="${YAM_CELL_ROOT:-$PWD}"
catalog="$YAM_CELL_ROOT/flow/queue_56"
run="flow/live_iter39"
python3 v2/runner_v2.py --catalog "$catalog" --out "$run" \
  --inspect-dir checkpoints/inspect_v2 \
  --surf-ckpt checkpoints/rl_v2/surface_selector.pt \
  --rl-ckpt checkpoints/rl_v2/best_policy.pt

python3 v2/audit_v2.py --catalog "$catalog" --run "$run" --out "$run/audit.csv"
```

`YAM_CELL_ROOT` does not redirect runner weights or PPO outputs. For training, use a full cell workspace with `varied/cycle*_input/` folds in the working directory.

- `inspect_v2.py` writes to `$YAM_CELL_ROOT/v2/checkpoints/inspect_v2/` by default. Its optional first argument selects another output directory.
- `train_rl_v2.py` writes to `v2/checkpoints/rl_v2/` relative to the working directory. `supervisor_v2.py` runs from the parent of its own `v2/` directory and uses that same layout. Resuming an existing best policy under the supervisor requires its matching `latest_policy.pt`, which is absent from this release.

```bash
python3 v2/train_rl_v2.py --help
python3 v2/supervisor_v2.py --help
```
