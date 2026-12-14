"""V2 Deep Multi-Scale Aligned RGB-D Visual Inspection Comparator.
Replaces V1's 14-token hand-engineered histogram transformer and removes the stale compare01 veto
that capped true-match recall at 56%.

Inputs at inference: ONLY stock reference RGB-D (384x384) + observed RGB-D (384x384).
Zero simulator state, object IDs, or ground-truth poses ever enter inference.
"""
import os, sys, json, time, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

cv2.setNumThreads(1)
ROOT = Path(os.environ.get("YAM_CELL_ROOT", Path(__file__).resolve().parent.parent))
NAMES = ["match", "mismatch", "damage", "missing_parts"]


def _signals(rgb, depth_u16):
    """Convert raw uint8 RGB + uint16 depth (10000=1m, cam z=1.10m) to normalized channels + metric height."""
    rf = rgb.astype(np.float32) / 255.0
    mag = np.sqrt((rf * rf).sum(axis=2, keepdims=True))
    chroma = rf / (mag + 0.04)
    z = np.clip(1.10 - depth_u16.astype(np.float32) * 1e-4, -0.05, 0.55)
    return rf, chroma, mag[:, :, 0], z


def _estimate_floor_z(z_obs):
    """Estimate carton interior floor height in observed frame (typically 8-10 mm above table z=0)."""
    vis = z_obs[(z_obs >= 0.004) & (z_obs <= 0.015)]
    if len(vis) < 120:
        return 0.0085
    bins = np.bincount(np.rint(vis * 2000.0).astype(int), minlength=40)
    k = int(bins.argmax())
    return float(k / 2000.0) if bins[k] >= 80 else 0.0085


def align_and_extract(ref_rgb, ref_d16, obs_rgb, obs_d16, crop_size=96):
    """Align observed RGB-D into canonical stock reference frame via multi-angle template matching,
    then extract an aligned (12, crop_size, crop_size) spatial tensor + (32,) metric feature vector.
    """
    ref_rf, ref_ch, ref_mag, ref_z = _signals(ref_rgb, ref_d16)
    obs_rf, obs_ch, obs_mag, obs_z = _signals(obs_rgb, obs_d16)

    floor_ref = 0.0080
    floor_obs = _estimate_floor_z(obs_z)
    rz = np.maximum(0.0, ref_z - floor_ref)
    oz = np.maximum(0.0, obs_z - floor_obs)

    ref_fg = rz > 0.0025
    if ref_fg.sum() < 16:
        return np.zeros((12, crop_size, crop_size), np.float32), np.zeros(32, np.float32), False

    ref_h = float(np.percentile(rz[ref_fg], 99.5))
    ref_h = max(ref_h, 0.008)

    # Downsample to 96x96 for fast 360-deg planar alignment
    n = 96
    c = n * 0.5 - 0.5
    s_ref = np.dstack([ref_ch, ref_mag * 0.50, np.clip(rz / ref_h, 0.0, 1.5) * 2.2]).astype(np.float32)
    s_obs = np.dstack([obs_ch, obs_mag * 0.50, np.clip(oz / ref_h, 0.0, 1.5) * 2.2]).astype(np.float32)
    a = cv2.resize(s_ref, (n, n), interpolation=cv2.INTER_AREA)
    b = cv2.resize(s_obs, (n, n), interpolation=cv2.INTER_AREA)
    mask_a = cv2.resize(ref_fg.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    b_sq = np.sum(b * b, axis=2)

    def eval_angles(angle_list):
        out = []
        for ang in angle_list:
            M = cv2.getRotationMatrix2D((c, c), float(ang), 1.0)
            m = cv2.warpAffine(mask_a, M, (n, n))
            ys, xs = np.where(m > 0.40)
            if len(xs) < 6:
                continue
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            wgt = (m[y0:y1, x0:x1] ** 2).astype(np.float32)
            wsum = max(1.0, float(wgt.sum()))
            tmpl = cv2.warpAffine(a, M, (n, n))[y0:y1, x0:x1]
            sc = cv2.matchTemplate(b_sq, wgt, cv2.TM_CCORR)
            sc -= 2.0 * cv2.matchTemplate(b, tmpl * wgt[:, :, None], cv2.TM_CCORR)
            sc += float((tmpl * tmpl * wgt[:, :, None]).sum())
            sc /= wsum
            py, px = np.mgrid[:sc.shape[0], :sc.shape[1]]
            sc += 1.2e-5 * ((px - x0) ** 2 + (py - y0) ** 2)
            val, _, loc, _ = cv2.minMaxLoc(sc)
            dx = (loc[0] - x0) * (384.0 / n)
            dy = (loc[1] - y0) * (384.0 / n)
            out.append((float(val), float(ang), float(dx), float(dy)))
        return out

    coarse = eval_angles(range(-180, 180, 10))
    if not coarse:
        return np.zeros((12, crop_size, crop_size), np.float32), np.zeros(32, np.float32), False
    coarse.sort(key=lambda t: t[0])
    # Refine around top-2 distinct orientations (handles 180-deg near-symmetric shapes!)
    top_angs = [coarse[0][1]]
    for item in coarse[1:]:
        if abs(((item[1] - top_angs[0] + 180) % 360) - 180) > 25:
            top_angs.append(item[1])
            break
    fine_list = []
    for ba in top_angs:
        fine_list.extend([ba + off for off in (-6, -3, 0, 3, 6)])
    fine = eval_angles(fine_list)
    best_val, best_ang, dx, dy = min(fine + coarse[:1], key=lambda t: t[0])

    # Inverse warp obs into canonical ref coordinates:
    # Template warp rotated ref by +best_ang around center (191.5,191.5) then shifted by (+dx, +dy) onto obs.
    # So obs_aligned(x_ref) = obs(R(+best_ang)*(x_ref - c) + c + (dx, dy))
    # cv2.warpAffine with WARP_INVERSE_MAP maps dst(x_ref) <- src(M * x_ref)
    M_full = cv2.getRotationMatrix2D((191.5, 191.5), best_ang, 1.0)
    M_full[0, 2] += dx
    M_full[1, 2] += dy
    obs_rgb_al = cv2.warpAffine(obs_rf, M_full, (384, 384), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
    obs_z_al = cv2.warpAffine(oz, M_full, (384, 384), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)

    # Fine +-2 pixel shift refinement in full 384x384 resolution
    ys_r, xs_r = np.where(ref_fg)
    ry0, ry1 = int(ys_r.min()), int(ys_r.max()) + 1
    rx0, rx1 = int(xs_r.min()), int(xs_r.max()) + 1
    sub_mask = ref_fg[ry0:ry1, rx0:rx1]
    ref_z_sub = rz[ry0:ry1, rx0:rx1][sub_mask]
    ref_ch_sub = ref_ch[ry0:ry1, rx0:rx1][sub_mask]
    best_sh = (0, 0)
    best_err = 1e9
    for sy in (-2, 0, 2):
        for sx in (-2, 0, 2):
            y0s, y1s = ry0 + sy, ry1 + sy
            x0s, x1s = rx0 + sx, rx1 + sx
            if y0s < 0 or x0s < 0 or y1s > 384 or x1s > 384:
                continue
            oz_s = obs_z_al[y0s:y1s, x0s:x1s][sub_mask]
            oc_s = obs_rgb_al[y0s:y1s, x0s:x1s][sub_mask]
            om_s = np.sqrt((oc_s * oc_s).sum(axis=-1, keepdims=True)) + 0.04
            och_s = oc_s / om_s
            err = float(np.mean(np.abs(oz_s - ref_z_sub) / ref_h * 2.0 + np.linalg.norm(och_s - ref_ch_sub, axis=-1)))
            if err < best_err:
                best_err = err
                best_sh = (sx, sy)
    if best_sh != (0, 0):
        M_sh = np.float32([[1, 0, -best_sh[0]], [0, 1, -best_sh[1]]])
        obs_rgb_al = cv2.warpAffine(obs_rgb_al, M_sh, (384, 384), flags=cv2.INTER_LINEAR, borderValue=0)
        obs_z_al = cv2.warpAffine(obs_z_al, M_sh, (384, 384), flags=cv2.INTER_LINEAR, borderValue=0)

    # Brightness-match observed RGB to reference RGB using median luminance ratio inside ref_fg
    obs_mag_al = np.sqrt((obs_rgb_al * obs_rgb_al).sum(axis=2))
    obs_ch_al = obs_rgb_al / (obs_mag_al[:, :, None] + 0.04)
    lum_ratio = float(np.median(ref_mag[ref_fg]) / max(0.05, float(np.median(obs_mag_al[ref_fg]))))
    lum_ratio = float(np.clip(lum_ratio, 0.55, 1.85))
    obs_rgb_norm = np.clip(obs_rgb_al * lum_ratio, 0.0, 1.0)

    # Tight square crop centered on reference object with 35% context margin
    cy_r = 0.5 * (ry0 + ry1)
    cx_r = 0.5 * (rx0 + rx1)
    side = max(ry1 - ry0, rx1 - rx0, 32) * 1.35
    x_lo = int(round(cx_r - side * 0.5))
    y_lo = int(round(cy_r - side * 0.5))
    side_i = max(32, int(round(side)))

    def crop_resize(arr, is_rgb=False):
        pad_l = max(0, -x_lo)
        pad_t = max(0, -y_lo)
        pad_r = max(0, x_lo + side_i - 384)
        pad_b = max(0, y_lo + side_i - 384)
        x0c, x1c = max(0, x_lo), min(384, x_lo + side_i)
        y0c, y1c = max(0, y_lo), min(384, y_lo + side_i)
        patch = arr[y0c:y1c, x0c:x1c]
        if pad_l or pad_t or pad_r or pad_b:
            if is_rgb:
                patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            else:
                patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0.0)
        return cv2.resize(patch, (crop_size, crop_size), interpolation=cv2.INTER_AREA)

    c_ref_rgb = crop_resize(ref_rf, True)
    c_obs_rgb = crop_resize(obs_rgb_norm, True)
    c_ref_z = crop_resize(rz / ref_h, False)
    c_obs_z = crop_resize(np.clip(obs_z_al / ref_h, 0.0, 2.0), False)
    c_ref_m = (crop_resize(ref_fg.astype(np.float32), False) > 0.35).astype(np.float32)
    c_obs_m = (c_obs_z > 0.05).astype(np.float32)
    c_dz = np.clip(c_obs_z - c_ref_z, -1.5, 1.5)
    # Chroma diff
    c_ref_ch = c_ref_rgb / (np.sqrt((c_ref_rgb ** 2).sum(axis=2, keepdims=True)) + 0.04)
    c_obs_ch = c_obs_rgb / (np.sqrt((c_obs_rgb ** 2).sum(axis=2, keepdims=True)) + 0.04)
    c_dch = np.linalg.norm(c_obs_ch - c_ref_ch, axis=2)

    tensor = np.concatenate([
        c_ref_rgb.transpose(2, 0, 1),   # 0..2
        c_ref_z[None],                  # 3
        c_ref_m[None],                  # 4
        c_obs_rgb.transpose(2, 0, 1),   # 5..7
        c_obs_z[None],                  # 8
        c_dz[None],                     # 9
        c_dch[None],                    # 10
        c_obs_m[None],                  # 11
    ], axis=0).astype(np.float32)

    # Compute 32-D metric global feature vector (preserves absolute mm height scale & top-layer fault stats)
    dz_fg = obs_z_al[ref_fg] - rz[ref_fg]
    dz_rel = dz_fg / ref_h
    dch_fg = np.linalg.norm(obs_ch_al[ref_fg] - ref_ch[ref_fg], axis=-1)
    drgb_fg = np.linalg.norm(obs_rgb_norm[ref_fg] - ref_rf[ref_fg], axis=-1)
    top_m = ref_fg & (rz >= ref_h * 0.88)
    if top_m.sum() < 8:
        top_m = ref_fg
    dz_top = (obs_z_al[top_m] - rz[top_m]) / ref_h
    dch_top = np.linalg.norm(obs_ch_al[top_m] - ref_ch[top_m], axis=-1)
    obs_h_fg = float(np.percentile(obs_z_al[ref_fg], 98))
    # Ring just outside ref_fg to detect oversized / mismatched shape spilling outside ref silhouette
    dil = cv2.dilate(ref_fg.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ring = dil & (~ref_fg)
    spill = float(np.mean(obs_z_al[ring] > ref_h * 0.25)) if ring.sum() > 20 else 0.0
    # Height-slice consistency on top layer (missing_parts drops uniformly; damage drops partially with high variance!)
    q_top = np.percentile(dz_top, [10, 25, 50, 75, 90])
    q_fg = np.percentile(dz_rel, [10, 25, 50, 75, 90])
    # Top-layer spatial gradient of dz (damage has sharp jagged step edges across the top face!)
    dz_map_full = (obs_z_al - rz) / ref_h
    gx = np.abs(dz_map_full[:, 2:] - dz_map_full[:, :-2])
    gy = np.abs(dz_map_full[2:, :] - dz_map_full[:-2, :])
    gmag = np.zeros_like(dz_map_full)
    gmag[1:-1, 1:-1] = np.hypot(gx[1:-1, :], gy[:, 1:-1])
    top_edge_std = float(np.mean(gmag[top_m] > 0.08))

    meta = np.array([
        ref_h * 10.0,
        obs_h_fg * 10.0,
        obs_h_fg / ref_h,
        (obs_h_fg - ref_h) * 20.0,
        best_val,
        best_err,
        lum_ratio,
        spill,
        float((rx1 - rx0) / 384.0),
        float((ry1 - ry0) / 384.0),
        float(np.mean(np.abs(dz_fg) < 0.0025)),
        float(np.mean(np.abs(dz_fg) < 0.006)),
        float(np.mean(dz_rel < -0.05)),
        float(np.mean(dz_rel < -0.15)),
        float(np.mean(dz_rel > 0.05)),
        float(np.mean(dz_top < -0.05)),
        float(np.mean(dz_top < -0.15)),
        float(np.std(dz_top)),
        float(np.mean(dch_fg)),
        float(np.mean(dch_fg > 0.08)),
        float(np.mean(dch_top)),
        float(np.mean(drgb_fg)),
        *q_top.tolist(),   # 5 values (22..26)
        *q_fg.tolist(),    # 5 values (27..31) — wait: let's keep exact 32
    ], dtype=np.float32)
    meta = np.r_[meta[:31], top_edge_std].astype(np.float32)
    assert meta.shape == (32,)
    return tensor, meta, True


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_out, max(16, c_out // 4), 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(16, c_out // 4), c_out, 1),
            nn.Sigmoid(),
        )
        self.skip = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out)) if (stride != 1 or c_in != c_out) else nn.Identity()

    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        h = h * self.se(h)
        return F.silu(h + self.skip(x), inplace=True)


class InspectNetV2(nn.Module):
    """Multi-scale SE-ResNet + Metric Feature Fusion RGB-D Comparator."""
    def __init__(self, in_ch=12, meta_dim=32):
        super().__init__()
        self.register_buffer("meta_mean", torch.zeros(meta_dim))
        self.register_buffer("meta_std", torch.ones(meta_dim))
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 48, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.layer1 = ResBlock(48, 64, stride=2)    # 24x24
        self.layer2 = ResBlock(64, 128, stride=2)   # 12x12
        self.layer3 = ResBlock(128, 192, stride=2)  # 6x6
        self.layer4 = ResBlock(192, 256, stride=2)  # 3x3
        self.meta_net = nn.Sequential(
            nn.Linear(meta_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(256 * 2 + 96, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(192, 4),
        )

    def forward(self, img, meta):
        h = self.stem(img)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        p_avg = h.mean(dim=(2, 3))
        p_max = h.amax(dim=(2, 3))
        m_norm = ((meta - self.meta_mean) / self.meta_std).clamp(-5.0, 5.0)
        mf = self.meta_net(m_norm)
        return self.head(torch.cat([p_avg, p_max, mf], dim=1))


class ComparatorV2:
    """Inference wrapper for trained 3-seed InspectNetV2 ensemble (ZERO compare01 veto)."""
    def __init__(self, ckpt_dir, device="cuda"):
        self.ckpt_dir = Path(ckpt_dir)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.cfg = json.loads((self.ckpt_dir / "config.json").read_text())
        self.temp = float(self.cfg["temp"])
        self.confidence = float(self.cfg["confidence"])
        self.nets = []
        for name in self.cfg["weights"]:
            net = InspectNetV2().to(self.device)
            net.load_state_dict(torch.load(self.ckpt_dir / name, map_location=self.device, weights_only=True))
            net.eval()
            self.nets.append(net)

    @torch.no_grad()
    def predict(self, ref_rgb, ref_d16, obs_rgb, obs_d16):
        img, meta, ok = align_and_extract(ref_rgb, ref_d16, obs_rgb, obs_d16)
        if not ok:
            return dict(decision="uncertain", scores={k: 0.25 for k in NAMES})
        x_img = torch.from_numpy(img[None]).to(self.device)
        x_meta = torch.from_numpy(meta[None]).to(self.device)
        # 4-way dihedral TTA (original + hflip + vflip + rot180)
        logits_sum = 0.0
        for aug in range(4):
            xi = x_img
            if aug == 1:
                xi = torch.flip(xi, [3])
            elif aug == 2:
                xi = torch.flip(xi, [2])
            elif aug == 3:
                xi = torch.flip(xi, [2, 3])
            for net in self.nets:
                logits_sum = logits_sum + net(xi, x_meta)
        logits = logits_sum / (4.0 * len(self.nets))
        probs = F.softmax(logits / self.temp, dim=1)[0].cpu().numpy()
        best_i = int(probs.argmax())
        dec = NAMES[best_i] if probs[best_i] >= self.confidence else "uncertain"
        return dict(decision=dec, scores={k: float(probs[i]) for i, k in enumerate(NAMES)})


# ==============================================================================
# Dataset Builder & GPU Training on catalog39 + catalog56
# ==============================================================================

def _process_batch_file(args):
    batch_dir, is_held_default = args
    batch_dir = Path(batch_dir)
    pairs = json.loads((batch_dir / "pairs.json").read_text())
    with np.load(batch_dir / "frames.npz") as f:
        rgbs = f["rgb"]
        deps = f["depth"]
    imgs, metas, labels, valids, helds = [], [], [], [], []
    for i, row in enumerate(pairs):
        im, mt, ok = align_and_extract(rgbs[i, 0], deps[i, 0], rgbs[i, 1], deps[i, 1])
        imgs.append(im)
        metas.append(mt)
        labels.append(NAMES.index(row["condition"]))
        valids.append(ok)
        helds.append(bool(row.get("held", is_held_default)))
    return np.stack(imgs), np.stack(metas), np.array(labels, np.int64), np.array(valids, bool), np.array(helds, bool)


def load_or_build_dataset(cache_path):
    cache_path = Path(cache_path)
    if cache_path.exists():
        print(f"Loading cached aligned RGB-D dataset from {cache_path}", flush=True)
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    root = ROOT / "varied"
    jobs = []
    # Exact canonical split from fit56.py so results are 100% comparable!
    # Train: catalog39[0..47] + catalog56[0..23] = 72 * 48 = 3456 pairs
    # Val:   catalog39[48..51] + catalog56[24..27] = 8 * 48 = 384 pairs
    # Dev:   catalog56[28..35] = 8 * 48 = 384 pairs (incl. 128 unseen reserved families)
    splits = {
        "train": [(root / "catalog39" / f"batch{i:02d}", False) for i in range(48)]
               + [(root / "catalog56" / f"batch{i:02d}", False) for i in range(24)],
        "val":   [(root / "catalog39" / f"batch{i:02d}", False) for i in range(48, 52)]
               + [(root / "catalog56" / f"batch{i:02d}", False) for i in range(24, 28)],
        "dev":   [(root / "catalog56" / f"batch{i:02d}", False) for i in range(28, 36)],
    }
    data = {}
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=12) as ex:
        for split_name, split_jobs in splits.items():
            res = list(ex.map(_process_batch_file, split_jobs))
            data[f"{split_name}_img"] = np.concatenate([r[0] for r in res], axis=0)
            data[f"{split_name}_meta"] = np.concatenate([r[1] for r in res], axis=0)
            data[f"{split_name}_y"] = np.concatenate([r[2] for r in res], axis=0)
            data[f"{split_name}_ok"] = np.concatenate([r[3] for r in res], axis=0)
            data[f"{split_name}_held"] = np.concatenate([r[4] for r in res], axis=0)
            print(f"Prepared {split_name}: N={len(data[split_name+'_y'])}, valid={data[split_name+'_ok'].sum()}, elapsed={time.monotonic()-t0:.1f}s", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **data)
    return data


def augment_batch(img, meta):
    """Dihedral flips/rot90 + subtle brightness/depth jitter for strong generalization to unseen product families."""
    B = img.shape[0]
    out = img.clone()
    # Random horizontal flip
    fh = torch.rand(B, device=img.device) < 0.5
    out[fh] = torch.flip(out[fh], [3])
    # Random vertical flip
    fv = torch.rand(B, device=img.device) < 0.5
    out[fv] = torch.flip(out[fv], [2])
    # Random 90-deg rotation
    rot = torch.rand(B, device=img.device) < 0.5
    out[rot] = out[rot].transpose(2, 3)
    # Mild brightness & depth sensor jitter on observed channels
    gain = 1.0 + 0.08 * torch.randn(B, 1, 1, 1, device=img.device)
    out[:, 5:8] = (out[:, 5:8] * gain).clamp(0.0, 1.0)
    z_jit = 0.015 * torch.randn(B, 1, 1, 1, device=img.device)
    out[:, 8:9] = (out[:, 8:9] + z_jit).clamp(0.0, 2.0)
    out[:, 9:10] = (out[:, 9:10] + z_jit).clamp(-1.5, 1.5)
    m_out = meta + 0.02 * torch.randn_like(meta)
    return out, m_out


def train_comparator(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_or_build_dataset(out_dir / "aligned_cache.npz")

    tr_ok = data["train_ok"]
    va_ok = data["val_ok"]
    dv_ok = data["dev_ok"]
    X_tr = torch.from_numpy(data["train_img"][tr_ok]).to(device)
    M_tr = torch.from_numpy(data["train_meta"][tr_ok]).to(device)
    Y_tr = torch.from_numpy(data["train_y"][tr_ok]).to(device)

    X_va = torch.from_numpy(data["val_img"][va_ok]).to(device)
    M_va = torch.from_numpy(data["val_meta"][va_ok]).to(device)
    Y_va = torch.from_numpy(data["val_y"][va_ok]).to(device)

    X_dv = torch.from_numpy(data["dev_img"]).to(device)
    M_dv = torch.from_numpy(data["dev_meta"]).to(device)
    Y_dv = data["dev_y"]
    H_dv = data["dev_held"]

    seeds = [202601, 202602, 202603]
    epochs = 55
    bs = 64
    nets = []
    weights = []
    for idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = InspectNetV2().to(device)
        net.meta_mean.copy_(M_tr.mean(0))
        net.meta_std.copy_(M_tr.std(0).clamp_min(1e-3))
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        best_val_loss = 1e9
        best_state = None
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(X_tr), device=device)
            for i in range(0, len(X_tr), bs):
                j = perm[i:i + bs]
                xi, mi = augment_batch(X_tr[j], M_tr[j])
                logits = net(xi, mi)
                loss = F.cross_entropy(logits, Y_tr[j], label_smoothing=0.03)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                vl = float(F.cross_entropy(net(X_va, M_va), Y_va).item())
                va_acc = float((net(X_va, M_va).argmax(1) == Y_va).float().mean().item())
            if vl < best_val_loss:
                best_val_loss = vl
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        net.eval()
        fname = f"inspect_v2_seed{idx}.pt"
        torch.save(best_state, out_dir / fname)
        weights.append(fname)
        nets.append(net)
        print(f"Seed {idx}: best_val_loss={best_val_loss:.4f}, val_acc={va_acc*100:.2f}%", flush=True)

    # Temperature calibration on validation set (with 4-way TTA)
    @torch.no_grad()
    def eval_logits(X, M):
        out = 0.0
        for aug in range(4):
            xi = X if aug == 0 else torch.flip(X, [3]) if aug == 1 else torch.flip(X, [2]) if aug == 2 else torch.flip(X, [2, 3])
            for net in nets:
                out = out + net(xi, M)
        return out / (4.0 * len(nets))

    val_logits = eval_logits(X_va, M_va)
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.5, 2.5, 81):
        nll = float(F.cross_entropy(val_logits / float(t), Y_va).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)

    # Pick confidence threshold on validation set minimizing false_match while maximizing accuracy
    val_probs = F.softmax(val_logits / best_t, dim=1).cpu().numpy()
    val_y_np = Y_va.cpu().numpy()
    best_conf = 0.55
    for conf in [0.50, 0.55, 0.60, 0.65, 0.70]:
        pred = np.where(val_probs.max(1) >= conf, val_probs.argmax(1), 4)
        fm = int(((pred == 0) & (val_y_np != 0)).sum())
        acc = float((pred == val_y_np).mean())
        unc = int((pred == 4).sum())
        print(f"  Val conf={conf:.2f}: acc={acc*100:.2f}%, wrong={int(((pred!=val_y_np)&(pred!=4)).sum())}, unc={unc}, false_match={fm}", flush=True)
        if fm <= 1 and acc > 0.90:
            best_conf = conf
            break

    # Blind held-out evaluation on exact catalog56 dev split (384 pairs, 128 unseen reserved families)
    dev_logits = eval_logits(X_dv, M_dv)
    dev_probs = F.softmax(dev_logits / best_t, dim=1).cpu().numpy()
    dev_pred = np.where(dev_probs.max(1) >= best_conf, dev_probs.argmax(1), 4)
    dev_pred[~dv_ok] = 4

    def summarize(mask, tag):
        y = Y_dv[mask]
        p = dev_pred[mask]
        n = int(len(y))
        corr = int((p == y).sum())
        unc = int((p == 4).sum())
        wrong = int(((p != y) & (p != 4)).sum())
        fm = int(((p == 0) & (y != 0)).sum())
        mat = [[int(((y == r) & (p == c)).sum()) for c in range(5)] for r in range(4)]
        print(f"HELD-OUT {tag:10s}: {corr}/{n} ({corr/n*100:.1f}%) | wrong={wrong} unc={unc} false_match={fm} | matrix={mat}", flush=True)
        return dict(n=n, correct=corr, acc=corr / n, wrong=wrong, uncertain=unc, false_match=fm, matrix=mat)

    res_all = summarize(np.ones(len(Y_dv), bool), "ALL")
    res_ord = summarize(~H_dv, "ORDINARY")
    res_res = summarize(H_dv, "RESERVED")

    cfg = dict(weights=weights, temp=best_t, confidence=best_conf, val_nll=best_nll,
               dev_all=res_all, dev_ordinary=res_ord, dev_reserved=res_res)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print("SAVED V2 Comparator to", out_dir, flush=True)


if __name__ == "__main__":
    train_comparator(sys.argv[1] if len(sys.argv) > 1 else ROOT / "v2/checkpoints/inspect_v2")
