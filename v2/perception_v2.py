"""V2 100% Sensor-Only Metric 3D RGB-D Scene Perception & QR Scanner.
Uses ONLY calibrated ray-traced Newton SensorCamera RGB-D views and zxingcpp QR decoding.
Zero simulator ground-truth poses, object IDs, or labels ever enter perception.
"""
import numpy as np
import cv2
import zxingcpp
import warp as wp
import newton as n
from newton.sensors import SensorCamera as Camera

from env_config import install_v2, DOCK_XY, STAGE_XY, OUT_NEAR, OUT_FAR, OUT_ORIGIN

cv2.setNumThreads(1)


def look_down(cx, cy, cz):
    import optic
    return optic.look([cx, cy, cz], np.array([cx, cy, 0.0]), (0.0, 1.0, 0.0))


def backproject(depth, cx, cy, cz, fov_deg, cal_offset=0.0):
    """Exact pinhole back-projection to station frame (X, Y, Z) with sensor bias calibration."""
    h, w = depth.shape
    d = depth.astype(np.float32) - cal_offset
    f = (h * 0.5) / np.tan(np.deg2rad(fov_deg * 0.5))
    xs = (np.arange(w, dtype=np.float32)[None, :] + 0.5 - w * 0.5) * d / f + cx
    ys = cy + (h * 0.5 - 0.5 - np.arange(h, dtype=np.float32)[:, None]) * d / f
    zs = cz - d
    return xs, ys, zs


def calibrate_plane(depth, cz, region_mask=None):
    """Estimate sensor depth bias from exposed tabletop plane at z=0 (expected depth == cz)."""
    d = depth.astype(np.float32)
    sub = d[region_mask] if region_mask is not None else d
    valid = sub[(sub > cz - 0.015) & (sub < cz + 0.015)]
    if len(valid) < 80:
        valid = d[(d > cz - 0.025) & (d < cz + 0.025)]
    if len(valid) < 20:
        return 0.0
    return float(np.median(valid) - cz)


def fit_rect_2d(pts):
    """Fit oriented bounding rectangle returning (cx, cy, L, W, yaw_rad) with yaw in [-pi/4, pi/4]."""
    (cx, cy), (a, b), deg = cv2.minAreaRect(pts.astype(np.float32))
    if deg < -45.0:
        a, b = b, a
        deg += 90.0
    elif deg > 45.0:
        a, b = b, a
        deg -= 90.0
    return float(cx), float(cy), float(a), float(b), float(np.deg2rad(deg))


class SceneSensor:
    """Real multi-camera RGB-D + QR sensor suite synchronized strictly via body transforms from physics."""
    def __init__(self, cs, open_only=False):
        install_v2()
        import optic, build, station
        self.cs = cs
        self.N = len(cs)
        self.open_only = open_only
        if open_only:
            b = n.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            for c in cs:
                b.begin_world(gravity=(0.0, 0.0, -9.81))
                build.arm(b, 0, True, True)
                build.arm(b, 1, True, True)
                station.table(b, c, True)
                build.carton(b, c, True)
                build.primary(b, c, True)
                for item in c["pieces"]:
                    build.extra_piece(b, c, item, True)
                b.end_world()
            rig = optic.Rig.__new__(optic.Rig)
            rig.cs = cs
            rig.current = -1
            rig.m = b.finalize()
            rig.a = rig.m.state()
            rig.camera = Camera(rig.m)
            rig.light(0)
            rig.camera.default_render_config.enable_shadows = True
            rig.camera.default_render_config.enable_textures = True
            rig.camera.default_clear_data = Camera.ClearData(clear_color=0xFFE8E6DD)
            self.rig = rig
        else:
            self.rig = optic.Rig(cs)

        self.cam_work = optic.View(self.rig, 1, 640, 480, 36.0, True)
        self.cam_close = optic.View(self.rig, 1, 960, 720, 38.0, True)
        self.cam_inspect = optic.View(self.rig, 1, 384, 384, 36.0, True)
        if not open_only:
            self.cam_line = optic.View(self.rig, 1, 640, 360, 36.0, True)
            self.cam_stage = optic.View(self.rig, 1, 480, 360, 36.0, True)
            self.cam_dock = optic.View(self.rig, 1, 480, 360, 26.0, True)
            self.cam_scan = optic.View(self.rig, 1, 2048, 1280, 34.0, False)
            self.cam_aux = optic.View(self.rig, 1, 1600, 900, 42.0, False)
            self.cam_wrist = optic.View(self.rig, 2, 640, 480, 73.0, False)
        self.cal_bias = np.zeros(self.N, dtype=float)

    def sync(self, body_q):
        self.rig.place(body_q)

    def calibrate(self, j):
        _, d = self.cam_work.get([look_down(0.0, 0.035, 1.85)], j)
        self.cal_bias[j] = calibrate_plane(d, 1.85)
        return self.cal_bias[j]

    def observe_roller(self, j):
        """Detect leftmost (next) parcel on the incoming roller conveyor using orthographic metric projection.
        Eliminates perspective side-wall overlap between tall adjacent cartons on the roller queue.
        """
        cx, cy, cz = 0.25, 0.681, 2.35
        rgb, d = self.cam_line.get([look_down(cx, cy, cz)], j)
        cal = calibrate_plane(d, cz)
        X, Y, Z = backproject(d, cx, cy, cz, 36.0, cal)
        roi = (X > -0.46) & (X < 2.05) & (Y > 0.37) & (Y < 0.99) & (Z > 0.030) & (Z < 0.48)
        if roi.sum() < 250:
            return None

        # Project into metric top-down orthographic Z-grid (5 mm cells) to eliminate parallax overlap
        res = 0.005
        x0, y0 = -0.46, 0.37
        nx = int(np.ceil((2.05 - x0) / res))
        ny = int(np.ceil((0.99 - y0) / res))
        ix = np.clip(((X[roi] - x0) / res).astype(int), 0, nx - 1)
        iy = np.clip(((Y[roi] - y0) / res).astype(int), 0, ny - 1)
        z_grid = np.zeros((ny, nx), dtype=np.float32)
        np.maximum.at(z_grid, (iy, ix), Z[roi])

        # Orthographic (X, Y) projection already eliminates perspective side-wall overlap!
        # Keep raw occ > 0.028 (do NOT erode thin 17mm open-return rims!); tiny 1-cell noise filtered by area >= 120.
        occ = (z_grid > 0.028).astype(np.uint8)
        n_cc, labs, stats, _ = cv2.connectedComponentsWithStats(occ)
        raw = []
        for k in range(1, n_cc):
            if stats[k, cv2.CC_STAT_AREA] < 120:
                continue
            ys_c, xs_c = np.where(labs == k)
            xs_m = x0 + (xs_c + 0.5) * res
            ys_m = y0 + (ys_c + 0.5) * res
            px, py, l, w, yaw = fit_rect_2d(np.stack([xs_m, ys_m], axis=1))
            h = float(np.percentile(z_grid[ys_c, xs_c], 96))
            if l < 0.11 or w < 0.11 or h < 0.035:
                continue
            raw.append(np.array([px, py, l, w, h, yaw], dtype=float))
        if not raw:
            return None
        # Filter out interior items detected inside an open-return carton
        cands = []
        for idx, b in enumerate(raw):
            contained = False
            for idx2, o in enumerate(raw):
                if idx2 != idx and o[2] * o[3] > b[2] * b[3] * 1.25:
                    if abs(b[0] - o[0]) < 0.5 * o[2] and abs(b[1] - o[1]) < 0.5 * o[3]:
                        contained = True
                        break
            if not contained:
                left_edge = b[0] - 0.5 * (abs(b[2] * np.cos(b[5])) + abs(b[3] * np.sin(b[5])))
                cands.append((left_edge, b))
        if not cands:
            return raw[0]
        cands.sort(key=lambda t: t[0])
        return cands[0][1]

    def observe_worktable_carton(self, j, expected_xy=(0.0, 0.035), known_box=None):
        """Locate the carton on the central worktable & classify shell/seam/tape purely from overhead RGB-D.
        Handles BOTH closed cartons AND open cartons with splayed 135-deg flaps via surface-slope filtering.
        """
        cx_cam, cy_cam, cz_cam = 0.0, 0.035, 2.10
        rgb, d = self.cam_work.get([look_down(cx_cam, cy_cam, cz_cam)], j)
        cal = calibrate_plane(d, cz_cam)
        self.cal_bias[j] = cal
        X, Y, Z = backproject(d, cx_cam, cy_cam, cz_cam, 36.0, cal)

        # Compute surface slope |dZ/dXY| to cleanly separate splayed open flaps (slope 0.45..2.8) from horizontal box/rim/contents
        dZx = np.abs(Z[:, 2:] - Z[:, :-2]) / np.maximum(np.abs(X[:, 2:] - X[:, :-2]), 1e-4)
        dZy = np.abs(Z[2:, :] - Z[:-2, :]) / np.maximum(np.abs(Y[2:, :] - Y[:-2, :]), 1e-4)
        slope = np.zeros_like(Z)
        slope[1:-1, 1:-1] = np.hypot(dZx[1:-1, :], dZy[:, 1:-1])

        roi = (np.abs(X) < 0.46) & (Y > -0.34) & (Y < 0.40) & (Z > 0.005) & (Z < 0.48)
        flat = roi & (slope < 0.30)
        if flat.sum() < 150:
            return None

        mask = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n_cc, labs, stats, _ = cv2.connectedComponentsWithStats(mask)
        best = None
        best_score = -1e9
        for k in range(1, n_cc):
            area = stats[k, cv2.CC_STAT_AREA]
            if area < 150:
                continue
            sel = (labs == k) & flat
            pts = np.stack([X[sel], Y[sel]], axis=1)
            px, py, l, w, yaw = fit_rect_2d(pts)
            if l < 0.12 or w < 0.12 or l > 0.86 or w > 0.74:
                continue
            dist = np.hypot(px - expected_xy[0], py - expected_xy[1])
            sc = area - dist * 12000.0
            if sc > best_score:
                best_score = sc
                best = (sel, px, py, l, w, yaw)
        if best is None:
            return None

        sel, px, py, l, w, yaw = best
        cs, sn = np.cos(yaw), np.sin(yaw)
        U = (X - px) * cs + (Y - py) * sn
        V = -(X - px) * sn + (Y - py) * cs

        # First measure top height & interior fill to distinguish closed cartons from open/splayed ones
        h_top = float(np.percentile(Z[sel], 97))
        rim = sel & (Z > h_top - 0.016) & (Z < h_top + 0.010)
        if rim.sum() > 65:
            px, py, l, w, yaw = fit_rect_2d(np.stack([X[rim], Y[rim]], axis=1))
            cs, sn = np.cos(yaw), np.sin(yaw)
            U = (X - px) * cs + (Y - py) * sn
            V = -(X - px) * sn + (Y - py) * cs
        inner = (np.abs(U) < l * 0.36) & (np.abs(V) < w * 0.36)
        fill = float(np.mean(np.abs(Z[inner] - h_top) < 0.014)) if inner.sum() > 15 else 0.0

        # A flat item can fill its own fitted rectangle even inside an open carton.
        # Look for splayed surfaces outside that rectangle before accepting a lid.
        outer_ring = ((np.abs(U) < l * 0.5 + 0.16) & (np.abs(V) < w * 0.5 + 0.16)
                      & ~((np.abs(U) < l * 0.5 + 0.022) & (np.abs(V) < w * 0.5 + 0.022)))
        sloped_flaps = outer_ring & (slope > 0.45) & (slope < 2.8) & (Z > 0.055)
        has_splayed = sloped_flaps.sum() > 65
        recovered = False
        if known_box is None and (fill < 0.65 or has_splayed):
            elev = roi & (Z > 0.018) & ~((slope > 0.40) & (slope < 2.40))
            # The silhouette of a sloping flap also has a vertical depth jump.
            # Remove that one-pixel outline before bridging breaks in the rim.
            elev &= cv2.erode(roi.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            interior_and_rim = cv2.morphologyEx(elev.astype(np.uint8), cv2.MORPH_CLOSE,
                                                np.ones((15, 15), np.uint8))
            # The carton floor can be below 18 mm. Fill enclosed holes only for
            # matching the item to its rim, never for measuring wall geometry.
            cv2.floodFill(interior_and_rim, None, (0, 0), 2)
            _, labels = cv2.connectedComponents((interior_and_rim != 2).astype(np.uint8))
            overlap = labels[sel & (labels > 0)]
            if overlap.size:
                component = (labels == np.bincount(overlap).argmax()) & elev
                rx, ry, rl, rw, ra = fit_rect_2d(np.stack([X[component], Y[component]], axis=1))
                if 0.12 <= rl <= 0.86 and 0.12 <= rw <= 0.74:
                    rc, rs = np.cos(ra), np.sin(ra)
                    ru = np.abs((X - rx) * rc + (Y - ry) * rs)
                    rv = np.abs(-(X - rx) * rs + (Y - ry) * rc)
                    wall_ring = component & (slope >= 2.40) & ((ru > rl * 0.45) | (rv > rw * 0.45))
                    rh = float(np.percentile(Z[wall_ring], 90)) if wall_ring.any() else h_top
                    cavity = (ru < rl * 0.36) & (rv < rw * 0.36)
                    rim_fill = float(np.mean(np.abs(Z[cavity] - rh) < 0.014)) if cavity.any() else 0.0
                    if fill < 0.65 or (wall_ring.any() and rim_fill < 0.65):
                        px, py, l, w, yaw, h_top = rx, ry, rl, rw, ra, rh
                        fill = min(fill, rim_fill)
                        recovered = True

        if fill >= 0.65:
            has_splayed = False
            # Recover wall edges lost to slope filtering and the inset lid. Match
            # the elevated component by overlap with the selected flat surface.
            full_box = roi & (Z > 0.022)
            _, labels = cv2.connectedComponents(full_box.astype(np.uint8))
            overlap = labels[sel & full_box]
            if overlap.size:
                footprint = labels == np.bincount(overlap).argmax()
                px, py, l, w, yaw = fit_rect_2d(np.stack([X[footprint], Y[footprint]], axis=1))
                # Axis-aligned edges end at pixel centers. Add half a pixel
                # per side unless the edge already spans a full pixel of skew.
                pitch = (cz_cam - h_top) * 2.0 * np.tan(np.deg2rad(18.0)) / d.shape[0]
                skew = abs(np.sin(yaw))
                l, w = l + max(0.0, pitch - w * skew), w + max(0.0, pitch - l * skew)
        elif has_splayed:
            if not recovered:
                # Re-fit inner cavity from flat core & read hinge height from base of sloped flaps
                px, py, l, w, yaw = fit_rect_2d(np.stack([X[sel], Y[sel]], axis=1))
                l += 0.012
                w += 0.012
                near_hinge = sloped_flaps & (np.abs(U) < l * 0.5 + 0.055) & (np.abs(V) < w * 0.5 + 0.055)
                h_top = float(np.percentile(Z[near_hinge], 12)) if near_hinge.sum() > 12 else float(np.percentile(Z[sloped_flaps], 10))
            fill = 0.05

        box = np.array([px, py, l, w, h_top, yaw], dtype=float)
        if known_box is not None and has_splayed:
            # Keep previously measured outer wall dimensions if carton was already measured closed
            box[2:5] = known_box[2:5]
        info = dict(box=box, fill=fill, is_open=(fill < 0.65 or has_splayed), shell="open return",
                    seal="none", seam_axis="length", seam_offset=0.0, top_z=h_top, has_splayed=has_splayed)
        if not info["is_open"]:
            self._classify_top_lid(j, box, info)
        return info

    def _classify_top_lid(self, j, box, info):
        """Detect depth seams, raised tape and RGB stripes on a camera-pitch-matched grid."""
        px, py, l, w, h_top, yaw = box
        cz_c = max(1.18, h_top + 0.85)
        rgb, d = self.cam_close.get([look_down(px, py, cz_c)], j)
        cal = calibrate_plane(d, cz_c)
        X, Y, Z = backproject(d, px, py, cz_c, 38.0, cal)
        cs, sn = np.cos(yaw), np.sin(yaw)
        U = (X - px) * cs + (Y - py) * sn
        V = -(X - px) * sn + (Y - py) * cs

        on_top = (np.abs(U) < l * 0.455) & (np.abs(V) < w * 0.455) & (Z > h_top - 0.025) & (Z < h_top + 0.015)
        if on_top.sum() < 300:
            return
        z_lid = float(np.median(Z[on_top]))
        info["top_z"] = z_lid
        info["box"][4] = z_lid

        res = max(0.0014, float((cz_c - z_lid) * 2.0 * np.tan(np.deg2rad(19.0)) / d.shape[0] * 1.15))
        nu = max(60, min(680, int(round(l / res))))
        nv = max(60, min(680, int(round(w / res))))
        iu = np.clip(((U[on_top] + l * 0.5) / l * nu).astype(int), 0, nu - 1)
        iv = np.clip(((V[on_top] + w * 0.5) / w * nv).astype(int), 0, nv - 1)
        z_sum = np.zeros((nv, nu), dtype=np.float32)
        z_min = np.full_like(z_sum, np.inf)
        c_sum = np.zeros((nv, nu, 3), dtype=np.float32)
        cnt = np.zeros((nv, nu), dtype=np.float32)
        np.add.at(z_sum, (iv, iu), Z[on_top])
        np.minimum.at(z_min, (iv, iu), Z[on_top])
        np.add.at(cnt, (iv, iu), 1.0)
        for ch in range(3):
            np.add.at(c_sum[:, :, ch], (iv, iu), rgb[on_top, ch].astype(np.float32) / 255.0)
        valid = cnt > 0
        z_grid = np.where(valid, z_sum / np.maximum(cnt, 1.0), z_lid)
        c_grid = np.where(valid[:, :, None], c_sum / np.maximum(cnt[:, :, None], 1.0), 0.5)

        def find_seam(zg, zg_min, cg, val_mask, span_len, axis_name):
            m_along = max(4, int(zg.shape[1] * 0.08))
            m_across = max(4, int(zg.shape[0] * 0.048))
            sub_z = zg[:, m_along:-m_along]
            sub_z_min = zg_min[:, m_along:-m_along]
            sub_v = val_mask[:, m_along:-m_along]
            sub_c = cg[:, m_along:-m_along, :]
            top_med = float(np.median(sub_z[sub_v])) if sub_v.any() else z_lid
            gap = ((sub_z_min < top_med - 0.00075) | (sub_z < top_med - 0.00105)) & sub_v
            row_gap = gap.sum(axis=1) / np.maximum(1.0, sub_v.sum(axis=1))
            row_gap[:m_across] = 0.0
            row_gap[-m_across:] = 0.0
            sm = np.convolve(row_gap, [0.3, 1.0, 0.3], mode="same")
            idx = int(np.argmax(sm))
            peak = float(row_gap[max(0, idx - 1):min(len(row_gap), idx + 2)].max())
            band = gap[max(0, idx - 2):min(zg.shape[0], idx + 3), :]
            valid_cols = sub_v[max(0, idx - 2):min(zg.shape[0], idx + 3), :].any(axis=0)
            span_cov = float(band.any(axis=0)[valid_cols].mean()) if valid_cols.any() else 0.0
            ys = (np.arange(zg.shape[0]) + 0.5) / zg.shape[0] * span_len - span_len * 0.5
            reg = slice(max(0, idx - 3), min(zg.shape[0], idx + 4))
            wts = row_gap[reg] ** 2
            offset = float(np.average(ys[reg], weights=wts)) if wts.sum() > 1e-8 else float(ys[idx])

            # Continuous RGB tape strip fallback if dark/printed tape bridges the depth gap
            bg_c = np.median(sub_c[sub_v], axis=0) if sub_v.sum() > 50 else np.array([0.5, 0.5, 0.5])
            col_diff = np.linalg.norm(sub_c - bg_c[None, None, :], axis=-1)
            tape_px = (col_diff > 0.055) & sub_v
            row_col = tape_px.sum(axis=1) / np.maximum(1.0, sub_v.sum(axis=1))
            row_col[:m_across] = 0.0
            row_col[-m_across:] = 0.0
            c_idx = int(np.argmax(np.convolve(row_col, np.ones(7) / 7.0, mode="same")))
            c_cov = float(row_col[max(0, c_idx - 3):min(zg.shape[0], c_idx + 4)].mean())
            if (peak < 0.16 or span_cov < 0.38) and c_cov > 0.56:
                reg_c = slice(max(0, c_idx - 10), min(zg.shape[0], c_idx + 11))
                wc = np.maximum(row_col[reg_c] - 0.35, 0.0)
                tape_center = float(np.average(ys[reg_c], weights=wc)) if wc.sum() > 1e-6 else float(ys[c_idx])
                if peak < 0.30 or abs(offset - tape_center) > 0.015:
                    offset = tape_center
                peak = max(peak, c_cov * 0.65)
                span_cov = max(span_cov, c_cov)

            # Clear tape can bridge the gap without changing the carton color.
            ridge_px = (sub_z > top_med + 0.00014) & sub_v
            row_ridge = ridge_px.sum(axis=1) / np.maximum(1.0, sub_v.sum(axis=1))
            row_ridge[:m_across] = 0.0
            row_ridge[-m_across:] = 0.0
            ridge_sm = np.convolve(row_ridge, np.ones(9) / 9.0, mode="same")
            r_idx = int(np.argmax(ridge_sm))
            r_cov = float(ridge_sm[r_idx])
            if (peak < 0.16 or span_cov < 0.38) and r_cov > 0.62:
                # Center the entire contiguous ridge, including flat-topped peaks.
                left = right = r_idx
                while left > 0 and ridge_sm[left - 1] > 0.5 * r_cov:
                    left -= 1
                while right + 1 < len(ys) and ridge_sm[right + 1] > 0.5 * r_cov:
                    right += 1
                reg_r = slice(left, right + 1)
                ridge_center = float(np.average(ys[reg_r], weights=row_ridge[reg_r]))
                if peak < 0.30 or abs(offset - ridge_center) > 0.015:
                    offset = ridge_center
                peak = max(peak, r_cov * 0.65)
                span_cov = max(span_cov, r_cov)

            tape_score = 0.0
            if peak > 0.15 and span_cov > 0.42:
                dist = np.abs(ys - offset)
                tape_band = (dist > 0.0035) & (dist < 0.0135)
                outer_band = (dist > 0.032) & (dist < 0.085)
                dz_mm = 0.0
                dc = 0.0
                if tape_band.sum() >= 2 and outer_band.sum() >= 4:
                    tb_z = sub_z[tape_band][sub_v[tape_band]]
                    ob_z = sub_z[outer_band][sub_v[outer_band]]
                    if len(tb_z) > 12 and len(ob_z) > 12:
                        dz_mm = (float(np.median(tb_z)) - float(np.median(ob_z))) * 1000.0
                    tb_c = np.median(sub_c[tape_band][sub_v[tape_band]], axis=0) if sub_v[tape_band].sum() > 12 else bg_c
                    ob_c = np.median(sub_c[outer_band][sub_v[outer_band]], axis=0) if sub_v[outer_band].sum() > 12 else bg_c
                    dc = float(np.linalg.norm(tb_c - ob_c))
                tape_score = max(dz_mm / 0.115, dc / 0.048, c_cov / 0.60 if c_cov > 0.55 else 0.0,
                                 r_cov / 0.65 if r_cov > 0.60 else 0.0)
            return dict(axis=axis_name, peak=peak, span=span_cov, score=peak * span_cov,
                        offset=float(offset), tape_score=float(tape_score),
                        has_tape=(tape_score > 0.85))

        cand_len = find_seam(z_grid, z_min, c_grid, valid, w, "length")
        cand_dep = find_seam(z_grid.T, z_min.T, c_grid.transpose(1, 0, 2), valid.T, l, "depth")
        best = cand_len if cand_len["score"] >= cand_dep["score"] else cand_dep

        if best["peak"] < 0.14 or best["span"] < 0.36:
            info.update(shell="lift lid", seal="none", seam_axis="none", seam_offset=0.0)
            return

        info["seam_axis"] = best["axis"]
        info["seam_offset"] = best["offset"]
        info["seal"] = "tape" if best["has_tape"] else "none"
        if best["axis"] == "depth":
            info["shell"] = "end seam"
        else:
            frac = abs(best["offset"]) / max(w, 0.05)
            if frac > 0.30:
                info["shell"] = "mailer"
            elif frac < 0.052:
                info["shell"] = "regular"
            else:
                info["shell"] = "offset seam"

    def observe_inside_3d(self, j, box_obs):
        """Segment visible objects inside an open carton purely from close overhead RGB-D."""
        px_b, py_b, lb, wb, hb, yaw_b = box_obs
        cz_cam = max(1.30, hb + 0.85)
        rgb, d = self.cam_close.get([look_down(px_b, py_b, cz_cam)], j)
        cal = calibrate_plane(d, cz_cam)
        X, Y, Z = backproject(d, px_b, py_b, cz_cam, 38.0, cal)

        cs_b, sn_b = np.cos(yaw_b), np.sin(yaw_b)
        U = (X - px_b) * cs_b + (Y - py_b) * sn_b
        V = -(X - px_b) * sn_b + (Y - py_b) * cs_b

        wall_m = 0.013
        in_box = (np.abs(U) < lb * 0.5 - wall_m) & (np.abs(V) < wb * 0.5 - wall_m)
        valid_obj = in_box & (Z > 0.014) & (Z < hb + 0.08)
        if valid_obj.sum() < 80:
            return dict(candidates=[], rgb=rgb, depth=d)

        res = 0.0025
        nu = max(24, int(np.ceil((lb - 2 * wall_m) / res)))
        nv = max(24, int(np.ceil((wb - 2 * wall_m) / res)))
        u0 = -(lb * 0.5 - wall_m)
        v0 = -(wb * 0.5 - wall_m)
        iu = np.clip(((U[in_box] - u0) / res).astype(int), 0, nu - 1)
        iv = np.clip(((V[in_box] - v0) / res).astype(int), 0, nv - 1)
        z_map = np.zeros((nv, nu), dtype=np.float32)
        c_map = np.zeros((nv, nu, 3), dtype=np.float32)
        cnt = np.zeros((nv, nu), dtype=np.float32)
        np.add.at(z_map, (iv, iu), Z[in_box])
        np.add.at(cnt, (iv, iu), 1.0)
        for ch in range(3):
            np.add.at(c_map[:, :, ch], (iv, iu), rgb[in_box, ch].astype(np.float32) / 255.0)
        z_map = np.where(cnt > 0, z_map / np.maximum(cnt, 1.0), 0.008)
        c_map = c_map / np.maximum(cnt[:, :, None], 1.0)

        obj_px = z_map > 0.015
        hist = np.bincount(np.clip(np.rint(z_map[obj_px] * 250.0).astype(int), 0, 150), minlength=151)
        peaks = []
        for _ in range(18):
            k = int(hist.argmax())
            if hist[k] < 12:
                break
            peaks.append(k / 250.0)
            hist[max(0, k - 2):min(151, k + 3)] = 0
        peaks.sort(reverse=True)

        candidates = []
        used_mask = np.zeros((nv, nu), dtype=bool)
        yy_all, xx_all = np.mgrid[0:nv, 0:nu]
        u_all = u0 + (xx_all + 0.5) * res
        v_all = v0 + (yy_all + 0.5) * res

        for zp in peaks:
            band = (z_map >= zp - 0.012) & (z_map <= zp + 0.008) & obj_px & (~used_mask)
            if band.sum() < 12:
                continue
            m = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            n_cc, labs, stats, _ = cv2.connectedComponentsWithStats(m)
            for k in range(1, n_cc):
                if stats[k, cv2.CC_STAT_AREA] < 12:
                    continue
                comp = (labs == k) & band
                mean_col = np.median(c_map[comp], axis=0)
                col_dist = np.linalg.norm(c_map - mean_col[None, None, :], axis=-1)
                seed_dil = cv2.dilate(comp.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                grown = comp | (seed_dil & (col_dist < 0.10) & (z_map > max(0.014, zp - 0.045)) & (z_map <= zp + 0.008) & (~used_mask))
                if grown.sum() < 15:
                    continue
                ys_i, xs_i = np.where(grown)
                us = u0 + (xs_i + 0.5) * res
                vs = v0 + (ys_i + 0.5) * res
                cu, cv_, lo, wo, yo = fit_rect_2d(np.stack([us, vs], axis=1))
                if lo < 0.016 or wo < 0.016 or lo > lb * 0.96 or wo > wb * 0.96:
                    continue
                if any(np.hypot(cu - c["local"][0], cv_ - c["local"][1]) < 0.020 and abs(zp - c["pose"][4]) < 0.025 for c in candidates):
                    continue
                used_mask |= grown
                wx = px_b + cu * cs_b - cv_ * sn_b
                wy = py_b + cu * sn_b + cv_ * cs_b
                wyaw = float(np.angle(np.exp(1j * (yaw_b + yo))))
                z_top = float(np.percentile(z_map[grown], 95))
                if min(lo, wo) < 0.032 and max(lo, wo) > 0.20 and z_top > hb - 0.040:
                    continue  # A thin strip of the carton wall inside the measured footprint.
                area_m2 = float(grown.sum() * (res * res))
                solidity = float(np.clip(area_m2 / max(lo * wo, 1e-6), 0.0, 1.0))

                co, so = np.cos(yo), np.sin(yo)
                du_a = (u_all - cu) * co + (v_all - cv_) * so
                dv_a = -(u_all - cu) * so + (v_all - cv_) * co
                center_box = (np.abs(du_a) < lo * 0.22) & (np.abs(dv_a) < wo * 0.22)
                is_hollow = bool(center_box.sum() >= 6 and np.median(z_map[center_box]) < z_top - 0.012 and solidity < 0.78)

                grasp_z = max(0.016, z_top - 0.028)
                clear_4 = []
                for axis_i, span_a, span_b in [(0, lo, wo), (1, wo, lo)]:
                    for sgn in (1.0, -1.0):
                        dir_u = (co if axis_i == 0 else -so) * sgn
                        dir_v = (so if axis_i == 0 else  co) * sgn
                        t_u = ((lb * 0.5 - wall_m) * np.sign(dir_u) - cu) / dir_u if abs(dir_u) > 1e-4 else 1.0
                        t_v = ((wb * 0.5 - wall_m) * np.sign(dir_v) - cv_) / dir_v if abs(dir_v) > 1e-4 else 1.0
                        wall_d = max(0.0, min(t_u, t_v) - 0.5 * span_a)
                        if axis_i == 0:
                            pocket = (sgn * du_a > 0.5 * lo + 0.003) & (sgn * du_a < 0.5 * lo + 0.042) & (np.abs(dv_a) < min(0.45 * wo, 0.032))
                        else:
                            pocket = (sgn * dv_a > 0.5 * wo + 0.003) & (sgn * dv_a < 0.5 * wo + 0.042) & (np.abs(du_a) < min(0.45 * lo, 0.032))
                        obs_d = 0.045
                        if pocket.any():
                            blocked = pocket & (z_map > grasp_z)
                            if blocked.any():
                                dists = (sgn * du_a[blocked] - 0.5 * lo) if axis_i == 0 else (sgn * dv_a[blocked] - 0.5 * wo)
                                obs_d = max(0.0, float(np.percentile(dists, 10)))
                        clear_4.append(float(min(wall_d, obs_d)))

                hmap = self._extract_local_hmap(z_map, u0, v0, res, lb, wb, wall_m, cu, cv_, lo, wo, z_top, yo)
                ring_m = (np.abs(du_a) < lo * 0.65 + 0.025) & (np.abs(dv_a) < wo * 0.65 + 0.025) & (~grown)
                surr_z = z_map[ring_m] if ring_m.any() else np.array([0.008])

                candidates.append(dict(
                    pose=np.array([wx, wy, lo, wo, z_top, wyaw], dtype=float),
                    local=np.array([cu, cv_, lo, wo, z_top, yo], dtype=float),
                    area=area_m2,
                    solidity=solidity,
                    is_hollow=is_hollow,
                    wall_clear=np.array(clear_4, dtype=np.float32),
                    hmap=hmap,
                    color=mean_col.astype(np.float32),
                    below_mid=float(np.percentile(surr_z, 75)),
                    below_floor=float(np.percentile(surr_z, 25)),
                ))

        candidates.sort(key=lambda c: -(c["pose"][4] * 1.5 + np.sqrt(c["area"]) - 0.5 * np.hypot(c["local"][0], c["local"][1])))
        return dict(candidates=candidates, rgb=rgb, depth=d, z_map=z_map, c_map=c_map)

    def _extract_local_hmap(self, z_map, u0, v0, res, lb, wb, wall_m, cu, cv_, lo, wo, z_top, yo):
        nv, nu = z_map.shape
        span = max(lo, wo, 0.12) * 1.65
        grid = np.linspace(-0.5 * span, 0.5 * span, 32, dtype=np.float32)
        gv, gu = np.meshgrid(grid, grid, indexing="ij")
        co, so = np.cos(yo), np.sin(yo)
        u_s = cu + gu * co - gv * so
        v_s = cv_ + gu * so + gv * co
        ix = np.rint((u_s - u0) / res).astype(int)
        iy = np.rint((v_s - v0) / res).astype(int)
        oob = (ix < 0) | (ix >= nu) | (iy < 0) | (iy >= nv)
        z_s = np.where(oob, z_top + 0.10, z_map[np.clip(iy, 0, nv - 1), np.clip(ix, 0, nu - 1)])
        ch0 = np.clip((z_s - z_top) / 0.12, -1.0, 1.0)
        in_obj = (np.abs(gu) <= lo * 0.52) & (np.abs(gv) <= wo * 0.52) & (~oob)
        ch1 = ((~in_obj) & (z_s > max(0.015, z_top - 0.030))).astype(np.float32)
        ch2 = (in_obj & (z_s > z_top - 0.035)).astype(np.float32)
        return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)

    def observe_slitter(self, j):
        cx, cy, cz = DOCK_XY[0], DOCK_XY[1], 0.72
        rgb, d = self.cam_dock.get([look_down(cx, cy, cz)], j)
        cal = calibrate_plane(d, cz)
        X, Y, Z = backproject(d, cx, cy, cz, 26.0, cal)
        rf = rgb.astype(np.float32) / 255.0
        orange = (rf[:, :, 0] > 0.55) & (rf[:, :, 0] - rf[:, :, 2] > 0.35) & (Z > 0.030) & (Z < 0.075)
        if orange.sum() < 20:
            return np.array([DOCK_XY[0], DOCK_XY[1], 0.064, 0.0], dtype=float)
        pts = np.stack([X[orange], Y[orange]], axis=1)
        px, py, l, w, yaw = fit_rect_2d(pts)
        if w > l:
            yaw = float(np.angle(np.exp(1j * (yaw + np.pi * 0.5))))
        return np.array([px, py, float(np.percentile(Z[orange], 95)), yaw], dtype=float)

    def observe_staging_pad(self, j):
        cx, cy, cz = STAGE_XY[0], STAGE_XY[1], 1.20
        rgb, d = self.cam_stage.get([look_down(cx, cy, cz)], j)
        cal = calibrate_plane(d, cz)
        X, Y, Z = backproject(d, cx, cy, cz, 36.0, cal)
        roi = (np.abs(X - cx) < 0.36) & (np.abs(Y - cy) < 0.24) & (Z > 0.006) & (Z < 0.25)
        if roi.sum() < 50:
            return None
        pts = np.stack([X[roi], Y[roi]], axis=1)
        px, py, l, w, yaw = fit_rect_2d(pts)
        h = float(np.percentile(Z[roi], 95))
        return np.array([px, py, l, w, h, yaw], dtype=float)

    def scan_qr(self, j, box_obs, cx=0.0):
        import optic, faces16
        rgb = None
        for view_name, cam_pose in faces16.poses(optic.look, box_obs[4], cx).items():
            cam = self.cam_scan if view_name == "top" else self.cam_aux
            rgb = cam.get([cam_pose], j)[0]
            code, _ = faces16.read(rgb, box_obs, view_name, cam_pose)
            if code:
                return code, view_name, rgb
            poly = faces16.project(box_obs, view_name, cam_pose, rgb.shape)
            if poly is not None:
                x0 = max(0, int(poly[:, 0].min()) - 20)
                x1 = min(rgb.shape[1], int(poly[:, 0].max()) + 20)
                y0 = max(0, int(poly[:, 1].min()) - 20)
                y1 = min(rgb.shape[0], int(poly[:, 1].max()) + 20)
                if x1 - x0 > 40 and y1 - y0 > 40:
                    crop = cv2.resize(rgb[y0:y1, x0:x1], None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                    hits = zxingcpp.read_barcodes(gray, formats=zxingcpp.BarcodeFormat.QRCode)
                    vals = {h.text for h in hits if h.valid}
                    if len(vals) == 1:
                        return next(iter(vals)), view_name, rgb
        return "", "unreadable", rgb

    def observe_inspection_frame(self, j):
        rgb, d = self.cam_inspect.get([look_down(0.0, 0.035, 1.10)], j)
        d16 = np.rint(np.clip(d - self.cal_bias[j], 0.0, 1.55) * 10000.0).astype(np.uint16)
        return rgb, d16

    def observe_wrists(self, j, body_q_lane):
        from wrist_calibrate import views
        left, right = self.cam_wrist.get(views(body_q_lane, 3), j)
        return left, right

    def observe_outfeed(self, j, sign, x_hint=0.66):
        cx = float(sign * x_hint)
        cy, cz = OUT_ORIGIN, 1.85
        rgb, d = self.cam_work.get([look_down(cx, cy, cz)], j)
        cal = self.cal_bias[j]
        X, Y, Z = backproject(d, cx, cy, cz, 36.0, cal)
        roi = (np.abs(X - cx) < 0.55) & (Y > OUT_NEAR - 0.02) & (Y < OUT_FAR + 0.02) & (Z > 0.030) & (Z < 0.44)
        if roi.sum() < 100:
            return None
        mask = cv2.morphologyEx(roi.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n_cc, labs, stats, _ = cv2.connectedComponentsWithStats(mask)
        best = None
        best_dist = 1e9
        for k in range(1, n_cc):
            if stats[k, cv2.CC_STAT_AREA] < 100:
                continue
            sel = (labs == k) & roi
            pts = np.stack([X[sel], Y[sel]], axis=1)
            px, py, l, w, yaw = fit_rect_2d(pts)
            h = float(np.percentile(Z[sel], 97))
            if l < 0.13 or w < 0.13:
                continue
            dist = abs(px - cx)
            if dist < best_dist:
                best_dist = dist
                best = np.array([px, py, l, w, h, yaw], dtype=float)
        return best
