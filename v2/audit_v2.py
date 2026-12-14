"""Independent Full-Rate 240 Hz Physical & Cryptographic Database Auditor for V2 Continuous Queues.

Mirrors every strict physical safety, manipulation, evidence, and routing check of queue18_score.py.
ALL 120 orders across all 20 6-parcel lanes stay in the denominator (exceptions earn passed=False).
"""
import sys, json, csv, sqlite3, hashlib, collections, argparse
from pathlib import Path
import numpy as np


def _get(p):
    return json.loads(Path(p).read_text())


def _yaw(q7):
    x, y, z, w = q7[:, 3:7].T
    return np.unwrap(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _wrist_max(f):
    return np.linalg.norm(f[:, [0, 1, 2, 3, 4, 5, 12, 13, 14]].reshape(len(f), 3, 3), axis=2).max(axis=0)


def score_run(root: Path, catalog: Path, out_csv: Path):
    orders = _get(catalog / "orders.json")
    manifest = {r["code"]: r for r in orders}
    cs = _get(catalog / "cases.json")
    N = len(cs)
    assert len(manifest) == len(orders) == N * 6

    db = sqlite3.connect(f"file:{root / 'inventory.sqlite3'}?mode=ro", uri=True)
    assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert not db.execute("PRAGMA foreign_key_check").fetchall()
    records = {
        (run, seq): (code, state, verdict or "", route or "")
        for run, seq, code, state, verdict, route in db.execute(
            "SELECT run, seq, code, state, verdict, route FROM attempts"
        )
    }
    photos_cnt = collections.Counter()
    photo_names = collections.defaultdict(set)
    for run, seq, cam, sha256, jpg in db.execute("SELECT run, seq, camera, sha, jpg FROM photos"):
        assert hashlib.sha256(jpg).hexdigest() == sha256
        photos_cnt[run, seq] += 1
        photo_names[run, seq].add(cam)
    checks = collections.defaultdict(dict)
    for run, seq, stage, dec, sha256, blob in db.execute("SELECT run, seq, stage, decision, sha, sensor FROM judgements"):
        assert hashlib.sha256(blob).hexdigest() == sha256
        checks[run, seq][stage] = dec
    db.close()

    ledger = []
    tick = 0
    for k in range(6):
        cur = root / f"order{k:02d}"
        if not (cur / "rows.json").exists():
            break
        rows = _get(cur / "rows.json")
        stages = {}
        stage_files = sorted([(int(np.load(f)["tick"]), f) for f in cur.glob("*.npz")])
        for end_t, fp in stage_files:
            z = np.load(fp)
            q, f = z["q"], z["f"]
            assert np.isfinite(q).all() and np.isfinite(f).all()
            assert q.shape[1:] == (N, 347) and len(q) == len(f)
            tick = end_t
            stages[fp.stem] = (q, f)

        for j, (r, c) in enumerate(zip(rows, cs)):
            carton = ([c] + c["parcels"])[k]
            tag = carton["tag"]
            need = bool(manifest[tag]["open_required"])
            code, state, verdict, route = records.get((cur.name, j), ("", "", "", ""))
            id_ok = (code == tag and code == r.get("label", ""))
            started = (r["stop"] != "blocked by earlier parcel")
            delivered = bool(r.get("outfeed", {}).get("passed", False))
            truth = carton["condition"] if need else "scan_only"

            data = dict(
                lane=j + 1, position=k + 1, package=carton["id"], type=carton["shell"],
                size=carton["format"], product=carton["family"], pack=carton["pack"],
                inspection=need, attempted=started, expected_code=tag, read=code,
                correct=id_ok, db=state, photos=photos_cnt[cur.name, j],
                delivered=delivered, peak_wrist_N="", peak_link_N="",
                placed="", safe_force="", tape_cut="", open_access="", closed_or_open_return="",
                evidence="", turned="", replaced="", repacked="",
                verified_exit="", shift_during_route_mm="", neighbor_drift_mm="",
                slitter_dock_mm="", truth=truth, verdict=verdict, route=route,
                passed=False, reason=r["stop"],
            )

            if started and "02_intake" in stages:
                ix = 16 if k == 0 else 50 + (k - 1) * 27
                l, w, h = carton["dims"]
                all_q = np.concatenate([q[:, j] for q, _ in stages.values()], axis=0)
                all_f = np.concatenate([f[:, j] for _, f in stages.values()], axis=0)
                v = all_q[:, ix:ix + 3]
                yaw_all = 2.0 * np.arctan2(all_q[:, ix + 5], all_q[:, ix + 6])

                peak_w = float(_wrist_max(all_f).max())
                peak_l = float(all_f[:, [6, 15]].max())
                safe_force = (peak_w <= 75.0) and (peak_l <= 15.0)

                # Placement check after intake
                q_in = stages["02_intake"][0][-1, j]
                yaw_in = 2.0 * np.arctan2(q_in[ix + 5], q_in[ix + 6])
                placed = (abs(q_in[ix]) < 0.030) and (abs(q_in[ix + 1] - 0.035) < 0.030) and (abs(yaw_in) < np.deg2rad(5.0))

                # Neighbor drift after indexing
                idx_len = sum(len(stages[s][0]) for s in ("00_start", "01_index") if s in stages)
                nbr_drift = max([
                    float(np.linalg.norm(all_q[idx_len:, s:s + 3] - all_q[idx_len:idx_len + 1, s:s + 3], axis=1).max())
                    for s in (16, 50, 77, 104, 131, 158) if s != ix
                ])
                slitter_dock = float(np.linalg.norm(all_q[-1, 43:46] - all_q[0, 43:46]))

                # Extra pieces indices
                loose_start = 263 + 7 * sum(len(t["pieces"]) - 1 for t in ([c] + c["parcels"])[:k])
                extra_ix = [ix + 20, *[loose_start + 7 * m for m in range(len(carton["pieces"]) - 1)]]

                # Inspection physical verification
                tape_cut = True
                open_ok = (carton["shell"] == "open return")
                close_ok = (carton["shell"] == "open return")
                ev_ok = True
                turned = True
                replaced = True
                repacked = True

                if need:
                    # 1. Tape cut
                    if carton["seal"] != "none":
                        tape_cut = bool("04_slit" in stages and stages["04_slit"][1][-1, j, 34 + k] == 64)
                    # 2. Open access
                    if carton["shell"] in ("regular", "offset seam", "end seam", "mailer"):
                        if "05_open" in stages:
                            flaps_open = np.rad2deg(stages["05_open"][0][-20:, j, ix + 7:ix + 11])
                            open_ok = bool(tape_cut and flaps_open.min() > 100.0)
                    elif carton["shell"] == "lift lid":
                        # Check lift-lid piece moved to staging pad!
                        cov_m = [m for m, p in enumerate(carton["pieces"]) if p["kind"] == "cover"]
                        if cov_m and "05_open" in stages:
                            lid_p = stages["05_open"][0][-1, j, extra_ix[cov_m[0]]:extra_ix[cov_m[0]] + 3]
                            open_ok = bool(np.linalg.norm(lid_p[:2] - [0.0, -0.44]) < 0.08)

                    # 3. Evidence photos + judgements
                    req_views = {
                        "inside", "forward_left", "forward_right", "reverse_left", "reverse_right",
                        "rest_left", "rest_right", "forward_above", "reverse_above", "rest_above"
                    }
                    ev_ok = bool(req_views <= photo_names[cur.name, j] and verdict == truth)

                    # 4. Examine motion & return
                    turned = replaced = False
                    if "07_examine" in stages:
                        qe = stages["07_examine"][0][:, j]
                        pm = qe[:, ix + 11:ix + 18]
                        ym = _yaw(pm)
                        ym = ym - ym[0]
                        lift_dz = float(pm[:, 2].max() - pm[0, 2])
                        z_max = float(pm[:, 2].max())
                        elev = pm[:, 2] > (pm[0, 2] + 0.070)
                        fwd = float(ym[elev].max()) if elev.any() else 0.0
                        rev = float(ym[elev].min()) if elev.any() else 0.0
                        turned = bool(lift_dz > 0.095 and z_max > 0.224 and 0.26 < fwd < 0.92 and -0.92 < rev < -0.26)
                        ret_3d = float(np.linalg.norm(pm[-1, :3] - pm[0, :3]))
                        ret_z = float(abs(pm[-1, 2] - pm[0, 2]))
                        ret_y = float(abs(np.angle(np.exp(1j * ym[-1]))))
                        upr = float(1.0 - 2.0 * (pm[-1, 3] ** 2 + pm[-1, 4] ** 2))
                        quiet = float(np.linalg.norm(pm[-1, :3] - pm[max(0, len(pm) - 31), :3]))
                        replaced = bool(ret_3d < 0.022 and ret_z < 0.010 and ret_y < 0.225 and upr > 0.95 and quiet < 0.003)
                        for eix in extra_ix:
                            ep = qe[:, eix:eix + 3]
                            replaced &= bool(np.linalg.norm(ep[-1] - ep[0]) < 0.030 and ep[:, 2].max() - ep[0, 2] <= 0.050)

                    # 5. Unpack / Repack check (when top cover exists)
                    top_m = [m for m, p in enumerate(carton["pieces"]) if p["xyz"][2] - p["dims"][2] * 0.5 > 0.013 and p["kind"] != "cover"]
                    if not top_m:
                        repacked = True
                    else:
                        repacked = False
                        if len(top_m) == 1 and "06_unpack" in stages and "08_refill" in stages:
                            t_ix = extra_ix[top_m[0]]
                            bu = stages["06_unpack"][0][:, j, t_ix:t_ix + 7]
                            ar = stages["08_refill"][0][:, j, t_ix:t_ix + 7]
                            rel = ar[-1, :3] - bu[0, :3]
                            repacked = bool(
                                bu[:, 2].max() - bu[0, 2] > 0.19
                                and np.linalg.norm(bu[-1, :2] - [0.0, -0.44]) < 0.065
                                and np.linalg.norm(rel[:2]) < 0.028 and abs(rel[2]) < 0.015
                            )

                    # 6. Closure check
                    if carton["shell"] in ("regular", "offset seam", "end seam", "mailer"):
                        if "09_close" in stages:
                            fc = np.rad2deg(stages["09_close"][0][-40:, j, ix + 7:ix + 11])
                            close_ok = bool(np.abs(fc).max() < 5.5 and "closure" in photo_names[cur.name, j])
                    elif carton["shell"] == "lift lid":
                        cov_m = [m for m, p in enumerate(carton["pieces"]) if p["kind"] == "cover"]
                        if cov_m and "09_close" in stages:
                            lid_end = stages["09_close"][0][-1, j, extra_ix[cov_m[0]]:extra_ix[cov_m[0]] + 3]
                            box_end = stages["09_close"][0][-1, j, ix:ix + 3]
                            close_ok = bool(np.linalg.norm(lid_end[:2] - box_end[:2]) < 0.025 and "closure" in photo_names[cur.name, j])

                # 7. Outfeed clearance & route shift
                sign = 1 if truth in ("scan_only", "match") else -1
                rx = 0.5 * (abs(l * np.cos(yaw_all[-1])) + abs(w * np.sin(yaw_all[-1])))
                final_x = sign * v[-1, 0]
                final_y = v[-1, 1]
                exit_ok = bool(
                    delivered and r["outfeed"].get("code") == tag
                    and (final_x - rx > 0.887) and abs(final_y) < 0.14
                )
                shift_route = 0.0
                if "10_dispatch" in stages and delivered:
                    qd = stages["10_dispatch"][0][:, j]
                    vd = qd[:, ix:ix + 3]
                    # Undo the carton's yaw before comparing offsets across a pivot.
                    qc = qd[:, ix + 3:ix + 7]
                    cy = 2.0 * np.arctan2(qc[:, 2], qc[:, 3])
                    cos_y, sin_y = np.cos(cy), np.sin(cy)
                    for part in [ix + 11] + extra_ix:
                        dx, dy, dz = (qd[:, part:part + 3] - vd).T
                        dd_local = np.column_stack((dx * cos_y + dy * sin_y, -dx * sin_y + dy * cos_y, dz))
                        shift_route = max(shift_route, float(np.linalg.norm(dd_local - dd_local[0], axis=1).max()))

                safe = bool(safe_force and nbr_drift < 0.010 and slitter_dock < 0.008 and shift_route < 0.030)
                complete = all([tape_cut, open_ok, close_ok, ev_ok, turned, replaced, repacked]) if need else True
                passed = bool(
                    complete and not r["stop"] and id_ok and state == "routed"
                    and verdict == truth and route == ("done" if sign > 0 else "review")
                    and exit_ok and placed and safe
                )
                data.update(
                    peak_wrist_N=round(peak_w, 2), peak_link_N=round(peak_l, 2),
                    placed=placed, safe_force=safe_force, tape_cut=tape_cut,
                    open_access=open_ok, closed_or_open_return=close_ok,
                    evidence=ev_ok, turned=turned, replaced=replaced, repacked=repacked,
                    verified_exit=exit_ok, shift_during_route_mm=round(shift_route * 1000, 1),
                    neighbor_drift_mm=round(nbr_drift * 1000, 1), slitter_dock_mm=round(slitter_dock * 1000, 1),
                    passed=passed,
                )
                if not passed and not data["reason"]:
                    fails = [nm for nm, ok in [
                        ("placed", placed), ("wrist/link", safe_force), ("nbr_drift", nbr_drift < 0.010),
                        ("slitter_dock", slitter_dock < 0.008), ("route_shift", shift_route < 0.030),
                        ("tape", tape_cut), ("open", open_ok or not need), ("turned", turned), ("replaced", replaced),
                        ("repacked", repacked), ("closed", close_ok or not need), ("evidence", ev_ok), ("exit", exit_ok),
                    ] if not ok]
                    data["reason"] = "audit: " + ",".join(fails)
            ledger.append(data)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ledger[0].keys()))
        w.writeheader()
        w.writerows(ledger)

    tot_pass = sum(r["passed"] for r in ledger)
    print(f"\n=== V2 INDEPENDENT AUDIT ({root}) -> {out_csv} ===")
    print(f"OVERALL PASSED: {tot_pass}/{len(ledger)} ({tot_pass/max(1,len(ledger))*100:.1f}%) | total_ticks={tick} | photos={sum(photos_cnt.values())}")
    for need in (False, True):
        sub = [r for r in ledger if r["inspection"] == need]
        tag = "INSPECTION" if need else "SCAN-ONLY "
        stats = {k: sum(bool(r[k]) for r in sub) for k in [
            "attempted", "placed", "correct", "open_access", "turned", "replaced",
            "repacked", "closed_or_open_return", "evidence", "delivered", "verified_exit", "safe_force", "passed"
        ]}
        print(f"  {tag} (n={len(sub)}): {stats}")
    reasons = collections.Counter(r["reason"] for r in ledger if not r["passed"])
    if reasons:
        print("  Top failure reasons:", reasons.most_common(12))
    return ledger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="flow/live_v2_56")
    ap.add_argument("--catalog", default="flow/queue_56")
    ap.add_argument("--out", default="v2/audit_v2_56.csv")
    args = ap.parse_args()
    score_run(Path(args.run), Path(args.catalog), Path(args.out))


if __name__ == "__main__":
    main()
