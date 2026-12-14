#!/usr/bin/env python3
"""Replay V2 queue archives at 30 fps without advancing the simulator."""
import argparse
import csv
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np


def yes(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def select_orders(cases, rows, lanes, limit):
    orders = {}
    passes = Counter()
    for row in rows:
        j, k = int(row["lane"]) - 1, int(row["position"]) - 1
        if not (0 <= j < len(cases) and 0 <= k <= len(cases[j].get("parcels", []))):
            raise ValueError(f"Invalid audit lane/position: {j+1}:{k+1}")
        carton = cases[j] if not k else cases[j]["parcels"][k-1]
        for field, key in (("package", "id"), ("expected_code", "tag")):
            if row.get(field) and row[field] != str(carton[key]):
                raise ValueError(f"Catalog/audit mismatch at {j+1}:{k+1}")
        if (j, k) in orders:
            raise ValueError("Duplicate audit order")
        orders[j, k] = row, carton
        passes[j] += yes(row["passed"])

    selected = []
    if lanes != "auto":
        for pair in lanes.split(","):
            lane, _, pos = pair.partition(":")
            key = int(lane)-1, int(pos or 1)-1
            if key not in orders:
                raise ValueError(f"No audit entry for {pair}")
            selected.append(key)
    else:
        shells, sizes, seen = set(), set(), set()

        def rank(key):
            j, k = key
            row, carton = orders[key]
            passed = yes(row["passed"])
            progress = sum(yes(row.get(f)) for f in
                           ("correct", "placed", "open_access", "turned", "replaced",
                            "repacked", "evidence", "delivered", "verified_exit"))
            fresh = int(carton["shell"] not in shells) + int(tuple(carton["dims"]) not in sizes)
            return (passed, passed and yes(row["inspection"]),
                    0 if passed else progress, fresh, j not in seen, passes[j], k)

        remaining = [key for key, (row, _) in orders.items()
                     if yes(row.get("attempted", True))]
        while remaining and len(selected) < limit:
            key = max(remaining, key=rank)
            remaining.remove(key)
            selected.append(key)
            carton = orders[key][1]
            shells.add(carton["shell"])
            sizes.add(tuple(carton["dims"]))
            seen.add(key[0])
    if not selected:
        raise ValueError("No attempted orders to render")
    return [(j, k, *orders[j, k]) for j, k in selected[:limit]]


def samples(folder, nlanes, j, k, stride, audit=None):
    """Stage ticks are inclusive end ticks. Carry sampling phase and peaks across stages."""
    stages = []
    for path in folder.glob("[0-9][0-9]_*.npz"):
        with np.load(path, allow_pickle=False) as data:
            stages.append((int(data["tick"]), path))
    stages.sort()
    names = [p.stem for _, p in stages]
    if not names or names[-1] != "10_dispatch" or "01_index" not in names or "02_intake" not in names:
        raise ValueError(f"Incomplete order: {folder}")
    previous = origin = None
    peaks = np.zeros(2)
    for index, (end, path) in enumerate(stages):
        with np.load(path, allow_pickle=False) as data:
            q, f = data["q"], data["f"]
            if int(data["tick"]) != end:
                raise ValueError(f"Archive changed during replay: {path}")
        if (not len(q) or q.shape != (len(q), nlanes, 347) or f.ndim != 3
                or f.shape[:2] != q.shape[:2] or f.shape[2] <= 34+k
                or not (np.isfinite(q).all() and np.isfinite(f).all())):
            raise ValueError(f"Invalid q/f trace: {path}")
        start = end - len(q)
        if index == 0:
            origin = previous = start
            if k == 0 and (start or names[0] != "00_start"):
                raise ValueError(f"Missing initial settle trace: {folder}")
        if start < 0 or start != previous:
            raise ValueError(f"Discontinuous archive at {path} (expected {previous}, got {start})")
        previous = end
        trace = f[:, j].astype(np.float64)
        wrists = trace[:, [0, 1, 2, 3, 4, 5, 12, 13, 14]].reshape(-1, 3, 3)
        forces = np.column_stack((np.linalg.norm(wrists, axis=2).max(axis=1),
                                  trace[:, [6, 15]].max(axis=1)))
        forces[0] = np.maximum(peaks, forces[0])
        running = np.maximum.accumulate(forces, axis=0)
        peaks = running[-1]
        if index == len(stages)-1 and audit:
            for field, peak in zip(("peak_wrist_N", "peak_link_N"), peaks):
                # audit_v2 rounds to hundredths using the float32 archive.
                if audit.get(field) and not np.isclose(peak, float(audit[field]), atol=.0051, rtol=1e-6):
                    raise ValueError(f"{folder}, lane {j+1}: {field} disagrees with audit")
        # End each display interval on the measured state, including the last partial interval.
        for i in range((origin-start-1) % stride, len(q), stride):
            yield path.stem, start+i+1, q[i, j], running[i], trace[i, 34+k]
        if index == len(stages)-1 and (end-origin) % stride:
            yield path.stem, end, q[-1, j], peaks, trace[-1, 34+k]
        del q, f


def hud(cv2, row, carton, speed):
    base = np.full((1080, 1920, 3), (13, 22, 35), dtype=np.uint8)
    white, muted, cyan = (240, 246, 252), (153, 177, 199), (80, 211, 235)

    def label(img, x, y, text, scale, color=white, width=400):
        font = cv2.FONT_HERSHEY_DUPLEX
        thick = 2 if scale >= 0.9 else 1
        w = cv2.getTextSize(text, font, scale, thick)[0][0]
        cv2.putText(img, text, (x, y), font, scale*min(1, width/max(w, 1)),
                    color, thick, cv2.LINE_AA)

    base[:135] = (24, 38, 56)
    base[924:] = (24, 38, 56)
    label(base, 52, 57, "YAM   /   V2", 1.15, cyan)
    label(base, 52, 108, f"LANE {row['lane']}    /    ORDER {row['position']}", .68, muted)
    dims = " x ".join(str(round(1000*d)) for d in carton["dims"])
    label(base, 394, 108, f"{dims} mm    /    {carton['shell']}    /    {carton['family']}",
          .78, white, 860)
    label(base, 1280, 53, "INSPECTION" if yes(row["inspection"]) else "SCAN ONLY", .65, muted)
    label(base, 1280, 104, (row.get("verdict") or "unresolved").upper(), .9, white, 270)
    passed = yes(row["passed"])
    base[35:103, 1580:1868] = (26, 96, 78) if passed else (138, 52, 53)
    label(base, 1620, 80, "AUDIT PASS" if passed else "AUDIT FAIL", 1.0, white, 210)
    label(base, 144, 174, "01   WORKCELL", .66, muted)
    label(base, 1128, 174, "02   OVERHEAD", .66, muted)
    label(base, 1510, 174, f"240 Hz    /    {speed}x REPLAY", .64, cyan)
    xs = (80, 430, 810, 1190, 1540)
    for x, name in zip(xs, ("SIM TIME", "PEAK WRIST", "PEAK LINK", "SLITTER", "FINAL ROUTE")):
        label(base, x, 977, name, .69, muted)

    def compose(front, top, stage, tick, peaks, cuts):
        img = base.copy()
        img[188:908, 144:1104] = front
        img[188:908, 1128:1768] = top
        label(img, 394, 59, stage.replace("_", "   /   ").upper(), 1.2, white, 840)
        values = (f"{tick/240:.2f} s", f"{peaks[0]:.2f} N", f"{peaks[1]:.2f} N",
                  f"{int(cuts)} / 64", (row.get("route") or "unrouted").upper())
        for x, value in zip(xs, values):
            label(img, x, 1040, value, 1.15, cyan, 310)
        return img
    return compose


def frames(args, cases, orders, cv2):
    from env_config import install_v2
    install_v2()
    import newton
    import optic

    for j, k, row, carton in orders:
        print(f"Lane {j+1}, position {k+1}, audit passed={row['passed']}", flush=True)
        rig = optic.Rig([cases[j]])
        front = optic.View(rig, 1, 960, 720, 42.0, False)
        top = optic.View(rig, 1, 640, 720, 38.0, False)
        overview = optic.look([0.0, -1.35, 1.05], np.array([0.0, 0.15, 0.15]), (0, 0, 1))
        overhead = optic.look([0.0, 0.035, 1.75], np.array([0.0, 0.035, 0.0]), (0, 1, 0))
        compose = hud(cv2, row, carton, args.speed)
        folder = args.run / f"order{k:02d}"
        for stage, tick, q_frame, peaks, cuts in samples(folder, len(cases), j, k, 8*args.speed, row):
            rig.a.joint_q.assign(q_frame)
            rig.a.joint_qd.zero_()
            newton.eval_fk(rig.m, rig.a.joint_q, rig.a.joint_qd, rig.a)
            rig.place()  # refit camera acceleration structures after FK
            yield compose(front.get([overview], 0)[0], top.get([overhead], 0)[0],
                          stage, tick, peaks, cuts)
        del front, top, rig


def encode(out, images, cv2):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        movie = Path(tmp) / "showcase.mp4"
        cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1920x1080", "-r", "30", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(movie)]
        count = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            with proc.stdin:
                for img in images:
                    proc.stdin.write(memoryview(img))
                    count += 1
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        if not movie.is_file() or not movie.stat().st_size or not count:
            raise RuntimeError("Empty MP4")
        cap = cv2.VideoCapture(str(movie))
        try:
            if not cap.isOpened() or not cap.read()[0] or round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
                raise RuntimeError("MP4 decode or frame count check failed")
        finally:
            cap.release()
        movie.replace(out)
        print(f"Verified {out} ({count} frames, {count/30:.2f} s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("flow/live_v2_56"))
    parser.add_argument("--catalog", type=Path, default=Path("flow/queue_56"))
    parser.add_argument("--audit", type=Path, default=Path("v2/audit_v2_56.csv"))
    parser.add_argument("--out", type=Path, default=Path("v2/YAM-v2-showcase.mp4"))
    parser.add_argument("--lanes", default="auto", help="auto or one-based audit lane:position pairs, e.g. 3:1,7:2")
    parser.add_argument("--max-clips", type=int, default=4)
    parser.add_argument("--speed", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.max_clips < 1 or args.out.suffix.lower() != ".mp4":
        parser.error("Use a positive --max-clips and an .mp4 output")
    if args.out.resolve() == args.audit.resolve():
        parser.error("Output would overwrite the audit")
    if any(root.resolve() in args.out.resolve().parents for root in (args.run, args.catalog)):
        parser.error("Output must be outside the input archives")
    cases = json.loads((args.catalog / "cases.json").read_text())
    with args.audit.open(newline="", encoding="utf-8-sig") as file:
        orders = select_orders(cases, csv.DictReader(file), args.lanes, args.max_clips)
    import cv2
    encode(args.out, frames(args, cases, orders, cv2), cv2)


if __name__ == "__main__":
    main()
