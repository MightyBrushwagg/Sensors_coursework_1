"""Extract per-frame poses of tag 9 (swinging pendulum) and tag 1 (fixed
reference plate) from each run's video.

Reads logs/runs/<run>/track_*.avi (+ _frames.csv, _camera.json) READ-ONLY and
writes models/angles/<run>_tags.csv. Reuses the detector / pose code from
camera/camera_calib.py so the maths matches the live tracker.

Detection cascade per frame (only escalates for tags not yet found):
  1. half-resolution search + full-res corner refinement (fast path)
  2. full-resolution search
  3. full-resolution search on a CLAHE contrast-enhanced copy (dark run 1)

Usage: python3 models/extract_angles.py [run_dir ...]   (default: all runs)
"""
import csv
import glob
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "camera"))
import camera_calib as cc  # noqa: E402

TAG_IDS = (1, 9)
OUT_DIR = os.path.join(HERE, "angles")


def process(run_dir):
    run = os.path.basename(run_dir.rstrip("/"))
    video = glob.glob(os.path.join(run_dir, "track_*.avi"))[0]
    return process_video(video, os.path.join(OUT_DIR, f"{run}_tags.csv"), run)


def process_video(video, out_path, run=None):
    """Extract tag poses from one video (read-only) into out_path."""
    run = run or os.path.basename(video)[:-4]
    times = np.loadtxt(video[:-4] + "_frames.csv", delimiter=",", skiprows=1, usecols=1)
    info = json.load(open(video[:-4] + "_camera.json"))
    K_cal, dist, calib_size = cc.load_calibration(os.path.join(ROOT, "camera", "camera_calibration.yaml"))
    K = cc.calibration_for_view(K_cal, calib_size, info.get("scaler_crop"), tuple(info["size"]))
    det = cc.TagDetector("DICT_APRILTAG_36h11")
    clahe = cv2.createCLAHE(3.0, (8, 8))
    obj = cc.tag_object_points(28.5)  # size only scales translation, not rotation

    cap = cv2.VideoCapture(video)
    prev_R = {}
    n = 0
    stats = {i: 0 for i in TAG_IDS}
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        hdr = ["frame", "time_s"]
        for i in TAG_IDS:
            hdr += [f"t{i}_ok", f"t{i}_rx", f"t{i}_ry", f"t{i}_rz",
                    f"t{i}_x", f"t{i}_y", f"t{i}_z", f"t{i}_reproj", f"t{i}_stage"]
        w.writerow(hdr)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            g = fr[:, :, 0] if fr.ndim == 3 else fr
            found, stage = {}, {}
            for s, fn in enumerate((lambda: det.detect(g, 200),
                                    lambda: det.detect(g),
                                    lambda: det.detect(clahe.apply(g)))):
                for tid, c in fn():
                    if tid in TAG_IDS and tid not in found:
                        found[tid], stage[tid] = c, s + 1
                if all(t in found for t in TAG_IDS):
                    break
            row = [n, f"{times[n]:.6f}" if n < len(times) else ""]
            for tid in TAG_IDS:
                pose = solve(found.get(tid), obj, K, dist, prev_R.get(tid))
                if pose is None:
                    row += [0] + [""] * 7 + [0]
                    continue
                R, t, err = pose
                prev_R[tid] = R
                stats[tid] += 1
                rv = cv2.Rodrigues(R)[0].ravel()
                row += [1, *(f"{v:.7f}" for v in rv), *(f"{v:.3f}" for v in t), f"{err:.4f}", stage[tid]]
            w.writerow(row)
            n += 1
            if n % 2000 == 0:
                print(f"{run}: {n} frames", flush=True)
    cap.release()
    msg = f"{run}: {n} frames, " + ", ".join(f"tag {i} {stats[i] / n:.1%}" for i in TAG_IDS)
    print(msg, flush=True)
    return msg


def solve(corners, obj, K, dist, prev_R):
    if corners is None:
        return None
    return cc.solve_tag_pose(corners, obj, K, dist, prev_R)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    runs = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "logs", "runs", "run_*")))
    with Pool(min(3, len(runs))) as p:
        msgs = p.map(process, runs)
    with open(os.path.join(OUT_DIR, "detection_summary.txt"), "w") as fh:
        fh.write("\n".join(msgs) + "\n")
