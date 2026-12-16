"""Re-zero the physics models with a dedicated rest (tunnel-off) video and
re-run the leave-one-run-out test.

Rest video: camera/videos/track_20261215_151214.avi (read-only; poses in
models/rest_calib/track_20261215_151214_tags.csv, from extract_angles.py).
It gives the still-pendulum angle of tag 9 relative to tag 1 (ref_true).
It cannot zero the 'start' angle directly (that is camera-relative and the
camera has moved), but tag 1 tells how far the pendulum was from true rest
during each run's own 2 s zeroing window:

    delta_run = ref_rest_run (first 2 s of run) - ref_true

Both features are then shifted by +delta_run (ref0: ref - ref_true;
start: zeroed at a pose that was delta_run from rest).

Variants (only the zero changes; everything else as physics_eval.py):
  V1_ref_all   : ref0 uses ref_true on every run, start unchanged
  V2_both_all  : both features corrected on every run
  V3_both_rule : both corrected only where a run's own 2 s rest window was
                 not still (ref sd > 0.5 deg) -> only R1; label-free rule
Outputs: models/rest_calib/<variant>/ (same layout as models/physics/)
"""
import csv
import json
import os

import numpy as np

import physics_eval as PE
import train_eval as T
from wind_lut import angle_ref, rotvec_to_R, smooth_rotations

HERE = os.path.dirname(os.path.abspath(__file__))
# usage: python3 rest_calib_eval.py [rest_video_name] [out_dir_name]
#   default: track_20261215_151214 -> models/rest_calib/
import sys
REST_NAME = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else "track_20261215_151214"
OUT = os.path.join(HERE, sys.argv[2] if len(sys.argv) > 2 and __name__ == "__main__" else "rest_calib")
REST_TAGS = os.path.join(OUT, f"{REST_NAME}_tags.csv")
STILL_SD_DEG = 0.5
_orig_raw = PE.raw_angle


def load_rest():
    rows = list(csv.DictReader(open(REST_TAGS)))
    t = np.array([float(r["time_s"]) for r in rows])

    def rot(i):
        ok = np.array([r[f"t{i}_ok"] == "1" for r in rows])
        R = np.full((len(rows), 3, 3), np.nan)
        R[ok] = rotvec_to_R(np.array([[float(r[f"t{i}_r{a}"]) for a in "xyz"]
                                      for r, o in zip(rows, ok) if o]))
        return R
    return t, rot(9), smooth_rotations(t, rot(1), T.R1_SMOOTH_S)


REST_T, REST_R9, REST_R1 = None, None, None


def ref_true(axis):
    with np.errstate(invalid="ignore"):
        return float(np.nanmean(angle_ref(REST_R9, REST_R1, axis)))


def run_rest_ref(run, axis):
    a = T.frame_angle(run, "ref", axis)
    rest = (run["t"] < T.REST_S) & np.isfinite(a)
    return float(np.mean(a[rest])), float(np.std(a[rest]))


def make_raw(variant, log):
    def raw(run, feat, axis):
        a = _orig_raw(run, feat, axis)
        ax_ref = axis if feat == "ref0" else None
        # delta needs the ref-feature axis; for 'start' use the ref axis of all runs in use
        if ax_ref is None:
            ax_ref = REF_AXIS[0]
        mean_r, sd_r = run_rest_ref(run, ax_ref)
        delta = mean_r - ref_true(ax_ref)
        apply = {"V1_ref_all": feat == "ref0",
                 "V2_both_all": True,
                 "V3_both_rule": sd_r > STILL_SD_DEG}[variant]
        log[(T.SHORT[run["run"]], feat)] = {"run_rest_ref_deg": mean_r, "run_rest_sd_deg": sd_r,
                                            "ref_true_deg": ref_true(ax_ref), "delta_deg": delta,
                                            "applied": bool(apply)}
        return a + delta if apply else a
    return raw


REF_AXIS = [None]


def main():
    global REST_T, REST_R9, REST_R1
    REST_T, REST_R9, REST_R1 = load_rest()
    data = [T.load_run(r) for r in T.RUNS]
    REF_AXIS[0] = T.combined_axis(data, "ref")
    out = {}
    for variant in ("V1_ref_all", "V2_both_all", "V3_both_rule"):
        log = {}
        PE.raw_angle = make_raw(variant, log)
        PE.OUT = os.path.join(OUT, variant)
        print(f"== {variant}")
        PE.main()
        json.dump({f"{k[0]}_{k[1]}": v for k, v in log.items()},
                  open(os.path.join(PE.OUT, "zero_corrections.json"), "w"), indent=1)
        out[variant] = list(csv.DictReader(open(os.path.join(PE.OUT, "results_summary.csv"))))
    PE.raw_angle = _orig_raw
    rest_info = {"video": f"camera/videos/{REST_NAME}.avi", "duration_s": float(REST_T[-1]),
                 "ref_true_deg_all_runs_axis": ref_true(REF_AXIS[0]),
                 "ref_sd_deg": float(np.nanstd(angle_ref(REST_R9, REST_R1, REF_AXIS[0])))}
    json.dump(rest_info, open(os.path.join(OUT, "rest_video_summary.json"), "w"), indent=1)
    print(rest_info)


if __name__ == "__main__":
    main()
