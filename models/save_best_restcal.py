"""Save the rest-video-recalibrated 'start' physics model (variant V2) trained
on all 3 runs to models/best_rest_calib/ (+ copies of the tested fold models).
Nothing else is modified."""
import json
import os
import shutil

import numpy as np

import physics_eval as PE
import rest_calib_eval as RC
import save_best as SB
import train_eval as T
from wind_physics import curve, fit_curve
from wind_physics_restcal import WindPhysicsRestCal

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "best_rest_calib")

RC.REST_T, RC.REST_R9, RC.REST_R1 = RC.load_rest()
data = [T.load_run(r) for r in T.RUNS]
RC.REF_AXIS[0] = T.combined_axis(data, "ref")
log = {}
PE.raw_angle = RC.make_raw("V2_both_all", log)
sync = json.load(open(os.path.join(HERE, "sync_offsets.json")))["sync_dt_s"]
axis = T.combined_axis(data, "start")
w, scores = SB.window_by_loo(data, "start", axis, sync)
xs, ys = zip(*(PE.samples(r, "start", axis, w, sync[r["run"]]) for r in data))
x, y = np.concatenate(xs), np.concatenate(ys)
a, b = fit_curve(x, y, T.LO, T.HI)
fit = T.metrics(curve(x, a, b), y)["2to10"]
m = WindPhysicsRestCal(axis, a, b, w, RC.REF_AXIS[0], RC.ref_true(RC.REF_AXIS[0]), meta={
    "train_runs": T.RUNS, "fit_range_mps": [T.LO, T.HI], "window_scores_loo_mse_2to10": scores,
    "rest_video": "camera/videos/track_20261215_151214.avi", "rest_seconds": T.REST_S,
    "tag1_causal_smoothing_s": T.R1_SMOOTH_S, "train_fit_2to10": fit,
    "zero_corrections_deg": {k[0]: v["delta_deg"] for k, v in log.items() if k[1] == "start"}})
os.makedirs(os.path.join(OUT, "final"), exist_ok=True)
m.save(os.path.join(OUT, "final", "physics_start_restcal.json"))
print(f"final: a={a:.2f} b={b:.3f} W={w}s ref_true={m.ref_true_deg:.3f} deg  LOO scores {scores}")
src = os.path.join(HERE, "rest_calib", "V2_both_all")
for d in sorted(os.listdir(src)):
    if d.startswith("fold_"):
        os.makedirs(os.path.join(OUT, "folds", d), exist_ok=True)
        for f in ("physics_start.json", "metrics.json"):
            shutil.copy2(os.path.join(src, d, f), os.path.join(OUT, "folds", d))
