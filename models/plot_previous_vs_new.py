"""Figure: previous models vs the new live model (best_rest_calib + per-reading
uncertainty) on the live run 16 Dec 14:39. Inputs (read-only):
live_143902/old_models/{predictions_vdas_samples.csv,results.json}, run_out.csv,
realtime/run_20261216_143937_vdas.csv, best_rest_calib, uncertainty params.
Output: live_143902/plot_previous_vs_new.png"""
import csv
import datetime
import json
import os
import zoneinfo

import cv2
import numpy as np

import uncertainty_eval as UE
from wind_lut import causal_mean
from wind_physics import curve

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P = list(csv.DictReader(open(os.path.join(HERE, "live_143902/old_models/predictions_vdas_samples.csv"))))
RES = json.load(open(os.path.join(HERE, "live_143902/old_models/results.json")))
R, onset = RES["models"], RES["onset_s"]
tv = np.array([float(r["vdas_t_rel_s"]) for r in P])
y = np.array([float(r["ground_truth_mps"]) for r in P])
after = np.array([r["after_onset"] == "1" for r in P])


def col(k):
    return np.array([float(r[k]) for r in P])


# per-reading uncertainty of the new model, from the live angle log (as wind_live.py computes it)
m = json.load(open(os.path.join(HERE, "best_rest_calib/final/physics_start_restcal.json")))
up = json.load(open(os.path.join(HERE, "uncertainty/uncertainty_params.json")))
ro = list(csv.DictReader(open(os.path.join(ROOT, "run_out.csv"))))
st = datetime.datetime(2026, 12, 16, 14, 39, 2, tzinfo=zoneinfo.ZoneInfo("Europe/London")).timestamp()
te = np.array([float(r["time_s"]) for r in ro]) + st + 1.010
ang = np.array([float(r["angle_deg"]) for r in ro])
ve = np.array([float(r["timestamp_epoch"]) for r in
               csv.DictReader(open(os.path.join(ROOT, "realtime/run_20261216_143937_vdas.csv")))])
i = np.searchsorted(te, ve, side="right") - 1
ok = (i >= 0) & (ve <= te[-1])
th = np.where(ok, causal_mean(te, ang, 0.5)[np.clip(i, 0, None)], np.nan)
sd = np.where(ok, UE.causal_std(te, ang, 0.5)[np.clip(i, 0, None)], np.nan)
new = col("As run live (--no-zero)")
u = np.minimum(UE.unc(curve(th, m["a"], m["b"]), th, sd, {**up, "a": m["a"], "b": m["b"]}), up["max_mps"])
sel = after & np.isfinite(new) & (y >= 2) & (y <= 10)
cov1 = np.mean(np.abs(new[sel] - y[sel]) <= u[sel])
cov2 = np.mean(np.abs(new[sel] - y[sel]) <= 2 * u[sel])

W, H, L, RM = 1650, 1100, 70, 390
img = np.full((H, W, 3), 255, np.uint8)
xr, yr = (-2, tv[-1] + 2), (0, 12)


def axes(T, B, title):
    fx = lambda x: (L + (np.asarray(x) - xr[0]) / (xr[1] - xr[0]) * (W - L - RM)).astype(np.int32)
    fy = lambda q: (B - (np.asarray(q) - yr[0]) / (yr[1] - yr[0]) * (B - T)).astype(np.int32)
    ov = img.copy()
    cv2.rectangle(ov, (L + 1, T + 1), (int(fx(onset)), B - 1), (225, 225, 225), -1)
    cv2.addWeighted(ov, 0.6, img, 0.4, 0, img)
    for q in range(0, 13, 2):
        cv2.line(img, (L, int(fy(q))), (W - RM, int(fy(q))), (215, 215, 215), 1)
        cv2.putText(img, str(q), (40, int(fy(q)) + 5), 0, 0.45, (0, 0, 0), 1)
    for x in range(0, int(tv[-1]) + 1, 10):
        cv2.putText(img, str(x), (int(fx(x)) - 8, B + 18), 0, 0.42, (0, 0, 0), 1)
    cv2.putText(img, title, (L, T - 12), 0, 0.6, (0, 0, 0), 1)
    cv2.putText(img, "m/s", (8, int(fy(7))), 0, 0.45, (0, 0, 0), 1)
    return fx, fy


def frame(T, B):
    cv2.rectangle(img, (L, T), (W - RM, B), (0, 0, 0), 1)
    cv2.putText(img, "before angle onset: tunnel off, not scored", (L + 8, T + 20), 0, 0.42, (110, 110, 110), 1)


def line(fx, fy, q, c, t=2):
    mm = np.isfinite(q)
    cv2.polylines(img, [np.stack([fx(tv[mm]), fy(q[mm])], 1)], False, c, t, cv2.LINE_AA)


def legend(x, y0, items):
    for j, (lab, c) in enumerate(items):
        yy = y0 + j * 26
        cv2.line(img, (x, yy), (x + 30, yy), c, 6 if "band" in lab else 3)
        cv2.putText(img, lab, (x + 38, yy + 5), 0, 0.45, (0, 0, 0), 1)


fx, fy = axes(40, 500, "Live run 16 Dec 14:39: previous models vs the new live model")
models = [("LUT start", "LUT start", (0, 165, 255)), ("Kalman avg", "Kalman avg", (200, 0, 200)),
          ("Physics avg", "Physics avg (best/final)", (40, 160, 40)),
          ("Live-cal D ref0 (in-sample)", "Hold calibration D*", (200, 140, 0)),
          ("As run live (--no-zero)", "NEW live model", (40, 40, 220))]
for k, lab, c in models:
    line(fx, fy, col(k), c)
line(fx, fy, y, (0, 0, 0), 3)
frame(40, 500)
cv2.putText(img, "RMSE after onset, 2-10 m/s:", (W - RM + 15, 40), 0, 0.45, (0, 0, 0), 1)
legend(W - RM + 15, 66, [("VDAS ground truth", (0, 0, 0))] +
       [(f"{lab}  {R[k]['after_onset']['rmse']:.2f} m/s", c) for k, lab, c in models])
cv2.putText(img, "* fitted on this run's holds", (W - RM + 15, 66 + 6 * 26 + 4), 0, 0.42, (90, 90, 90), 1)
cv2.putText(img, "NEW = best_rest_calib (as run)", (W - RM + 15, 66 + 7 * 26 + 4), 0, 0.42, (90, 90, 90), 1)

fx, fy = axes(580, 1040, "NEW live model with its per-reading uncertainty (+/-1u dark, +/-2u light)")
mm = np.isfinite(new) & np.isfinite(u)
for kk, shade in ((2, (228, 228, 252)), (1, (185, 185, 245))):
    up_ = np.stack([fx(tv[mm]), fy(np.clip(new[mm] + kk * u[mm], 0, 12))], 1)
    lo_ = np.stack([fx(tv[mm][::-1]), fy(np.clip(new[mm][::-1] - kk * u[mm][::-1], 0, 12))], 1)
    cv2.fillPoly(img, [np.concatenate([up_, lo_])], shade)
line(fx, fy, new, (40, 40, 220))
line(fx, fy, y, (0, 0, 0), 3)
frame(580, 1040)
legend(W - RM + 15, 610, [("VDAS ground truth", (0, 0, 0)), ("NEW live model", (40, 40, 220)),
                          ("+/-1u band", (185, 185, 245)), ("+/-2u band", (228, 228, 252))])
for j, s in enumerate([f"RMSE after onset {R['As run live (--no-zero)']['after_onset']['rmse']:.2f} m/s",
                       f"within +/-1u: {cov1:.0%}  (target 68%)", f"within +/-2u: {cov2:.0%}  (target 95%)",
                       "u = sqrt(0.30^2 + (slope x 1.8 deg)^2)", "slope = dv/dtheta of the model curve"]):
    cv2.putText(img, s, (W - RM + 15, 740 + j * 24), 0, 0.45, (0, 0, 0), 1)
cv2.putText(img, "time since VDAS start (s)", (W // 2 - 250, H - 15), 0, 0.55, (0, 0, 0), 1)
cv2.imwrite(os.path.join(HERE, "live_143902/plot_previous_vs_new.png"), img)
print(f"saved; coverage 1u {cov1:.1%} 2u {cov2:.1%}")
