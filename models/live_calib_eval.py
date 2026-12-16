"""Calibrate the live model on the steady speed holds of the live run
16 Dec 14:39 (video realtime/videos/live_20261216_143902.avi) and compare
RMSE with the model as it ran.

Inputs (read-only): run_out.csv (live per-frame log: angle_deg = tag 9 vs
tag 1 - ref_true, i.e. --no-zero mode), realtime/run_20261216_143937_*.csv
(logger: VDAS, Student output, aligned), models/best_rest_calib/final/.
Timing: frame time -> epoch = filename start + time_s + 1.010 s, which
reproduces the logged Student stream (mean |diff| 0.002 m/s) -> no labels used.

Variants (all keep the causal 0.5 s mean and v = sqrt(a tan(theta) + b)):
  A_live        model as it ran (official numbers from the logger's aligned.csv)
  B_rest_zero   angle re-zeroed on the first 15 s of video (tunnel off) - no speed data
  C_refit_ab    a, b refitted on the hold samples, live angle
  D_zero_refit  rest zero + a, b refitted on the holds
  E_offset      single angle offset fitted on the holds, a, b unchanged
Scored on VDAS samples with 2 <= v <= 10 m/s:
  * whole run, calibrated on all holds (in-sample for C-E)
  * leave-one-hold-out: calibrate on 6 holds, test on the 7th (honest)
Outputs: models/live_143902/
"""
import csv
import datetime
import json
import os
import zoneinfo

import numpy as np

import train_eval as T
from wind_lut import causal_mean
from wind_physics import curve, fit_curve

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "live_143902")
# --after-onset: only use/score VDAS samples after the pendulum angle first leaves
# rest (VDAS readings before that are noise: the tunnel was still off)
import sys
AFTER_ONSET = "--after-onset" in sys.argv
ONSET_DEG = 0.5            # smoothed angle > rest + 0.5 deg, held for 1 s
if AFTER_ONSET:
    OUT = os.path.join(OUT, "after_onset")
EXTRA_DT = 1.010
REST_S = 15.0
model = json.load(open(os.path.join(HERE, "best_rest_calib", "final", "physics_start_restcal.json")))
A0, B0, W = model["a"], model["b"], model["window_s"]


def load():
    ro = list(csv.DictReader(open(os.path.join(ROOT, "run_out.csv"))))
    t = np.array([float(r["time_s"]) for r in ro])
    ang = np.array([float(r["angle_deg"]) for r in ro])
    start = datetime.datetime(2026, 12, 16, 14, 39, 2, tzinfo=zoneinfo.ZoneInfo("Europe/London")).timestamp()
    v = list(csv.DictReader(open(os.path.join(ROOT, "realtime", "run_20261216_143937_vdas.csv"))))
    ve = np.array([float(r["timestamp_epoch"]) for r in v])
    vs = np.array([float(r["value_raw_mps"]) for r in v])
    al = list(csv.DictReader(open(os.path.join(ROOT, "realtime", "run_20261216_143937_aligned.csv"))))
    stud = np.array([float(r["student_mps"]) if r["student_mps"] else np.nan for r in al])
    return t + start + EXTRA_DT, ang, ve, vs, stud


def holds(ve, vs, min_s=6.0, spread=0.6):
    out, i = [], 0
    while i < len(vs):
        j = i
        while j + 1 < len(vs) and np.ptp(vs[i:j + 2]) <= spread:
            j += 1
        if ve[j] - ve[i] >= min_s:
            out.append((i, j))
        i = j + 1
    return out


def mse_scope(p, y, sel=None):
    m = np.isfinite(p) & (y >= T.LO) & (y <= T.HI)
    if sel is not None:
        m &= sel
    e = p[m] - y[m]
    return {"n": int(m.sum()), "mse": float(np.mean(e ** 2)), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e))}


def main():
    os.makedirs(OUT, exist_ok=True)
    te, ang, ve, vs, stud = load()
    rest_deg = float(np.mean(ang[te - te[0] < REST_S]))
    sm = causal_mean(te, ang, W)                      # live smoothing
    i = np.searchsorted(te, ve, side="right") - 1
    ok = (i >= 0) & (ve <= te[-1])
    x = np.full(len(ve), np.nan)
    x[ok] = sm[i[ok]]                                 # smoothed angle at each VDAS sample
    valid = np.ones(len(ve), bool)
    onset_t = None
    if AFTER_ONSET:
        above = sm > rest_deg + ONSET_DEG
        k = 0
        while k < len(te):               # first time above threshold for >= 1 s
            if above[k]:
                j = k
                while j + 1 < len(te) and above[j + 1]:
                    j += 1
                if te[j] - te[k] >= 1.0:
                    onset_t = te[k]
                    break
                k = j + 1
            else:
                k += 1
        valid = ve >= onset_t
        vs_all = vs
        vs = np.where(valid, vs, np.nan)  # pre-onset samples are neither fitted nor scored
    H = holds(ve, np.where(valid, vs, -100.0 * np.arange(len(vs))))
    hid = np.full(len(ve), -1)
    for k, (a, b) in enumerate(H):
        hid[a:b + 1] = k
    inhold = hid >= 0
    t0 = ve[0]
    hold_info = [{"t_s": [float(ve[a] - t0), float(ve[b] - t0)], "v_median": float(np.median(vs[a:b + 1])),
                  "n": int(b - a + 1), "angle_median_deg": float(np.nanmedian(x[a:b + 1]))} for a, b in H]

    def calibrate(variant, fit_sel):
        """Return predict(angle_array) for a variant, calibrated on samples fit_sel."""
        if variant == "A_live":
            return lambda q: curve(q, A0, B0), {}
        if variant == "B_rest_zero":
            return lambda q: curve(q - rest_deg, A0, B0), {"zero_deg": rest_deg}
        if variant == "C_refit_ab":
            a, b = fit_curve(np.where(fit_sel, x, np.nan), vs, T.LO, T.HI)
            return lambda q: curve(q, a, b), {"a": a, "b": b}
        if variant == "D_zero_refit":
            a, b = fit_curve(np.where(fit_sel, x - rest_deg, np.nan), vs, T.LO, T.HI)
            return lambda q: curve(q - rest_deg, a, b), {"zero_deg": rest_deg, "a": a, "b": b}
        if variant == "E_offset":
            grid = np.arange(-6, 6.001, 0.01)
            m = fit_sel & np.isfinite(x) & (vs >= T.LO) & (vs <= T.HI)
            err = [np.mean((curve(x[m] - d, A0, B0) - vs[m]) ** 2) for d in grid]
            d = float(grid[int(np.argmin(err))])
            return lambda q: curve(q - d, A0, B0), {"offset_deg": d}

    variants = ("A_live", "B_rest_zero", "C_refit_ab", "D_zero_refit", "E_offset")
    res = {"after_onset": AFTER_ONSET,
           "onset_s_since_vdas_start": None if onset_t is None else float(onset_t - t0),
           "n_vdas_samples_used": int(valid.sum()), "rest_zero_deg": rest_deg, "holds": hold_info, "extra_dt_s": EXTRA_DT, "variants": {}}
    preds = {}
    for vname in variants:
        f, params = calibrate(vname, inhold)
        p = f(x)
        preds[vname] = p
        # leave-one-hold-out
        p_lo = np.full(len(vs), np.nan)
        for k in range(len(H)):
            fk, _ = calibrate(vname, inhold & (hid != k))
            p_lo[hid == k] = fk(x[hid == k])
        r = {"params_all_holds": params,
             "whole_run_calibrated_on_all_holds": mse_scope(p, vs),
             "holds_only_calibrated_on_all_holds": mse_scope(p, vs, inhold),
             "leave_one_hold_out": mse_scope(p_lo, vs, inhold),
             "per_hold_loho_rmse": [mse_scope(p_lo, vs, hid == k)["rmse"] for k in range(len(H))]}
        res["variants"][vname] = r
    res["A_live_official_logger_aligned"] = mse_scope(stud, vs)
    if AFTER_ONSET:
        vs = vs_all
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    with open(os.path.join(OUT, "predictions_vdas_samples.csv"), "w") as fh:
        fh.write("vdas_t_rel_s,ground_truth_mps,hold_id,angle_smoothed_deg,student_logged_mps," + ",".join(variants) + "\n")
        for k in range(len(vs)):
            fh.write(f"{ve[k] - t0:.3f},{vs[k]:.4f},{hid[k]},{x[k]:.4f},{stud[k]:.4f}," +
                     ",".join(f"{preds[v][k]:.4f}" for v in variants) + "\n")

    # plot
    import cv2
    img = np.full((620, 1500, 3), 255, np.uint8)
    xr = (-2, ve[-1] - t0 + 2)
    fx, fy = T._axes(img, xr, (0, 12), "time since VDAS start (s)", "speed (m/s)",
                     "live run 16 Dec 14:39: VDAS (black), live model (red), rest zero (green), zero + hold refit (blue)")
    for k, (a, b) in enumerate(H):
        cv2.rectangle(img, (int(fx(ve[a] - t0)), 32), (int(fx(ve[b] - t0)), 36), (180, 180, 180), -1)
    for name, col, th in (("A_live", (60, 60, 230), 1), ("B_rest_zero", (40, 160, 40), 1),
                          ("D_zero_refit", (200, 110, 0), 1)):
        m = np.isfinite(preds[name])
        cv2.polylines(img, [np.stack([fx(ve[m] - t0), fy(preds[name][m])], 1).astype(np.int32)], False, col, th + 1)
    cv2.polylines(img, [np.stack([fx(ve - t0), fy(vs)], 1).astype(np.int32)], False, (0, 0, 0), 2)
    if onset_t is not None:
        px = int(fx(onset_t - t0))
        cv2.line(img, (px, 30), (px, img.shape[0] - 50), (0, 140, 255), 2)
        cv2.putText(img, "angle onset: scoring starts", (px + 5, 560), 0, 0.5, (0, 140, 255), 1)
    cv2.imwrite(os.path.join(OUT, "plot_calibrations.png"), img)

    if AFTER_ONSET:
        print(f"onset at {onset_t - t0:.2f} s after VDAS start; {int(valid.sum())} of {len(ve)} VDAS samples kept")
    print(f"rest zero {rest_deg:+.3f} deg; {len(H)} holds:",
          ", ".join(f"{h['v_median']:.2f}" for h in hold_info))
    o = res["A_live_official_logger_aligned"]
    print(f"A_live official (logger aligned): 2-10 RMSE {o['rmse']:.3f} MSE {o['mse']:.3f} bias {o['bias']:+.3f} n={o['n']}")
    for vname, r in res["variants"].items():
        w, h, l = (r["whole_run_calibrated_on_all_holds"], r["holds_only_calibrated_on_all_holds"],
                   r["leave_one_hold_out"])
        print(f"{vname:13s} whole-run RMSE {w['rmse']:.3f} (bias {w['bias']:+.2f}) | holds in-sample {h['rmse']:.3f}"
              f" | LOHO {l['rmse']:.3f} per-hold {np.round(r['per_hold_loho_rmse'], 2).tolist()} {r['params_all_holds']}")


if __name__ == "__main__":
    main()
