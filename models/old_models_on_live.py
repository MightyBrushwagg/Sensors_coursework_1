"""Test every earlier model (trained on the 3 original runs) on the live run
16 Dec 14:39 (realtime/videos/live_20261216_143902.avi), which none of them saw.

Models (all trained on R1+R2+R3):
  LUT start, LUT ref            40-knot monotonic table (train_eval.py method)
  Physics start / ref0 / avg    models/best/final (as saved)
  Rest-video V2 start           models/best_rest_calib/final (the model that ran live,
                                here in its start-up-zero mode, not --no-zero)
  Kalman start / ref0 / avg     kalman_eval.py method
LUT and Kalman have no all-runs model saved, so they are trained here on all
3 runs; window / filter parameters chosen by leave-one-run-out over the 3 runs.
Zero: each model's own procedure, using the first 2 s of the live video
(tunnel off, pendulum still).
Timing: logger time (video filename start + time_s + 1.010 s, which reproduces
the live Student stream); no time shift fitted to VDAS.
Scoring: VDAS 2-10 m/s, after the angle onset (26.84 s after VDAS start), plus
all samples for reference.
Inputs (read-only): realtime/run_20261216_143937_vdas.csv, the live video's poses
(models/live_143902/live_20261216_143902_tags.csv), logs/runs/*, models/*.
Outputs: models/live_143902/old_models/
"""
import csv
import datetime
import json
import os
import warnings
import zoneinfo

import numpy as np

import kalman_eval as K
import physics_eval as PE
import train_eval as T
from wind_lut import (R_to_rotvec, causal_mean, fit_lut, mean_rotation, rotvec_to_R,
                      smooth_rotations)
from wind_physics import curve, fit_curve

warnings.filterwarnings("ignore", "Mean of empty slice")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "live_143902", "old_models")
LIVE_DT = -1.010          # at_samples: video time = epoch - start + dt


def load_live():
    rows = list(csv.DictReader(open(os.path.join(HERE, "live_143902", "live_20261216_143902_tags.csv"))))
    t = np.array([float(r["time_s"]) for r in rows])

    def rot(tid):
        ok = np.array([r[f"t{tid}_ok"] == "1" for r in rows])
        R = np.full((len(rows), 3, 3), np.nan)
        R[ok] = rotvec_to_R(np.array([[float(r[f"t{tid}_r{a}"]) for a in "xyz"]
                                      for r, o in zip(rows, ok) if o]))
        return R, ok
    R9, ok9 = rot(9)
    R1, ok1 = rot(1)
    R1f, last = R1.copy(), None
    for i in range(len(R1f)):
        if ok1[i]:
            last = R1f[i]
        elif last is not None:
            R1f[i] = last
    R1f[:np.argmax(ok1)] = R1[np.argmax(ok1)]
    R1f = smooth_rotations(t, R1f, T.R1_SMOOTH_S)
    start = datetime.datetime(2026, 12, 16, 14, 39, 2, tzinfo=zoneinfo.ZoneInfo("Europe/London")).timestamp()
    v = list(csv.DictReader(open(os.path.join(ROOT, "realtime", "run_20261216_143937_vdas.csv"))))
    rest = (t < T.REST_S) & ok9
    R9_rest = mean_rotation(R9[rest])
    Rrel = np.einsum("nji,njk->nik", R1f, R9)
    Rrel_rest = mean_rotation(Rrel[rest & np.isfinite(Rrel[:, 0, 0])])
    with np.errstate(invalid="ignore"):
        rv_start = R_to_rotvec(np.einsum("ji,njk->nik", R9_rest, R9))
        rv_ref = R_to_rotvec(np.einsum("nij,kj->nik", Rrel, Rrel_rest))
    return dict(run="live_143902", t=t, start=start, R9=R9, R1=R1f, ok9=ok9, ok1=ok1,
                R9_rest=R9_rest, rv={"start": rv_start, "ref": rv_ref},
                vdas_epoch=np.array([float(r["timestamp_epoch"]) for r in v]),
                vdas_speed=np.array([float(r["value_raw_mps"]) for r in v]), video="live")


def loo_pick(runs, options, score_fn):
    """Choose the option with the lowest mean leave-one-run-out MSE (2-10 m/s)."""
    scores = []
    for opt in options:
        e = []
        for k in range(len(runs)):
            tr = [r for i, r in enumerate(runs) if i != k]
            e.append(score_fn(opt, tr, runs[k]))
        scores.append(float(np.mean(e)))
    return options[int(np.argmin(scores))], scores


def mse_mask(p, y):
    m = np.isfinite(p) & (y >= T.LO) & (y <= T.HI)
    return np.mean((p[m] - y[m]) ** 2)


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = [T.load_run(r) for r in T.RUNS]
    sync = json.load(open(os.path.join(HERE, "sync_offsets.json")))["sync_dt_s"]
    live = load_live()
    sync[live["run"]] = LIVE_DT
    y = live["vdas_speed"]
    onset = json.load(open(os.path.join(HERE, "live_143902", "after_onset", "results.json")))["onset_s_since_vdas_start"]
    after = live["vdas_epoch"] - live["vdas_epoch"][0] >= onset
    preds, info = {}, {}

    # ---- lookup tables (train_eval method) on all 3 runs
    for feat in ("start", "ref"):
        axis = T.combined_axis(runs, feat)

        def sc(w, tr, te):
            xs, ys = zip(*(T.samples(r, feat, axis, w, sync[r["run"]]) for r in tr))
            ka, kv = fit_lut(np.concatenate(xs), np.concatenate(ys))
            xt, yt = T.samples(te, feat, axis, w, sync[te["run"]])
            return mse_mask(np.interp(xt, ka, kv), yt)
        w, _ = loo_pick(runs, list(T.WINDOWS), sc)
        xs, ys = zip(*(T.samples(r, feat, axis, w, sync[r["run"]]) for r in runs))
        ka, kv = fit_lut(np.concatenate(xs), np.concatenate(ys))
        x, _ = T.samples(live, feat, axis, w, LIVE_DT)
        preds[f"LUT {feat}"] = np.where(np.isfinite(x), np.interp(x, ka, kv), np.nan)
        info[f"LUT {feat}"] = {"window_s": w, "knots": len(ka)}

    # ---- physics curves as saved in models/best/final (trained on all 3)
    for feat in ("start", "ref0"):
        m = json.load(open(os.path.join(HERE, "best", "final", f"physics_{feat}.json")))
        x, _ = PE.samples(live, feat, np.array(m["axis"]), m["window_s"], LIVE_DT)
        preds[f"Physics {feat}"] = curve(x, m["a"], m["b"])
        info[f"Physics {feat}"] = {"a": m["a"], "b": m["b"], "window_s": m["window_s"]}
    preds["Physics avg"] = np.nanmean([preds["Physics start"], preds["Physics ref0"]], 0)

    # ---- rest-video recalibrated start (best_rest_calib, start-up zero mode)
    m = json.load(open(os.path.join(HERE, "best_rest_calib", "final", "physics_start_restcal.json")))
    ref = T.frame_angle(live, "ref", np.array(m["ref_axis"]))
    delta = float(np.nanmean(ref[(live["t"] < T.REST_S)])) - m["ref_true_deg"]
    a = PE.raw_angle(live, "start", np.array(m["axis"])) + delta
    preds["Rest-video V2 start"] = curve(T.at_samples(live, causal_mean(live["t"], a, m["window_s"]), LIVE_DT),
                                         m["a"], m["b"])
    info["Rest-video V2 start"] = {"a": m["a"], "b": m["b"], "zero_delta_deg": delta}

    # ---- Kalman (kalman_eval method) on all 3 runs
    for feat in ("start", "ref0"):
        axis = T.combined_axis(runs, PE.BASE[feat])
        ang = {r["run"]: PE.raw_angle(r, feat, axis) for r in runs + [live]}
        cache = {}

        def theta(run, p):
            key = (run["run"], json.dumps(p))
            if key not in cache:
                g, th = K.run_filter(run["t"], ang[run["run"]], p)
                cache[key] = K.at_vdas(run, g, th, sync[run["run"]])
            return cache[key]

        def sc(p, tr, te):
            x = np.concatenate([theta(r, p) for r in tr])
            yy = np.concatenate([r["vdas_speed"] for r in tr])
            return mse_mask(curve(theta(te, p), *fit_curve(x, yy, T.LO, T.HI)), te["vdas_speed"])
        p, _ = loo_pick(runs, K.PARAMS, sc)
        x = np.concatenate([theta(r, p) for r in runs])
        yy = np.concatenate([r["vdas_speed"] for r in runs])
        ab = fit_curve(x, yy, T.LO, T.HI)
        preds[f"Kalman {feat}"] = curve(theta(live, p), *ab)
        info[f"Kalman {feat}"] = {"filter": p, "a": ab[0], "b": ab[1]}
        print(f"Kalman {feat}: filter {p}", flush=True)
    preds["Kalman avg"] = np.nanmean([preds["Kalman start"], preds["Kalman ref0"]], 0)

    # ---- the live-session calibration (in-sample on this run, for reference)
    lc = json.load(open(os.path.join(HERE, "live_143902", "after_onset", "results.json")))
    D = lc["variants"]["D_zero_refit"]["params_all_holds"]
    m = json.load(open(os.path.join(HERE, "best_rest_calib", "final", "physics_start_restcal.json")))
    x, _ = PE.samples(live, "ref0", np.array(m["ref_axis"]), 0.5, LIVE_DT)
    preds["Live-cal D ref0 (in-sample)"] = curve(x, D["a"], D["b"])

    # live as it actually ran (logger aligned.csv)
    al = list(csv.DictReader(open(os.path.join(ROOT, "realtime", "run_20261216_143937_aligned.csv"))))
    preds["As run live (--no-zero)"] = np.array([float(r["student_mps"]) if r["student_mps"] else np.nan for r in al])

    res = {}
    for k, p in preds.items():
        res[k] = {"after_onset": T.metrics(np.where(after, p, np.nan), y)["2to10"],
                  "all_samples": T.metrics(p, y)["2to10"], "info": info.get(k, {})}
    json.dump({"onset_s": onset, "timing_dt": LIVE_DT, "models": res}, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    with open(os.path.join(OUT, "predictions_vdas_samples.csv"), "w") as fh:
        keys = list(preds)
        fh.write("vdas_t_rel_s,ground_truth_mps,after_onset," + ",".join(k.replace(",", "") for k in keys) + "\n")
        for i in range(len(y)):
            fh.write(f"{live['vdas_epoch'][i] - live['vdas_epoch'][0]:.3f},{y[i]:.4f},{int(after[i])}," +
                     ",".join(f"{preds[k][i]:.4f}" for k in keys) + "\n")
    # check: our re-extracted no-zero angle vs the live log angle
    ro = list(csv.DictReader(open(os.path.join(ROOT, "run_out.csv"))))
    rt = np.array([float(r["time_s"]) for r in ro])
    ra = np.array([float(r["angle_deg"]) for r in ro])
    mine = T.frame_angle(live, "ref", np.array(m["ref_axis"])) - m["ref_true_deg"]
    mi = np.interp(rt, live["t"], mine)
    print(f"re-extracted vs live-logged no-zero angle: median |diff| {np.nanmedian(np.abs(mi - ra)):.3f} deg, "
          f"mean diff {np.nanmean(mi - ra):+.3f} deg")

    print(f"\n{'model':32s} after onset: RMSE  MSE    bias   | all samples RMSE")
    for k, r in sorted(res.items(), key=lambda kv: kv[1]["after_onset"]["mse"]):
        a, b = r["after_onset"], r["all_samples"]
        print(f"{k:32s}  {a['rmse']:.3f}  {a['mse']:.3f}  {a['bias']:+.2f}  | {b['rmse']:.3f}")

    import cv2
    img = np.full((620, 1500, 3), 255, np.uint8)
    tv = live["vdas_epoch"] - live["vdas_epoch"][0]
    fx, fy = T._axes(img, (-2, tv[-1] + 2), (0, 12), "time since VDAS start (s)", "speed (m/s)",
                     "earlier models on live run: VDAS (black), Physics avg (green), Rest-video V2 (red), LUT start (orange), as run live (grey)")
    for k, col in (("As run live (--no-zero)", (170, 170, 170)), ("LUT start", (0, 140, 255)),
                   ("Physics avg", (40, 160, 40)), ("Rest-video V2 start", (60, 60, 230))):
        mm = np.isfinite(preds[k])
        cv2.polylines(img, [np.stack([fx(tv[mm]), fy(preds[k][mm])], 1).astype(np.int32)], False, col, 2)
    cv2.polylines(img, [np.stack([fx(tv), fy(y)], 1).astype(np.int32)], False, (0, 0, 0), 2)
    px = int(fx(onset))
    cv2.line(img, (px, 30), (px, 570), (200, 120, 0), 1)
    cv2.imwrite(os.path.join(OUT, "plot_old_models.png"), img)


if __name__ == "__main__":
    main()
