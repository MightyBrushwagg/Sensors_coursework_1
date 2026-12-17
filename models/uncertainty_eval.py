"""Per-reading standard uncertainty for the live model (best_rest_calib).

    u = sqrt( c0^2 + (|dv/dtheta| * s_zero)^2 + (k * |dv/dtheta| * sd_theta)^2 )   [m/s]

  c0                 speed-independent calibration / reference error
  s_zero             standard uncertainty of the angle zero (deg): hinge stiction
                     and session-to-session rest offsets (1-2 deg seen)
  |dv/dtheta|        slope of v = sqrt(a tan(theta) + b) at the current angle (m/s per deg):
                     a fixed angle error matters most at low speed, where the curve is steep
  sd_theta           std of the frame angles inside the model's 0.5 s window
                     (large during gusts/ramps, when the averaged angle lags)
Live, the uncertainty also grows while tag 9 is not seen (see wind_live.py).

Fitted by maximum Gaussian likelihood on the model's errors at VDAS samples
with 2 <= v <= 10 m/s, each data set weighted equally:
  R1, R2, R3   leave-one-run-out V2 fold models (rest_calib/V2_both_all)
  live         live run 16 Dec 14:39 as it ran (--no-zero), after the angle onset
Checked by leave-one-data-set-out coverage (|error| <= u should hold ~68%,
<= 2u ~95%).
Inputs (read-only). Outputs: models/uncertainty/
"""
import csv
import datetime
import glob
import json
import os
import zoneinfo

import numpy as np

import physics_eval as PE
import rest_calib_eval as RC
import train_eval as T
from wind_lut import causal_mean
from wind_physics import curve

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "uncertainty")


def causal_std(t, x, w):
    m = causal_mean(t, x, w)
    m2 = causal_mean(t, x * x, w)
    return np.sqrt(np.clip(m2 - m * m, 0, None))


def slope(theta_deg, a, b):
    """|dv/dtheta| in m/s per degree."""
    th = np.radians(np.clip(theta_deg, -80, 80))
    v = np.sqrt(np.clip(a * np.tan(th) + b, 0.25, None))      # avoid /0 near v = 0
    return np.abs(a / np.cos(th) ** 2 / (2 * v)) * np.pi / 180


def unc(v, theta, sd, p):
    g = slope(theta, p["a"], p["b"])
    return np.sqrt(p["c0"] ** 2 + (g * p["s_zero"]) ** 2 + (p["k"] * g * sd) ** 2)


def collect():
    """Per data set: v_pred, smoothed angle, window sd, truth, model a/b at each VDAS sample."""
    RC.REST_T, RC.REST_R9, RC.REST_R1 = RC.load_rest()
    runs = [T.load_run(r) for r in T.RUNS]
    RC.REF_AXIS[0] = T.combined_axis(runs, "ref")
    PE.raw_angle = RC.make_raw("V2_both_all", {})
    sync = json.load(open(os.path.join(HERE, "sync_offsets.json")))["sync_dt_s"]
    sets = {}
    for d in runs:
        fold = glob.glob(os.path.join(HERE, "rest_calib", "V2_both_all", f"fold_test_{T.SHORT[d['run']]}_*"))[0]
        m = json.load(open(os.path.join(fold, "physics_start.json")))
        a = PE.raw_angle(d, "start", np.array(m["axis"]))
        th = T.at_samples(d, causal_mean(d["t"], a, m["window_s"]), sync[d["run"]])
        sd = T.at_samples(d, causal_std(d["t"], a, m["window_s"]), sync[d["run"]])
        sets[T.SHORT[d["run"]]] = dict(v=curve(th, m["a"], m["b"]), th=th, sd=sd, y=d["vdas_speed"],
                                       a=m["a"], b=m["b"])
    # live run as it ran
    m = json.load(open(os.path.join(HERE, "best_rest_calib", "final", "physics_start_restcal.json")))
    ro = list(csv.DictReader(open(os.path.join(ROOT, "run_out.csv"))))
    start = datetime.datetime(2026, 12, 16, 14, 39, 2, tzinfo=zoneinfo.ZoneInfo("Europe/London")).timestamp()
    te = np.array([float(r["time_s"]) for r in ro]) + start + 1.010
    ang = np.array([float(r["angle_deg"]) for r in ro])
    v = list(csv.DictReader(open(os.path.join(ROOT, "realtime", "run_20261216_143937_vdas.csv"))))
    ve = np.array([float(r["timestamp_epoch"]) for r in v])
    vs = np.array([float(r["value_raw_mps"]) for r in v])
    onset = json.load(open(os.path.join(HERE, "live_143902", "after_onset", "results.json")))["onset_s_since_vdas_start"]
    i = np.searchsorted(te, ve, side="right") - 1
    ok = (i >= 0) & (ve <= te[-1]) & (ve - ve[0] >= onset)
    th = np.where(ok, causal_mean(te, ang, m["window_s"])[np.clip(i, 0, None)], np.nan)
    sd = np.where(ok, causal_std(te, ang, m["window_s"])[np.clip(i, 0, None)], np.nan)
    sets["live"] = dict(v=curve(th, m["a"], m["b"]), th=th, sd=sd, y=vs, a=m["a"], b=m["b"])
    for s in sets.values():
        s["m"] = np.isfinite(s["v"]) & np.isfinite(s["sd"]) & (s["y"] >= T.LO) & (s["y"] <= T.HI)
    return sets


def nll(p, sets, names):
    tot = 0.0
    for n in names:
        s = sets[n]
        m = s["m"]
        u = unc(s["v"][m], s["th"][m], s["sd"][m], {**p, "a": s["a"], "b": s["b"]})
        e = s["v"][m] - s["y"][m]
        tot += np.mean(np.log(u) + 0.5 * (e / u) ** 2)           # equal weight per data set
    return tot


def fit(sets, names):
    best = None
    for c0 in np.arange(0.05, 1.51, 0.05):
        for sz in np.arange(0.0, 4.01, 0.1):
            for k in np.arange(0.0, 3.01, 0.25):
                p = {"c0": c0, "s_zero": sz, "k": k}
                f = nll(p, sets, names)
                if best is None or f < best[0]:
                    best = (f, p)
    return {k: float(v) for k, v in best[1].items()}


def coverage(p, s):
    m = s["m"]
    u = unc(s["v"][m], s["th"][m], s["sd"][m], {**p, "a": s["a"], "b": s["b"]})
    e = np.abs(s["v"][m] - s["y"][m])
    return {"n": int(m.sum()), "within_1u": float(np.mean(e <= u)), "within_2u": float(np.mean(e <= 2 * u)),
            "mean_u": float(np.mean(u)), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "u_range": [float(np.percentile(u, 5)), float(np.percentile(u, 95))]}


def main():
    os.makedirs(OUT, exist_ok=True)
    sets = collect()
    names = list(sets)
    p_all = fit(sets, names)
    res = {"params": p_all, "fit_on": names, "coverage_fitted": {n: coverage(p_all, sets[n]) for n in names},
           "leave_one_set_out": {}}
    for n in names:
        p = fit(sets, [x for x in names if x != n])
        res["leave_one_set_out"][n] = {"params": p, "coverage": coverage(p, sets[n])}
    # constant 0.468 (what was sent) for comparison
    const = {"c0": 0.468, "s_zero": 0.0, "k": 0.0}
    res["constant_0.468"] = {n: coverage(const, sets[n]) for n in names}
    # old-runs-only fit, for reference
    p_old = fit(sets, ["R1", "R2", "R3"])
    res["fit_old_runs_only"] = {"params": p_old, "coverage_live": coverage(p_old, sets["live"])}
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    params = {"formula": "u = sqrt(c0^2 + (|dv/dtheta|*s_zero)^2 + (k*|dv/dtheta|*sd_theta)^2); "
                         "dv/dtheta in m/s per deg from v = sqrt(a tan(theta)+b); "
                         "sd_theta = std of frame angles in the model window",
              **p_all, "lost_tag_growth_mps_per_s": 2.0, "max_mps": 5.0,
              "fit_on": "R1, R2, R3 (leave-one-run-out V2 models) + live run 16 Dec 14:39 after onset, "
                        "VDAS 2-10 m/s, equal weight per data set"}
    json.dump(params, open(os.path.join(OUT, "uncertainty_params.json"), "w"), indent=1)
    print("fitted params (all 4 sets):", p_all)
    print(f"{'set':5s} {'n':>4s}  RMSE   mean u  5-95% u        within 1u  within 2u | LOSO 1u  2u   | const 0.468 1u 2u")
    for n in names:
        c, lo, k = res["coverage_fitted"][n], res["leave_one_set_out"][n]["coverage"], res["constant_0.468"][n]
        print(f"{n:5s} {c['n']:4d}  {c['rmse']:.3f}  {c['mean_u']:.3f}  {c['u_range'][0]:.2f}-{c['u_range'][1]:.2f}"
              f"      {c['within_1u']:.0%}       {c['within_2u']:.0%}    |  {lo['within_1u']:.0%}   {lo['within_2u']:.0%} "
              f"  |  {k['within_1u']:.0%}  {k['within_2u']:.0%}")
    print("old-runs-only fit:", p_old, "-> live coverage", res["fit_old_runs_only"]["coverage_live"])


if __name__ == "__main__":
    main()
