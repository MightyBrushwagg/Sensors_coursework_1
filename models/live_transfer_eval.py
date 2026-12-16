"""Test the curves calibrated on the live run (16 Dec 14:39, after-onset holds)
on the 3 original runs, and compare with the earlier leave-one-run-out models.

None of the 3 runs was used to fit these curves -> fully independent test.
  C (refit a, b; no zero)   angle = tag9 vs tag1 - ref_true (-7.38), exactly the
                            live --no-zero angle
  D (rest zero + refit)     angle = deflection from the run's own rest (first 2 s):
                            D_start = camera 'start' angle, D_ref0 = tag-1 'ref0' angle
All: causal 0.5 s mean, v = sqrt(a tan(theta) + b), same sync and 2-10 m/s
scoring (4 Hz, VDAS samples) as train_eval.py.
Inputs (read-only): logs/runs/*, models/angles/, models/live_143902/after_onset/results.json,
models/best_rest_calib/final/physics_start_restcal.json
Outputs: models/live_143902/transfer_to_runs/
"""
import csv
import glob
import json
import os

import numpy as np

import physics_eval as PE
import train_eval as T
from wind_lut import causal_mean
from wind_physics import curve

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "live_143902", "transfer_to_runs")


def main():
    os.makedirs(OUT, exist_ok=True)
    live = json.load(open(os.path.join(HERE, "live_143902", "after_onset", "results.json")))
    C = live["variants"]["C_refit_ab"]["params_all_holds"]
    D = live["variants"]["D_zero_refit"]["params_all_holds"]
    base = json.load(open(os.path.join(HERE, "best_rest_calib", "final", "physics_start_restcal.json")))
    ref_axis, start_axis, ref_true, W = (np.array(base["ref_axis"]), np.array(base["axis"]),
                                         base["ref_true_deg"], base["window_s"])
    sync = json.load(open(os.path.join(HERE, "sync_offsets.json")))["sync_dt_s"]

    def summary(path, feat):
        rows = list(csv.DictReader(open(path)))
        return {r["test"]: r for r in rows if r["feature"] == feat and r["scope"] == "2to10"}

    earlier = {"LUT start (LOO)": summary(os.path.join(HERE, "results_summary.csv"), "start"),
               "LUT ref (LOO)": summary(os.path.join(HERE, "results_summary.csv"), "ref"),
               "Physics avg (LOO)": summary(os.path.join(HERE, "physics", "results_summary.csv"), "avg"),
               "Physics start (LOO)": summary(os.path.join(HERE, "physics", "results_summary.csv"), "start"),
               "Rest-video V2 start (LOO, best_rest_calib)": summary(
                   os.path.join(HERE, "rest_calib", "V2_both_all", "results_summary.csv"), "start"),
               "Kalman avg (LOO)": summary(os.path.join(HERE, "kalman", "results_summary.csv"), "avg")}

    res, rows_out = {}, []
    for r in T.RUNS:
        d = T.load_run(r)
        s = T.SHORT[r]
        ang = {"C_nozero": T.frame_angle(d, "ref", ref_axis) - ref_true,
               "D_start": PE.raw_angle(d, "start", start_axis),
               "D_ref0": PE.raw_angle(d, "ref0", ref_axis)}
        params = {"C_nozero": C, "D_start": D, "D_ref0": D}
        y = d["vdas_speed"]
        res[s] = {}
        for k, a in ang.items():
            x = T.at_samples(d, causal_mean(d["t"], a, W), sync[r])
            p = curve(x, params[k]["a"], params[k]["b"])
            m = T.metrics(p, y)
            res[s][k] = m
            for e, xx, g, pp in zip(d["vdas_epoch"], x, y, p):
                rows_out.append((s, k, e - d["vdas_epoch"][0], xx, g, pp))
            if k == "C_nozero":
                rest = d["t"] < T.REST_S
                res[s]["C_rest_angle_deg"] = float(np.nanmean(a[rest]))
            T.plot_series(os.path.join(OUT, f"plot_{s}_{k}.png"),
                          d["vdas_epoch"] - d["vdas_epoch"][0], p, d["vdas_epoch"] - d["vdas_epoch"][0], y,
                          f"live-calibrated curve {k} on {s} ({r})", model_label=f"live-cal {k}")
    with open(os.path.join(OUT, "predictions_4hz.csv"), "w") as fh:
        fh.write("run,variant,vdas_t_rel_s,angle_deg,ground_truth_mps,pred_mps\n")
        fh.writelines(f"{a},{b},{c:.3f},{x:.4f},{g:.4f},{p:.4f}\n" for a, b, c, x, g, p in rows_out)

    table = []
    for name, sm in earlier.items():
        v = [float(sm[s]["mse"]) for s in ("R1", "R2", "R3")]
        table.append((name, v, [float(sm[s]["bias"]) for s in ("R1", "R2", "R3")]))
    for k, lab in (("C_nozero", "Live-cal C, no zero (as wind_live --no-zero)"),
                   ("D_start", "Live-cal D, own-rest zero, start angle"),
                   ("D_ref0", "Live-cal D, own-rest zero, ref0 angle")):
        table.append((lab, [res[s][k]["2to10"]["mse"] for s in ("R1", "R2", "R3")],
                      [res[s][k]["2to10"]["bias"] for s in ("R1", "R2", "R3")]))
    json.dump({"live_C": C, "live_D": D, "ref_true_deg": ref_true, "window_s": W, "per_run": res,
               "comparison_mse_2to10": {n: {"R1": v[0], "R2": v[1], "R3": v[2], "mean": float(np.mean(v)),
                                             "bias": b} for n, v, b in table}},
              open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print(f"{'model':48s}  R1 MSE (bias)   R2 MSE (bias)   R3 MSE (bias)   mean MSE  RMSE")
    for n, v, b in table:
        print(f"{n:48s}  " + "  ".join(f"{x:.3f} ({y:+.2f})" for x, y in zip(v, b)) +
              f"   {np.mean(v):.3f}   {np.sqrt(np.mean(v)):.3f}")
    print({s: round(res[s]["C_rest_angle_deg"], 2) for s in res}, "<- C angle at rest per run (0 = matches ref_true)")


if __name__ == "__main__":
    main()
