"""Leave-one-run-out test of the physics-shaped curve v = sqrt(a*tan(theta)+b)
with per-session re-zeroed angles ('start' and 'ref0'), plus their average
('avg'). Same folds, sync, windows and scoring (2-10 m/s) as train_eval.py,
so results compare directly with the lookup-table set (which is left as is).

Inputs (read-only): logs/runs/*, models/angles/<run>_tags.csv,
                    models/sync_offsets.json (from train_eval.py)
Outputs: models/physics/...
"""
import csv
import json
import os

import warnings

import numpy as np

import train_eval as T
from wind_lut import causal_mean, hinge_axis
from wind_physics import WindPhysics, curve, fit_curve

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "physics")
FEATURES = ("start", "ref0")
BASE = {"start": "start", "ref0": "ref"}       # which hinge axis / raw angle
# nanmean of the two features is all-NaN outside video coverage: expected
warnings.filterwarnings("ignore", "Mean of empty slice")


def raw_angle(run, feat, axis):
    a = T.frame_angle(run, BASE[feat], axis)
    if feat == "ref0":
        rest = (run["t"] < T.REST_S) & np.isfinite(a)
        a = a - np.mean(a[rest])
    return a


def samples(run, feat, axis, w, dt):
    return T.at_samples(run, causal_mean(run["t"], raw_angle(run, feat, axis), w), dt), run["vdas_speed"]


def choose_window(train, feat, axis, sync):
    scores = {}
    for w in T.WINDOWS:
        errs = []
        for a, b in ((0, 1), (1, 0)):
            xa, ya = samples(train[a], feat, axis, w, sync[train[a]["run"]])
            xb, yb = samples(train[b], feat, axis, w, sync[train[b]["run"]])
            p = curve(xb, *fit_curve(xa, ya, T.LO, T.HI))
            m = np.isfinite(p) & (yb >= T.LO) & (yb <= T.HI)
            errs.append(np.mean((p[m] - yb[m]) ** 2))
        scores[w] = float(np.mean(errs))
    return min(scores, key=scores.get), scores


def main():
    os.makedirs(OUT, exist_ok=True)
    data = {r: T.load_run(r) for r in T.RUNS}
    sync = json.load(open(os.path.join(HERE, "sync_offsets.json")))["sync_dt_s"]
    summary = []
    for test in T.RUNS:
        trn = [r for r in T.RUNS if r != test]
        train = [data[r] for r in trn]
        te = data[test]
        trs = "+".join(T.SHORT[r] for r in trn)
        fold_dir = os.path.join(OUT, f"fold_test_{T.SHORT[test]}_train_{trs}")
        os.makedirs(fold_dir, exist_ok=True)
        fm = {"test_run": test, "train_runs": trn, "features": {}}
        preds = {}          # feat -> (p4 synced, p4 filename, p200 per grid, grid info)
        t_grid = np.arange(te["t"][0], te["t"][-1], 1 / T.OUT_HZ)
        ig = np.searchsorted(te["t"], t_grid, side="right") - 1
        ep = te["start"] + t_grid - sync[test]
        j = np.searchsorted(te["vdas_epoch"], ep, side="right") - 1
        inside = (j >= 0) & (ep <= te["vdas_epoch"][-1] + 0.25)
        g200 = np.where(inside, te["vdas_speed"][np.clip(j, 0, None)], np.nan)

        for feat in FEATURES:
            axis = T.combined_axis(train, BASE[feat])
            w, wscores = choose_window(train, feat, axis, sync)
            xs, ys = zip(*(samples(r, feat, axis, w, sync[r["run"]]) for r in train))
            xtr, ytr = np.concatenate(xs), np.concatenate(ys)
            a, b = fit_curve(xtr, ytr, T.LO, T.HI)
            model = WindPhysics(feat, axis, a, b, w, meta={
                "train_runs": trn, "fit_range_mps": [T.LO, T.HI],
                "window_scores_inner_cv_mse_2to10": wscores, "rest_seconds": T.REST_S,
                "tag1_causal_smoothing_s": T.R1_SMOOTH_S,
                "note": "call set_rest() with tunnel-off frames (R9, and R1 for ref0) before use"})
            model.save(os.path.join(fold_dir, f"physics_{feat}.json"))

            # test: rest pose from the test run's own first seconds (label-free)
            ang_s = causal_mean(te["t"], raw_angle(te, feat, axis), w)
            pf = model.predict_angle(ang_s)
            res = {"window_s": w, "a": a, "b": b, "axis": axis.tolist(),
                   "train_fit": T.metrics(curve(xtr, a, b), ytr)}
            p4 = {}
            for label, dt in (("synced", sync[test]), ("filename_only", 0.0)):
                x4 = T.at_samples(te, ang_s, dt)
                p4[label] = model.predict_angle(x4)
                res[f"test_4hz_{label}"] = T.metrics(p4[label], te["vdas_speed"])
                if label == "synced":
                    x4s = x4
            p200 = pf[ig]
            res["test_200hz_vs_held_vdas"] = T.metrics(p200, g200)
            preds[feat] = (p4, p200, x4s, ang_s[ig])
            fm["features"][feat] = res

            kx = np.linspace(np.nanmin(np.r_[xtr, x4s]), np.nanmax(np.r_[xtr, x4s]), 200)
            T.plot_lut(os.path.join(fold_dir, f"plot_curve_{feat}.png"), xtr, ytr, x4s,
                       te["vdas_speed"], kx, curve(kx, a, b),
                       f"{feat} physics v=sqrt(a tan + b)  a={a:.1f} b={b:.1f}  train {trs} test {T.SHORT[test]} W={w}s",
                       model_label="physics curve")

        # average of the two features
        p4avg = {k: np.nanmean([preds[f][0][k] for f in FEATURES], 0) for k in ("synced", "filename_only")}
        p200avg = np.nanmean([preds[f][1] for f in FEATURES], 0)
        fm["features"]["avg"] = {"window_s": "per feature", "test_4hz_synced": T.metrics(p4avg["synced"], te["vdas_speed"]),
                                 "test_4hz_filename_only": T.metrics(p4avg["filename_only"], te["vdas_speed"]),
                                 "test_200hz_vs_held_vdas": T.metrics(p200avg, g200)}
        preds["avg"] = ({**p4avg}, p200avg, np.full(len(te["vdas_speed"]), np.nan), np.full(len(t_grid), np.nan))

        t0 = te["vdas_epoch"][0]
        for feat in FEATURES + ("avg",):
            p4, p200, x4, a200 = preds[feat]
            with open(os.path.join(fold_dir, f"predictions_4hz_{feat}.csv"), "w") as fh:
                fh.write("vdas_epoch,vdas_t_rel_s,angle_deg,ground_truth_mps,pred_mps,error_mps\n")
                for e, a_, g, p in zip(te["vdas_epoch"], x4, te["vdas_speed"], p4["synced"]):
                    fh.write(f"{e:.6f},{e - t0:.3f},{a_:.4f},{g:.4f},{p:.4f},{p - g:.4f}\n")
            with open(os.path.join(fold_dir, f"predictions_200hz_{feat}.csv"), "w") as fh:
                fh.write("video_t_s,epoch_s,angle_smoothed_deg,pred_mps,vdas_held_mps\n")
                for tg, e, a_, p, g in zip(t_grid, ep, a200, p200, g200):
                    fh.write(f"{tg:.4f},{e:.4f},{a_:.4f},{p:.4f},{'' if np.isnan(g) else f'{g:.4f}'}\n")
            T.plot_series(os.path.join(fold_dir, f"plot_timeseries_{feat}.png"),
                          (ep - t0)[inside], p200[inside], te["vdas_epoch"] - t0, te["vdas_speed"],
                          f"physics {feat} on unseen {T.SHORT[test]} ({test})", model_label="physics")
            r = fm["features"][feat]
            for scope in ("all", "2to10", "outside"):
                m, mf, m2 = (r["test_4hz_synced"][scope], r["test_4hz_filename_only"][scope],
                             r["test_200hz_vs_held_vdas"][scope])
                summary.append({"test": T.SHORT[test], "train": trs, "feature": feat,
                                "window_s": r["window_s"], "scope": scope, "n": m["n"],
                                "mse": m.get("mse"), "rmse": m.get("rmse"), "mae": m.get("mae"),
                                "bias": m.get("bias"), "r2": m.get("r2"), "max_abs": m.get("max_abs"),
                                "within_0.5": m.get("within_0.5"), "within_1.0": m.get("within_1.0"),
                                "mse_filename_sync": mf.get("mse"), "mse_200hz": m2.get("mse")})
            print(f"test {T.SHORT[test]} {feat:5s} W={r['window_s']}: 2-10 MSE "
                  f"{r['test_4hz_synced']['2to10']['mse']:.3f} RMSE {r['test_4hz_synced']['2to10']['rmse']:.3f} "
                  f"bias {r['test_4hz_synced']['2to10']['bias']:+.3f}")
        json.dump(fm, open(os.path.join(fold_dir, "metrics.json"), "w"), indent=1)

    with open(os.path.join(OUT, "results_summary.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)


if __name__ == "__main__":
    main()
