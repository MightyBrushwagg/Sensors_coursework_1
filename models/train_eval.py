"""Leave-one-run-out lookup-table training and testing.

For each of the 3 folds (train on 2 runs, test on the unseen 3rd) and for
each angle feature ('start', 'ref'):
  * hinge axis estimated from the two TRAINING runs only (label-free)
  * smoothing window chosen by inner leave-one-out on the two training runs
  * monotonic LUT fitted on both training runs
  * tested on the held-out run: at the VDAS samples (4 Hz) and as a causal
    200 Hz output stream
Inputs (read-only): logs/runs/*, models/angles/<run>_tags.csv
Outputs: models/fold_test_<run>/..., models/results_summary.csv, models/RESULTS.md
"""
import csv
import glob
import json
import os
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from wind_lut import (WindLUT, R_to_rotvec, angle_ref, angle_start, causal_mean,
                      fit_lut, hinge_axis, mean_rotation, rotvec_to_R, smooth_rotations)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "logs", "runs", "run_*")))
SHORT = {r: f"R{i + 1}" for i, r in enumerate(RUNS)}
FEATURES = ("start", "ref")
WINDOWS = (0.1, 0.25, 0.5, 1.0, 2.0)
R1_SMOOTH_S = 1.0    # causal smoothing of fixed tag-1 pose
REST_S = 2.0          # first seconds of each video = tunnel off -> rest pose
SYNC_SEARCH = 6.0     # +/- s around the filename timestamp
LO, HI = 2.0, 10.0    # examined range: errors only counted for 2 <= VDAS <= 10 m/s
OUT_HZ = 200.0
TZ = ZoneInfo("Europe/London")


# ----------------------------------------------------------------- loading
def load_run(run):
    d = os.path.join(ROOT, "logs", "runs", run)
    video = glob.glob(os.path.join(d, "track_*.avi"))[0]
    stamp = re.search(r"track_(\d{8}_\d{6})", video).group(1)
    start = datetime.strptime(stamp, "%Y%m%d_%H%M%S").replace(tzinfo=TZ).timestamp()

    rows = list(csv.DictReader(open(os.path.join(HERE, "angles", f"{run}_tags.csv"))))
    t = np.array([float(r["time_s"]) for r in rows])

    def rot(tid):
        ok = np.array([r[f"t{tid}_ok"] == "1" for r in rows])
        rv = np.full((len(rows), 3), np.nan)
        rv[ok] = [[float(r[f"t{tid}_r{a}"]) for a in "xyz"] for r, o in zip(rows, ok) if o]
        R = np.full((len(rows), 3, 3), np.nan)
        R[ok] = rotvec_to_R(rv[ok])
        return R, ok

    R9, ok9 = rot(9)
    R1, ok1 = rot(1)
    # tag 1 is fixed: hold its last pose through missed detections (causal)
    R1f = R1.copy()
    last = None
    for i in range(len(R1f)):
        if ok1[i]:
            last = R1f[i]
        elif last is not None:
            R1f[i] = last
    first = np.argmax(ok1)
    R1f[:first] = R1[first]
    R1f = smooth_rotations(t, R1f, R1_SMOOTH_S)

    v = list(csv.DictReader(open(glob.glob(os.path.join(d, "*_vdas.csv"))[0])))
    ve = np.array([float(r["timestamp_epoch"]) for r in v])
    vs = np.array([float(r["value_raw_mps"]) for r in v])

    rest = (t < REST_S) & ok9
    R9_rest = mean_rotation(R9[rest])
    Rrel = np.einsum("nji,njk->nik", R1f, R9)
    Rrel_rest = mean_rotation(Rrel[rest & np.isfinite(Rrel[:, 0, 0])])
    with np.errstate(invalid="ignore"):
        rv_start = R_to_rotvec(np.einsum("ji,njk->nik", R9_rest, R9))
        rv_ref = R_to_rotvec(np.einsum("nij,kj->nik", Rrel, Rrel_rest))   # tag-1 frame
    return dict(run=run, t=t, start=start, R9=R9, R1=R1f, ok9=ok9, ok1=ok1,
                R9_rest=R9_rest, rv={"start": rv_start, "ref": rv_ref},
                vdas_epoch=ve, vdas_speed=vs, video=os.path.basename(video))


def frame_angle(run, feature, axis):
    with np.errstate(invalid="ignore"):
        if feature == "start":
            return angle_start(run["R9"], run["R9_rest"], axis)
        return angle_ref(run["R9"], run["R1"], axis)


def at_samples(run, series, dt):
    """Value of a per-frame series at each VDAS sample (last frame <= time)."""
    tau = run["vdas_epoch"] - run["start"] + dt
    i = np.searchsorted(run["t"], tau, side="right") - 1
    ok = (i >= 0) & (tau <= run["t"][-1])
    out = np.full(len(tau), np.nan)
    out[ok] = series[i[ok]]
    return out


def find_sync(run):
    """Clock offset + VDAS lag: maximise corr(angle, speed^2), own label-free axis."""
    ang = causal_mean(run["t"], frame_angle(run, "start", hinge_axis(run["rv"]["start"])), 0.25)
    best = (-2, 0.0)
    for dt in np.arange(-SYNC_SEARCH, SYNC_SEARCH + 1e-9, 0.025):
        a = at_samples(run, ang, dt)
        m = np.isfinite(a)
        if m.sum() < 50:
            continue
        c = np.corrcoef(a[m], run["vdas_speed"][m] ** 2)[0, 1]
        if c > best[0]:
            best = (c, dt)
    return float(best[1]), float(best[0])


def combined_axis(runs, feature):
    rv = np.concatenate([r["rv"][feature] for r in runs])
    return hinge_axis(rv)


def samples(run, feature, axis, window, dt):
    ang = causal_mean(run["t"], frame_angle(run, feature, axis), window)
    return at_samples(run, ang, dt), run["vdas_speed"]


def metrics(pred, gt):
    m = np.isfinite(pred) & np.isfinite(gt)
    out = {}
    for name, sel in (("all", m), ("2to10", m & (gt >= LO) & (gt <= HI)), ("outside", m & ((gt < LO) | (gt > HI)))):
        e = pred[sel] - gt[sel]
        if sel.sum() == 0:
            out[name] = {"n": 0}
            continue
        ss = np.sum((gt[sel] - gt[sel].mean()) ** 2)
        out[name] = {"n": int(sel.sum()), "mse": float(np.mean(e ** 2)), "rmse": float(np.sqrt(np.mean(e ** 2))),
                     "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e)),
                     "max_abs": float(np.max(np.abs(e))),
                     "r2": float(1 - np.sum(e ** 2) / ss) if ss > 0 else float("nan"),
                     "within_0.5": float(np.mean(np.abs(e) <= 0.5)),
                     "within_1.0": float(np.mean(np.abs(e) <= 1.0)),
                     "mape_pct": float(np.mean(np.abs(e) / np.maximum(gt[sel], 0.1)) * 100)}
    return out


def choose_window(train, feature, axis, sync):
    scores = {}
    for w in WINDOWS:
        errs = []
        for a, b in ((0, 1), (1, 0)):
            xa, ya = samples(train[a], feature, axis, w, sync[train[a]["run"]])
            ka, kv = fit_lut(xa, ya)
            xb, yb = samples(train[b], feature, axis, w, sync[train[b]["run"]])
            p = np.interp(xb, ka, kv)
            m = np.isfinite(xb) & (yb >= LO) & (yb <= HI)
            errs.append(np.sqrt(np.mean((p[m] - yb[m]) ** 2)))
        scores[w] = float(np.mean(errs))
    return min(scores, key=scores.get), scores


# ----------------------------------------------------------------- plots (cv2)
def _canvas(w=900, h=560):
    return np.full((h, w, 3), 255, np.uint8)


def _axes(img, xr, yr, xlabel, ylabel, title, pad=(70, 30, 30, 50)):
    L, T, R, B = pad
    h, w = img.shape[:2]
    cv2.rectangle(img, (L, T), (w - R, h - B), (0, 0, 0), 1)
    fx = lambda x: L + (np.asarray(x) - xr[0]) / (xr[1] - xr[0]) * (w - L - R)
    fy = lambda y: h - B - (np.asarray(y) - yr[0]) / (yr[1] - yr[0]) * (h - T - B)
    for v in np.linspace(*xr, 6):
        cv2.putText(img, f"{v:.3g}", (int(fx(v)) - 15, h - B + 18), 0, 0.4, (0, 0, 0), 1)
    for v in np.linspace(*yr, 6):
        cv2.putText(img, f"{v:.3g}", (5, int(fy(v)) + 4), 0, 0.4, (0, 0, 0), 1)
    cv2.putText(img, xlabel, (w // 2 - 60, h - 10), 0, 0.5, (0, 0, 0), 1)
    cv2.putText(img, ylabel, (5, T - 10), 0, 0.5, (0, 0, 0), 1)
    cv2.putText(img, title, (L + 5, T + 18), 0, 0.5, (0, 0, 0), 1)
    return fx, fy


def plot_lut(path, xtr, ytr, xte, yte, ka, kv, title, model_label="LUT"):
    img = _canvas()
    xs = np.concatenate([xtr[np.isfinite(xtr)], xte[np.isfinite(xte)], ka])
    xr = (np.floor(xs.min()) - 1, np.ceil(xs.max()) + 1)
    yr = (0, 12)
    fx, fy = _axes(img, xr, yr, "angle (deg)", "speed (m/s)", title)
    for x, y, col in ((xtr, ytr, (200, 160, 120)), (xte, yte, (60, 60, 230))):
        m = np.isfinite(x)
        for px, py in zip(fx(x[m]), fy(y[m])):
            cv2.circle(img, (int(px), int(py)), 2, col, -1)
    pts = np.stack([fx(ka), fy(kv)], 1).astype(np.int32)
    cv2.polylines(img, [pts], False, (0, 120, 0), 2)
    cv2.putText(img, f"blue: train  red: test  green: {model_label}", (450, 70), 0, 0.5, (0, 0, 0), 1)
    cv2.imwrite(path, img)


def plot_series(path, t_hi, p_hi, t_gt, gt, title, model_label="LUT"):
    img = _canvas(1400, 500)
    xr = (0, max(t_gt.max(), 1))
    fx, fy = _axes(img, xr, (0, 12), "time since VDAS start (s)", "speed (m/s)", title)
    m = np.isfinite(p_hi)
    cv2.polylines(img, [np.stack([fx(t_hi[m]), fy(p_hi[m])], 1).astype(np.int32)], False, (60, 60, 230), 1)
    cv2.polylines(img, [np.stack([fx(t_gt), fy(gt)], 1).astype(np.int32)], False, (0, 0, 0), 2)
    cv2.putText(img, f"black: VDAS ground truth   red: {model_label} prediction (200 Hz)", (700, 70), 0, 0.5, (0, 0, 0), 1)
    cv2.imwrite(path, img)


# ----------------------------------------------------------------- main
def main():
    data = {r: load_run(r) for r in RUNS}
    sync = {}
    diag = {}
    for r, d in data.items():
        dt, c = find_sync(d)
        sync[r] = dt
        rest = d["t"] < REST_S
        diag[r] = {"short": SHORT[r], "video": d["video"], "frames": int(len(d["t"])),
                   "tag9_detect": float(d["ok9"].mean()), "tag1_detect": float(d["ok1"].mean()),
                   "sync_dt_s": dt, "sync_corr": c,
                   "video_start_minus_vdas_start_s": float(d["start"] - d["vdas_epoch"][0]),
                   "own_axis_start": hinge_axis(d["rv"]["start"]).tolist(),
                   "own_axis_ref": hinge_axis(d["rv"]["ref"]).tolist(),
                   "rest_frames": int((rest & d["ok9"]).sum())}
        print(SHORT[r], r, f"sync dt {dt:+.3f} s (corr {c:.3f})")
    json.dump(diag, open(os.path.join(HERE, "run_diagnostics.json"), "w"), indent=1)

    summary = []
    for test in RUNS:
        train_names = [r for r in RUNS if r != test]
        train = [data[r] for r in train_names]
        te = data[test]
        tag = f"test_{SHORT[test]}_train_{'+'.join(SHORT[r] for r in train_names)}"
        fold_dir = os.path.join(HERE, f"fold_{tag}")
        os.makedirs(fold_dir, exist_ok=True)
        fold_metrics = {"test_run": test, "train_runs": train_names, "features": {}}
        for feat in FEATURES:
            axis = combined_axis(train, feat)
            w, wscores = choose_window(train, feat, axis, sync)
            xs, ys = zip(*(samples(r, feat, axis, w, sync[r["run"]]) for r in train))
            xtr, ytr = np.concatenate(xs), np.concatenate(ys)
            ka, kv = fit_lut(xtr, ytr)
            model = WindLUT(feat, axis, ka, kv, w, meta={
                "train_runs": train_names, "window_scores_inner_cv_rmse_2to10": wscores,
                "rest_seconds_for_start_feature": REST_S, "tag1_causal_smoothing_s": R1_SMOOTH_S,
                "note": "'start' needs set_rest() from tunnel-off frames; 'ref' needs tag 1 pose."})
            model.save(os.path.join(fold_dir, f"lut_{feat}.json"))
            with open(os.path.join(fold_dir, f"lut_{feat}.csv"), "w") as fh:
                fh.write("angle_deg,speed_mps\n")
                fh.writelines(f"{a:.4f},{v:.4f}\n" for a, v in zip(ka, kv))

            # ---- test: per-frame causal angle -> LUT
            model.R9_rest = te["R9_rest"]
            ang_f = frame_angle(te, feat, axis)
            ang_s = causal_mean(te["t"], ang_f, w)
            pred_f = model.lookup(ang_s)
            res = {"window_s": w, "axis": axis.tolist(), "lut_knots": len(ka),
                   "train_fit": metrics(np.interp(xtr, ka, kv), ytr)}
            for label, dt in (("synced", sync[test]), ("filename_only", 0.0)):
                x4 = at_samples(te, ang_s, dt)
                p4 = model.lookup(x4)
                res[f"test_4hz_{label}"] = metrics(p4, te["vdas_speed"])
                if label == "synced":
                    with open(os.path.join(fold_dir, f"predictions_4hz_{feat}.csv"), "w") as fh:
                        fh.write("vdas_epoch,vdas_t_rel_s,angle_deg,ground_truth_mps,pred_mps,error_mps\n")
                        t0 = te["vdas_epoch"][0]
                        for e, a, g, p in zip(te["vdas_epoch"], x4, te["vdas_speed"], p4):
                            fh.write(f"{e:.6f},{e - t0:.3f},{a:.4f},{g:.4f},{p:.4f},{p - g:.4f}\n")
                    plot_lut(os.path.join(fold_dir, f"plot_lut_{feat}.png"), xtr, ytr, x4,
                             te["vdas_speed"], ka, kv,
                             f"{feat} LUT  train {'+'.join(SHORT[r] for r in train_names)}  test {SHORT[test]}  W={w}s")

            # ---- 200 Hz causal output stream (zero-order hold of latest frame)
            t_grid = np.arange(te["t"][0], te["t"][-1], 1 / OUT_HZ)
            i = np.searchsorted(te["t"], t_grid, side="right") - 1
            p200 = pred_f[i]
            # ground truth on the same grid (VDAS held, using sync)
            ep = te["start"] + t_grid - sync[test]
            j = np.searchsorted(te["vdas_epoch"], ep, side="right") - 1
            inside = (j >= 0) & (ep <= te["vdas_epoch"][-1] + 0.25)
            g200 = np.where(inside, te["vdas_speed"][np.clip(j, 0, None)], np.nan)
            res["test_200hz_vs_held_vdas"] = metrics(p200, g200)
            res["test_200hz_samples"] = int(len(t_grid))
            with open(os.path.join(fold_dir, f"predictions_200hz_{feat}.csv"), "w") as fh:
                fh.write("video_t_s,epoch_s,angle_smoothed_deg,pred_mps,vdas_held_mps\n")
                for tg, e, a, p, g in zip(t_grid, ep, ang_s[i], p200, g200):
                    fh.write(f"{tg:.4f},{e:.4f},{a:.4f},{p:.4f},{'' if np.isnan(g) else f'{g:.4f}'}\n")
            t_rel = ep - te["vdas_epoch"][0]
            plot_series(os.path.join(fold_dir, f"plot_timeseries_{feat}.png"),
                        t_rel[inside], p200[inside], te["vdas_epoch"] - te["vdas_epoch"][0],
                        te["vdas_speed"], f"{feat} LUT on unseen {SHORT[test]} ({test})")
            fold_metrics["features"][feat] = res
            for scope in ("all", "2to10", "outside"):
                m = res["test_4hz_synced"][scope]
                mf = res["test_4hz_filename_only"][scope]
                m2 = res["test_200hz_vs_held_vdas"][scope]
                summary.append({"test": SHORT[test], "train": "+".join(SHORT[r] for r in train_names),
                                "feature": feat, "window_s": w, "scope": scope, "n": m["n"], "mse": m.get("mse"),
                                "rmse": m.get("rmse"), "mae": m.get("mae"), "bias": m.get("bias"),
                                "r2": m.get("r2"), "max_abs": m.get("max_abs"),
                                "within_0.5": m.get("within_0.5"), "within_1.0": m.get("within_1.0"),
                                "rmse_filename_sync": mf.get("rmse"), "rmse_200hz": m2.get("rmse")})
            print(f"{tag} {feat:5s} W={w}: RMSE all {res['test_4hz_synced']['all']['rmse']:.3f} "
                  f"2-10 MSE {res['test_4hz_synced']['2to10']['mse']:.3f} RMSE {res['test_4hz_synced']['2to10']['rmse']:.3f}")
        json.dump(fold_metrics, open(os.path.join(fold_dir, "metrics.json"), "w"), indent=1)

    with open(os.path.join(HERE, "results_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    json.dump({"sync_dt_s": sync, "short_names": SHORT}, open(os.path.join(HERE, "sync_offsets.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
