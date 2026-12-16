"""Dynamic pendulum model + Kalman filter, leave-one-run-out tested.

Pendulum about its wind-equilibrium angle theta_e (2nd-order system):
    theta'' = -w0^2 (theta - theta_e) - 2 zeta w0 theta'
    theta_e   = random walk (driven by the wind), process noise q_e
    theta'    gets turbulence buffeting, process noise q_w
State x = [theta, theta', theta_e]; measurement = camera angle (deg).
The filter runs on a fixed 200 Hz clock: predict every 5 ms, correct with
every camera frame that arrived since the previous tick (causal). The
equilibrium angle theta_e then goes through the static physics curve
    v = sqrt(max(a tan(theta_e) + b, 0))
so the only change from the physics model is how the angle is estimated:
a dynamic model instead of a moving average (removes averaging lag and
separates swinging from true deflection).

Per fold: (w0, zeta, q_e, q_w) chosen by inner leave-one-out on the two
training runs; a, b fitted on both training runs; tested on the unseen run.
Features 'start', 'ref0' and their average 'avg', as in physics_eval.py.
Also runs the oscillation-frequency feasibility check (frequency_check.txt).

Inputs (read-only): logs/runs/*, models/angles/, models/sync_offsets.json
Outputs: models/kalman/...
"""
import csv
import itertools
import json
import os
import warnings

import numpy as np

import physics_eval as PE
import train_eval as T
from wind_physics import curve, fit_curve

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "kalman")
DT = 1.0 / T.OUT_HZ
R_DEG = 0.05                       # measurement noise sd (deg), ~ rest-period noise floor
GRID = {"f0_hz": (0.8, 1.0, 1.3),   # natural frequency (spectrum peak ~0.9-1.4 Hz)
        "zeta": (0.1, 0.3, 0.7),
        "q_e": (1.0, 10.0, 100.0),  # deg^2/s      equilibrium-angle random walk
        "q_w": (1e2, 1e4)}          # deg^2/s^3    buffeting on angular rate
PARAMS = [dict(zip(GRID, p)) for p in itertools.product(*GRID.values())]
warnings.filterwarnings("ignore", "Mean of empty slice")


def discretise(f0_hz, zeta, q_e, q_w, dt=DT):
    w0 = 2 * np.pi * f0_hz
    A = np.array([[0, 1, 0], [-w0 ** 2, -2 * zeta * w0, w0 ** 2], [0, 0, 0]], float)
    F, term = np.eye(3), np.eye(3)
    for k in range(1, 20):                         # matrix exponential (series)
        term = term @ (A * dt) / k
        F = F + term
    Q = np.diag([0.0, q_w * dt, q_e * dt])
    return F, Q


def run_filter(t_frames, angle_deg, p, t_end=None):
    """Causal KF on a 200 Hz clock. Returns grid times and theta_e (deg)."""
    F, Q = discretise(**p)
    R = R_DEG ** 2
    ok = np.isfinite(angle_deg)
    tf, zf = t_frames[ok], angle_deg[ok]
    grid = np.arange(tf[0], (t_end or tf[-1]) + 1e-9, DT)
    x = np.array([zf[0], 0.0, zf[0]])
    P = np.diag([1.0, 100.0, 100.0])
    out = np.empty(len(grid))
    j, n = 0, len(tf)
    for i, tg in enumerate(grid):
        if i:
            x = F @ x
            P = F @ P @ F.T + Q
        while j < n and tf[j] <= tg:               # all frames that have arrived
            S = P[0, 0] + R
            K = P[:, 0] / S
            x = x + K * (zf[j] - x[0])
            P = P - np.outer(K, P[0, :])
            j += 1
        out[i] = x[2]
    return grid, out


def at_vdas(run, grid, series, dt_sync):
    tau = run["vdas_epoch"] - run["start"] + dt_sync
    i = np.searchsorted(grid, tau, side="right") - 1
    ok = (i >= 0) & (tau <= grid[-1])
    out = np.full(len(tau), np.nan)
    out[ok] = series[i[ok]]
    return out


def frequency_check(data, sync):
    lines = ["Oscillation-frequency feasibility check ('start' angle, 2.1 s Hann windows,",
             "120 Hz, only windows with steady VDAS speed, spread <= 0.6 m/s)", ""]
    ax = T.combined_axis(data, "start")
    fs, N = 120.0, 256
    for d in data:
        a = PE.raw_angle(d, "start", ax)
        tu = np.arange(d["t"][0], d["t"][-1], 1 / fs)
        ok = np.isfinite(a)
        au = np.interp(tu, d["t"][ok], a[ok])
        v = np.interp(d["start"] + tu - sync[d["run"]], d["vdas_epoch"], d["vdas_speed"],
                      left=np.nan, right=np.nan)
        rows = []
        for i in range(0, len(au) - N, N // 2):
            seg, vv = au[i:i + N], v[i:i + N]
            if np.isnan(vv).any() or np.ptp(vv) > 0.6:
                continue
            P = np.abs(np.fft.rfft((seg - seg.mean()) * np.hanning(N))) ** 2
            f = np.fft.rfftfreq(N, 1 / fs)
            b = (f >= 0.5) & (f <= 55)
            h = (f >= 5) & (f <= 55)
            rows.append((vv.mean(), f[b][np.argmax(P[b])], np.sum(f[b] * P[b]) / np.sum(P[b]),
                         f[h][np.argmax(P[h])], np.std(seg)))
        rows = np.array(rows)
        lines.append(f"{T.SHORT[d['run']]} ({d['run']}), {len(rows)} windows")
        for lo in range(1, 11):
            m = (rows[:, 0] >= lo) & (rows[:, 0] < lo + 1)
            if m.sum():
                med = np.median(rows[m], 0)
                lines.append(f"  {lo:2d}-{lo + 1:<2d} m/s n={m.sum():3d}  peak {med[1]:5.2f} Hz  "
                             f"centroid {med[2]:5.2f} Hz  peak>5Hz {med[3]:5.1f} Hz  angle sd {med[4]:.2f} deg")
        c = np.corrcoef(rows.T)[0, 1:]
        lines.append(f"  corr with speed: peak {c[0]:+.2f}  centroid {c[1]:+.2f}  peak>5Hz {c[2]:+.2f}  sd {c[3]:+.2f}")
        lines.append("")
    lines.append("Conclusion: the dominant oscillation is the pendulum's natural mode (~1 Hz,")
    lines.append("resolution 0.47 Hz) at every speed; no frequency tracks speed consistently")
    lines.append("across runs (correlations weak and change sign). Not used as a feature;")
    lines.append("the ~1 Hz natural frequency sets the Kalman model's search range.")
    txt = "\n".join(lines) + "\n"
    open(os.path.join(OUT, "frequency_check.txt"), "w").write(txt)
    print(txt)


def main():
    os.makedirs(OUT, exist_ok=True)
    data = {r: T.load_run(r) for r in T.RUNS}
    sync = json.load(open(os.path.join(HERE, "sync_offsets.json")))["sync_dt_s"]
    frequency_check(list(data.values()), sync)

    # theta_e only depends on (run, feature, axis, filter params): cache per fold axis
    summary = []
    for test in T.RUNS:
        trn = [r for r in T.RUNS if r != test]
        train = [data[r] for r in trn]
        te = data[test]
        trs = "+".join(T.SHORT[r] for r in trn)
        fold_dir = os.path.join(OUT, f"fold_test_{T.SHORT[test]}_train_{trs}")
        os.makedirs(fold_dir, exist_ok=True)
        fm = {"test_run": test, "train_runs": trn, "features": {}}
        preds = {}
        for feat in PE.FEATURES:
            axis = T.combined_axis(train, PE.BASE[feat])
            ang = {r: PE.raw_angle(data[r], feat, axis) for r in T.RUNS}
            # inner leave-one-out over filter parameters (training runs only)
            scores = []
            for p in PARAMS:
                xs = {}
                for r in trn:
                    g, th = run_filter(data[r]["t"], ang[r], p)
                    xs[r] = at_vdas(data[r], g, th, sync[r])
                errs = []
                for a_, b_ in ((trn[0], trn[1]), (trn[1], trn[0])):
                    ab = fit_curve(xs[a_], data[a_]["vdas_speed"], T.LO, T.HI)
                    pr, y = curve(xs[b_], *ab), data[b_]["vdas_speed"]
                    m = np.isfinite(pr) & (y >= T.LO) & (y <= T.HI)
                    errs.append(np.mean((pr[m] - y[m]) ** 2))
                scores.append(float(np.mean(errs)))
            best = PARAMS[int(np.argmin(scores))]
            # fit static curve on both training runs with the chosen filter
            xtr, ytr = [], []
            for r in trn:
                g, th = run_filter(data[r]["t"], ang[r], best)
                xtr.append(at_vdas(data[r], g, th, sync[r]))
                ytr.append(data[r]["vdas_speed"])
            xtr, ytr = np.concatenate(xtr), np.concatenate(ytr)
            a, b = fit_curve(xtr, ytr, T.LO, T.HI)
            json.dump({"model": "Kalman pendulum (theta, theta', theta_e) + v = sqrt(a tan(theta_e) + b)",
                       "feature": feat, "axis": axis.tolist(), "a": a, "b": b, "filter": best,
                       "measurement_sd_deg": R_DEG, "clock_hz": T.OUT_HZ, "train_runs": trn,
                       "inner_cv_mse_2to10": {json.dumps(p): s for p, s in zip(PARAMS, scores)}},
                      open(os.path.join(fold_dir, f"kalman_{feat}.json"), "w"), indent=1)
            # test
            g, th = run_filter(te["t"], ang[test], best)
            p200 = curve(th, a, b)
            res = {"filter": best, "a": a, "b": b, "train_fit": T.metrics(curve(xtr, a, b), ytr)}
            p4 = {}
            for label, dt in (("synced", sync[test]), ("filename_only", 0.0)):
                x4 = at_vdas(te, g, th, dt)
                p4[label] = curve(x4, a, b)
                res[f"test_4hz_{label}"] = T.metrics(p4[label], te["vdas_speed"])
                if label == "synced":
                    x4s = x4
            ep = te["start"] + g - sync[test]
            j = np.searchsorted(te["vdas_epoch"], ep, side="right") - 1
            inside = (j >= 0) & (ep <= te["vdas_epoch"][-1] + 0.25)
            g200 = np.where(inside, te["vdas_speed"][np.clip(j, 0, None)], np.nan)
            res["test_200hz_vs_held_vdas"] = T.metrics(p200, g200)
            preds[feat] = (p4, p200, x4s, th)
            fm["features"][feat] = res
            kx = np.linspace(np.nanmin(np.r_[xtr, x4s]), np.nanmax(np.r_[xtr, x4s]), 200)
            T.plot_lut(os.path.join(fold_dir, f"plot_curve_{feat}.png"), xtr, ytr, x4s, te["vdas_speed"],
                       kx, curve(kx, a, b),
                       f"{feat} Kalman theta_e  a={a:.1f} b={b:.1f}  train {trs} test {T.SHORT[test]}",
                       model_label="physics curve")
            print(f"test {T.SHORT[test]} {feat:5s} filter {best}: 2-10 MSE "
                  f"{res['test_4hz_synced']['2to10']['mse']:.3f}", flush=True)

        p4avg = {k: np.nanmean([preds[f][0][k] for f in PE.FEATURES], 0) for k in ("synced", "filename_only")}
        p200avg = np.nanmean([preds[f][1] for f in PE.FEATURES], 0)
        fm["features"]["avg"] = {"test_4hz_synced": T.metrics(p4avg["synced"], te["vdas_speed"]),
                                 "test_4hz_filename_only": T.metrics(p4avg["filename_only"], te["vdas_speed"]),
                                 "test_200hz_vs_held_vdas": T.metrics(p200avg, g200)}
        preds["avg"] = (p4avg, p200avg, np.full(len(te["vdas_speed"]), np.nan), np.full(len(g), np.nan))

        t0 = te["vdas_epoch"][0]
        for feat in PE.FEATURES + ("avg",):
            p4, p200, x4, th = preds[feat]
            with open(os.path.join(fold_dir, f"predictions_4hz_{feat}.csv"), "w") as fh:
                fh.write("vdas_epoch,vdas_t_rel_s,theta_e_deg,ground_truth_mps,pred_mps,error_mps\n")
                for e, a_, gt, p in zip(te["vdas_epoch"], x4, te["vdas_speed"], p4["synced"]):
                    fh.write(f"{e:.6f},{e - t0:.3f},{a_:.4f},{gt:.4f},{p:.4f},{p - gt:.4f}\n")
            with open(os.path.join(fold_dir, f"predictions_200hz_{feat}.csv"), "w") as fh:
                fh.write("video_t_s,epoch_s,theta_e_deg,pred_mps,vdas_held_mps\n")
                for tg, e, a_, p, gt in zip(g, ep, th, p200, g200):
                    fh.write(f"{tg:.4f},{e:.4f},{a_:.4f},{p:.4f},{'' if np.isnan(gt) else f'{gt:.4f}'}\n")
            T.plot_series(os.path.join(fold_dir, f"plot_timeseries_{feat}.png"), (ep - t0)[inside],
                          p200[inside], te["vdas_epoch"] - t0, te["vdas_speed"],
                          f"Kalman {feat} on unseen {T.SHORT[test]} ({test})", model_label="Kalman")
            r = fm["features"][feat]
            for scope in ("all", "2to10", "outside"):
                m, mf, m2 = (r["test_4hz_synced"][scope], r["test_4hz_filename_only"][scope],
                             r["test_200hz_vs_held_vdas"][scope])
                summary.append({"test": T.SHORT[test], "train": trs, "feature": feat,
                                "filter": json.dumps(r.get("filter", "members")), "scope": scope,
                                "n": m["n"], "mse": m.get("mse"), "rmse": m.get("rmse"),
                                "mae": m.get("mae"), "bias": m.get("bias"), "r2": m.get("r2"),
                                "max_abs": m.get("max_abs"), "within_0.5": m.get("within_0.5"),
                                "within_1.0": m.get("within_1.0"),
                                "mse_filename_sync": mf.get("mse"), "mse_200hz": m2.get("mse")})
        json.dump(fm, open(os.path.join(fold_dir, "metrics.json"), "w"), indent=1)
        print(f"test {T.SHORT[test]} avg  : 2-10 MSE {fm['features']['avg']['test_4hz_synced']['2to10']['mse']:.3f}")

    with open(os.path.join(OUT, "results_summary.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)


if __name__ == "__main__":
    main()
