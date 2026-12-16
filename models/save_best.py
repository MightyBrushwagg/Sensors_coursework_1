"""Save the best model so far: physics curve v = sqrt(a*tan(theta) + b) on the
'start' and 'ref0' angles, predictions averaged ('avg').

Writes models/best/:
  final/            trained on ALL 3 runs -> the model to deploy
    physics_start.json, physics_ref0.json, best_avg.json (combined config)
  folds/<fold>/     copies of the leave-one-run-out models whose test
                    results are in models/physics/RESULTS.md
  README.md
Existing results are not modified.
"""
import json
import os
import shutil

import numpy as np

import physics_eval as PE
import train_eval as T
from wind_physics import WindPhysics, curve, fit_curve

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "best")


def window_by_loo(runs, feat, axis, sync):
    """Pick W by leave-one-run-out over all runs (MSE, 2-10 m/s)."""
    scores = {}
    for w in T.WINDOWS:
        errs = []
        for k in range(len(runs)):
            tr = [r for i, r in enumerate(runs) if i != k]
            xs, ys = zip(*(PE.samples(r, feat, axis, w, sync[r["run"]]) for r in tr))
            ab = fit_curve(np.concatenate(xs), np.concatenate(ys), T.LO, T.HI)
            x, y = PE.samples(runs[k], feat, axis, w, sync[runs[k]["run"]])
            p = curve(x, *ab)
            m = np.isfinite(p) & (y >= T.LO) & (y <= T.HI)
            errs.append(np.mean((p[m] - y[m]) ** 2))
        scores[w] = float(np.mean(errs))
    return min(scores, key=scores.get), scores


def main():
    final = os.path.join(OUT, "final")
    os.makedirs(final, exist_ok=True)
    data = [T.load_run(r) for r in T.RUNS]
    sync = json.load(open(os.path.join(HERE, "sync_offsets.json")))["sync_dt_s"]
    combined = {"model": "avg of physics 'start' and 'ref0' curves",
                "formula": "v = sqrt(max(a*tan(theta) + b, 0)), theta in deg -> radians",
                "train_runs": T.RUNS, "fit_range_mps": [T.LO, T.HI],
                "members": {}}
    for feat in PE.FEATURES:
        axis = T.combined_axis(data, PE.BASE[feat])
        w, scores = window_by_loo(data, feat, axis, sync)
        xs, ys = zip(*(PE.samples(r, feat, axis, w, sync[r["run"]]) for r in data))
        x, y = np.concatenate(xs), np.concatenate(ys)
        a, b = fit_curve(x, y, T.LO, T.HI)
        fit = T.metrics(curve(x, a, b), y)["2to10"]
        m = WindPhysics(feat, axis, a, b, w, meta={
            "train_runs": T.RUNS, "fit_range_mps": [T.LO, T.HI],
            "window_scores_loo_mse_2to10": scores, "rest_seconds": T.REST_S,
            "tag1_causal_smoothing_s": T.R1_SMOOTH_S,
            "train_fit_2to10": fit,
            "note": "call set_rest() with >=2 s of tunnel-off frames (R9, and R1 for ref0) before use"})
        m.save(os.path.join(final, f"physics_{feat}.json"))
        combined["members"][feat] = {"file": f"physics_{feat}.json", "a": a, "b": b, "window_s": w,
                                     "train_fit_mse_2to10": fit["mse"]}
        print(f"final {feat}: a={a:.2f} b={b:.3f} W={w}s  train MSE(2-10) {fit['mse']:.3f}  LOO W scores {scores}")
    json.dump(combined, open(os.path.join(final, "best_avg.json"), "w"), indent=1)

    # per-fold copies (the models behind the reported test results)
    for d in sorted(os.listdir(os.path.join(HERE, "physics"))):
        src = os.path.join(HERE, "physics", d)
        if not d.startswith("fold_"):
            continue
        dst = os.path.join(OUT, "folds", d)
        os.makedirs(dst, exist_ok=True)
        for f in ("physics_start.json", "physics_ref0.json", "metrics.json"):
            shutil.copy2(os.path.join(src, f), dst)


if __name__ == "__main__":
    main()
