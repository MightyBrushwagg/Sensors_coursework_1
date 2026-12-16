# Recalibrated best model (rest-video zero)

See `../rest_calib/RESULTS.md` for the method and results.

* `final/physics_start_restcal.json`: trained on all 3 runs. a = 112.78, b = -2.394, W = 0.5 s, ref_true = -7.379°. Load it with `wind_physics_restcal.WindPhysicsRestCal`: call `set_rest(R9, R1)` on the run's first ≥ 2 s, then `update(t, R9)` per frame and `speed()` at 200 Hz. Real-time and batch outputs match to 1e-13 m/s.
* `folds/`: the V2 fold models behind the results above.

Expected error (leave-one-run-out, 2–10 m/s): mean MSE 0.219 (m/s)², RMSE ≈ 0.47 m/s, worst run 0.249.

Usage:
```python
import sys; sys.path.insert(0, "models")
from wind_physics_restcal import WindPhysicsRestCal
m = WindPhysicsRestCal.load("models/best_rest_calib/final/physics_start_restcal.json")
m.set_rest(R9_first_2s, R1_first_2s)   # tunnel off; R1 smoothed as in training
m.update(t, R9)                        # every camera frame
v = m.speed()                          # at 200 Hz
```

If you record a new still video for a new setup, update `ref_true_deg` in the JSON to the mean ref angle of that video (the `rest_calib_eval.py` method).
