# Best model: physics curve, averaged over `start` and `ref0`

Created by `models/save_best.py`. Nothing else in `models/` was modified.

## Model

For each angle θ (degrees, converted to radians for tan):

    v = sqrt(max(a·tan θ + b, 0))

The final prediction is the mean of the two curves' outputs:
* **`start`**: rotation of tag 9 about the hinge since its rest pose.
* **`ref0`**: in-plane angle of tag 9 relative to tag 1, minus its rest value.

Each angle is a causal moving mean over the last W seconds of camera frames, so the model can output at 200 Hz.

## `final/`: the model to deploy (trained on all 3 runs)

| Member | a | b | W (s) |
|---|---|---|---|
| start | 113.34 | 0.539 | 0.5 |
| ref0 | 106.59 | 1.232 | 0.5 |

W was chosen by leave-one-run-out over the 3 runs (MSE, 2–10 m/s). Each member's JSON also stores the hinge axis.

**Expected accuracy:** this exact model has no unseen run left to test on. Its error is estimated from the leave-one-run-out results in `../physics/RESULTS.md`: for `avg`, mean MSE 0.277 (m/s)², RMSE about 0.53 m/s, worst run 0.318, scored where 2 ≤ VDAS ≤ 10 m/s.

## `folds/`: the models behind the reported test results

Each `fold_test_<X>_train_<Y+Z>/` folder holds `physics_start.json`, `physics_ref0.json` and `metrics.json`, copied from `../physics/`.

## Use

```python
import sys; sys.path.insert(0, "models")
from wind_physics import WindPhysicsAvg
m = WindPhysicsAvg.load("models/best/final/best_avg.json")
m.set_rest(R9_rest, R1_rest)   # stacks of 3x3 rotations from >= 2 s of tunnel-off, still-pendulum frames
# for every camera frame (rotations from cv2.Rodrigues of the tag rvecs, same calibration as camera_calib.py):
m.update(t, R9, R1)
# at 200 Hz:
v = m.speed()
```

* `R9` and `R1` are the camera-frame rotation matrices of tag 9 (pendulum) and tag 1 (fixed plate).
* For best results, pass tag 1's pose through a causal 1 s moving mean, as was done in training: `wind_lut.smooth_rotations`, or a running mean of the 3×3 entries followed by an SVD re-orthonormalisation. If tag 1 is missed in a frame, reuse its last pose.
* The real-time API was checked against the batch evaluation on 4000 frames of run 3: identical to within 1e-13 m/s.

## Caveats

* The rest pose must be taken with the tunnel off and the pendulum still. Run 1's rest period was not still (7° of motion), which is part of why that run is the worst.
* Output below 2 m/s is unreliable (the pendulum barely moves). Above 10 m/s the curve extrapolates; the training data only goes up to 11.4 m/s.
* Run-to-run offsets of about ±0.5 m/s remain (see `../physics/RESULTS.md`).
