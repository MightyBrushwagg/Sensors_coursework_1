"""Physics-shaped wind-speed model from the AprilTag pendulum angle.

Steady pendulum in a horizontal flow: drag (prop. to v^2) balances gravity,
so tan(theta) is proportional to v^2. Calibration curve (2 parameters):

    v = sqrt(max(a * tan(theta) + b, 0))

fitted by least squares on v^2 over training samples with 2 <= VDAS <= 10 m/s.

Angle features (degrees, + = deflected by wind), both re-zeroed per session
from the first seconds of the run (tunnel off):
  start : rotation of tag 9 about the hinge since its rest pose
  ref0  : in-plane angle of tag 9 relative to tag 1 about the hinge, minus
          its rest value (immune to camera motion AND to the few-degree
          mounting offset that changes between sessions)

Real-time use: set_rest(...) once with tunnel-off frames, then update() per
camera frame and speed() at 200 Hz (causal moving mean over window_s).
"""
import json
import os
from collections import deque

import numpy as np

from wind_lut import angle_ref, angle_start, mean_rotation

MAX_DEG = 80.0   # keep tan() finite


def fit_curve(angle_deg, speed, lo=2.0, hi=10.0):
    m = np.isfinite(angle_deg) & np.isfinite(speed) & (speed >= lo) & (speed <= hi)
    X = np.c_[np.tan(np.radians(np.clip(angle_deg[m], -MAX_DEG, MAX_DEG))), np.ones(m.sum())]
    (a, b), *_ = np.linalg.lstsq(X, speed[m] ** 2, rcond=None)
    return float(a), float(b)


def curve(angle_deg, a, b):
    th = np.radians(np.clip(angle_deg, -MAX_DEG, MAX_DEG))
    with np.errstate(invalid="ignore"):
        v = np.sqrt(np.clip(a * np.tan(th) + b, 0, None))
    return np.where(np.isfinite(angle_deg), v, np.nan)


class WindPhysics:
    def __init__(self, feature, axis, a, b, window_s, meta=None):
        assert feature in ("start", "ref0")
        self.feature = feature
        self.axis = np.asarray(axis, float)
        self.a, self.b = float(a), float(b)
        self.window_s = float(window_s)
        self.meta = meta or {}
        self.R9_rest = None          # 'start'
        self.ref_rest_deg = None     # 'ref0'
        self._buf = deque()
        self._sum = 0.0

    # ---- calibration at the start of a session (tunnel off)
    def set_rest(self, R9_samples, R1_samples=None):
        R9_samples = np.asarray(R9_samples)
        if self.feature == "start":
            self.R9_rest = mean_rotation(R9_samples)
        else:
            self.ref_rest_deg = float(np.nanmean(angle_ref(R9_samples, np.asarray(R1_samples), self.axis)))

    # ---- batch
    def frame_angles(self, R9, R1=None):
        if self.feature == "start":
            return angle_start(R9, self.R9_rest, self.axis)
        return angle_ref(R9, R1, self.axis) - self.ref_rest_deg

    def predict_angle(self, angle_deg):
        return curve(angle_deg, self.a, self.b)

    # ---- real-time
    def update(self, t, R9, R1=None):
        ang = float(self.frame_angles(R9[None], None if R1 is None else R1[None])[0])
        self._buf.append((t, ang))
        self._sum += ang
        while self._buf and self._buf[0][0] <= t - self.window_s:
            self._sum -= self._buf.popleft()[1]

    def speed(self):
        if not self._buf:
            return float("nan")
        return float(curve(np.array(self._sum / len(self._buf)), self.a, self.b))

    # ---- persistence
    def to_dict(self):
        return {"model": "v = sqrt(a*tan(theta) + b)", "feature": self.feature,
                "axis": self.axis.tolist(), "a": self.a, "b": self.b,
                "window_s": self.window_s, "meta": self.meta}

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["feature"], d["axis"], d["a"], d["b"], d["window_s"], d.get("meta"))


class WindPhysicsAvg:
    """Best model so far: mean of the 'start' and 'ref0' physics curves.

    m = WindPhysicsAvg.load("models/best/final/best_avg.json")
    m.set_rest(R9_rest_frames, R1_rest_frames)   # >= 2 s, tunnel off
    per camera frame: m.update(t, R9, R1);  at 200 Hz: m.speed()
    """

    def __init__(self, members):
        self.members = members            # {'start': WindPhysics, 'ref0': WindPhysics}

    @classmethod
    def load(cls, path):
        cfg = json.load(open(path))
        base = os.path.dirname(os.path.abspath(path))
        return cls({k: WindPhysics.load(os.path.join(base, v["file"])) for k, v in cfg["members"].items()})

    def set_rest(self, R9_samples, R1_samples):
        for m in self.members.values():
            m.set_rest(R9_samples, R1_samples)

    def update(self, t, R9, R1):
        for m in self.members.values():
            m.update(t, R9, R1)

    def speed(self):
        v = [m.speed() for m in self.members.values()]
        v = [x for x in v if np.isfinite(x)]
        return float(np.mean(v)) if v else float("nan")
