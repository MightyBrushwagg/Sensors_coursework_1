"""Physics 'start' model zeroed to the TRUE rest angle (rest-video calibration).

The 'start' angle is zeroed on the run's own first seconds, then corrected by
how far the pendulum sat from true rest at that moment, measured against
tag 1:   delta = ref(run rest window) - ref_true,   angle = start + delta.
ref_true comes from a dedicated still-pendulum video (here
track_20261215_151214.avi, -7.38 deg). Hinge stiction lets the pendulum
come to rest a degree or two either side of true rest; this removes it.
"""
import json

import numpy as np

from wind_lut import angle_ref, angle_start
from wind_physics import WindPhysics


class WindPhysicsRestCal(WindPhysics):
    def __init__(self, axis, a, b, window_s, ref_axis, ref_true_deg, meta=None):
        super().__init__("start", axis, a, b, window_s, meta)
        self.ref_axis = np.asarray(ref_axis, float)
        self.ref_true_deg = float(ref_true_deg)
        self.delta_deg = 0.0

    def set_rest(self, R9_samples, R1_samples=None):
        super().set_rest(R9_samples)
        if R1_samples is None:
            raise ValueError("tag 1 rotations are needed to correct the zero")
        ref = angle_ref(np.asarray(R9_samples), np.asarray(R1_samples), self.ref_axis)
        self.delta_deg = float(np.nanmean(ref)) - self.ref_true_deg

    def frame_angles(self, R9, R1=None):
        return angle_start(R9, self.R9_rest, self.axis) + self.delta_deg

    def to_dict(self):
        d = super().to_dict()
        d.update({"model": "start angle zeroed to true rest; v = sqrt(a*tan(theta) + b)",
                  "ref_axis": self.ref_axis.tolist(), "ref_true_deg": self.ref_true_deg})
        return d

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["axis"], d["a"], d["b"], d["window_s"], d["ref_axis"], d["ref_true_deg"], d.get("meta"))
