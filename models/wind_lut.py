"""Wind-speed lookup-table model from AprilTag pendulum angle.

Two angle features (both in degrees, signed so that deflection by wind is +):

  start : rotation of tag 9 (pendulum) about its hinge axis since the rest
          pose at the start of the session (tunnel off). Camera-only, needs
          a zeroing period.
  ref   : in-plane angle of tag 9 relative to tag 1 (fixed reference plate
          in front) about the hinge axis. Needs no zeroing and is
          insensitive to camera placement / camera motion. Tag 1's pose is
          smoothed with a causal 1 s moving mean (it does not move).

The model = hinge axis (in the relevant tag frame) + smoothing window +
monotonic lookup table (angle knots -> speed knots, linear interpolation,
clamped at the ends). Everything numpy-only.

Real-time use (200 Hz output): feed every camera frame to `update()`, call
`speed()` at 200 Hz; it returns the LUT value of the causal moving average
of the angle over the last `window_s` seconds (zero-order hold between
frames).
"""
import json
from collections import deque

import numpy as np


# ----------------------------------------------------------------- rotations
def rotvec_to_R(rv):
    rv = np.atleast_2d(rv).astype(np.float64)
    th = np.linalg.norm(rv, axis=1)
    k = np.where(th[:, None] > 1e-12, rv / np.maximum(th, 1e-12)[:, None], 0.0)
    K = np.zeros((len(rv), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * K @ K


def R_to_rotvec(R):
    tr = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)
    th = np.arccos(tr)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    s = np.sin(th)
    f = np.where(s > 1e-9, th / (2 * np.maximum(s, 1e-12)), 0.5)
    return v * f[:, None]


def mean_rotation(R):
    """Chordal L2 mean of a stack of rotations."""
    U, _, Vt = np.linalg.svd(np.nanmean(R, axis=0))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def hinge_axis(rotvecs):
    """Principal axis of a cloud of (small) rotation vectors."""
    rv = rotvecs[np.all(np.isfinite(rotvecs), 1)]
    big = rv[np.linalg.norm(rv, axis=1) > np.radians(2)]   # deflected samples
    rv = big if len(big) > 50 else rv
    _, _, Vt = np.linalg.svd(rv, full_matrices=False)
    a = Vt[0]
    # sign: wind deflection is one-sided, make it positive
    return a if np.median(rv @ a) >= 0 else -a


# ----------------------------------------------------------------- features
def angle_start(R9, R9_rest, axis9):
    """Rotation of tag 9 since rest, about the hinge axis (tag-9 rest frame)."""
    rv = R_to_rotvec(np.einsum("ji,njk->nik", R9_rest, R9))
    return np.degrees(rv @ axis9)


def angle_ref(R9, R1, axis1):
    """In-plane angle of tag 9 relative to tag 1 about the hinge axis (tag-1 frame).

    The pendulum swings about (nearly) the tags' normals, so the angle is
    measured between the tags' in-plane axes: the tag-1 frame unit vector
    least aligned with the hinge (normally x) and its image under R1^T R9,
    both projected onto the plane perpendicular to the hinge axis.
    """
    Rrel = np.einsum("nji,njk->nik", R1, R9)          # R1^T R9
    a = axis1 / np.linalg.norm(axis1)
    k = int(np.argmin(np.abs(a)))                    # basis axis most perpendicular to hinge
    u1 = np.eye(3)[k]
    u9 = Rrel[:, :, k]
    p1 = u1 - (u1 @ a) * a
    p9 = u9 - (u9 @ a)[:, None] * a
    return np.degrees(np.arctan2(np.cross(p1, p9) @ a, p9 @ p1))


def smooth_rotations(t, R, window_s):
    """Causal moving chordal mean of a rotation stream (for the fixed tag 1)."""
    M = np.stack([causal_mean(t, R[:, i, j], window_s) for i in range(3) for j in range(3)], 1)
    M = M.reshape(-1, 3, 3)
    out = np.full_like(M, np.nan)
    ok = np.all(np.isfinite(M.reshape(-1, 9)), 1)
    U, _, Vt = np.linalg.svd(M[ok])
    D = np.ones((ok.sum(), 3))
    D[:, 2] = np.sign(np.linalg.det(U @ Vt))
    out[ok] = U @ (D[:, :, None] * Vt)
    return out


def causal_mean(t, x, window_s):
    """Mean of the finite x over (t_i - window_s, t_i] for every frame i."""
    ok = np.isfinite(x)
    cs = np.concatenate([[0], np.cumsum(np.where(ok, x, 0))])
    cn = np.concatenate([[0], np.cumsum(ok)])
    lo = np.searchsorted(t, t - window_s, side="right")
    hi = np.arange(len(t)) + 1
    n = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan)


# ----------------------------------------------------------------- LUT
def pava(y, w):
    """Weighted isotonic (non-decreasing) regression, pool-adjacent-violators."""
    blocks = []                                    # [value, weight, count]
    for yi, wi in zip(y, w):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            v1, w1, c1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    return np.concatenate([[v] * c for v, _, c in blocks])


def fit_lut(angle, speed, n_knots=40, min_per_bin=8):
    ok = np.isfinite(angle) & np.isfinite(speed)
    a, v = angle[ok], speed[ok]
    order = np.argsort(a)
    a, v = a[order], v[order]
    nb = int(min(n_knots, max(2, len(a) // min_per_bin)))
    edges = np.unique(np.quantile(a, np.linspace(0, 1, nb + 1)))
    idx = np.clip(np.searchsorted(edges, a, side="right") - 1, 0, len(edges) - 2)
    ka, kv, kw = [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        ka.append(np.median(a[m]))
        kv.append(np.median(v[m]))
        kw.append(m.sum())
    ka, kv, kw = np.array(ka), np.array(kv), np.array(kw, float)
    kv = pava(kv, kw)
    # merge equal-angle knots (np.interp needs increasing x)
    ka, inv = np.unique(ka, return_inverse=True)
    kv = np.array([np.average(kv[inv == i], weights=kw[inv == i]) for i in range(len(ka))])
    return ka, kv


class WindLUT:
    def __init__(self, feature, axis, knots_angle, knots_speed, window_s, meta=None):
        self.feature = feature
        self.axis = np.asarray(axis, float)
        self.ka = np.asarray(knots_angle, float)
        self.kv = np.asarray(knots_speed, float)
        self.window_s = float(window_s)
        self.meta = meta or {}
        self.R9_rest = None
        self._buf = deque()
        self._sum = 0.0

    # ---- offline / batch
    def lookup(self, angle_deg):
        out = np.interp(angle_deg, self.ka, self.kv)
        return np.where(np.isfinite(angle_deg), out, np.nan)

    def frame_angles(self, R9, R1=None):
        if self.feature == "start":
            return angle_start(R9, self.R9_rest, self.axis)
        return angle_ref(R9, R1, self.axis)

    # ---- real-time
    def set_rest(self, R9_samples):
        """'start' feature only: rest pose from frames with the tunnel off."""
        self.R9_rest = mean_rotation(np.asarray(R9_samples))

    def update(self, t, R9, R1=None):
        """Feed one camera frame (rotation matrices, R1 needed for 'ref')."""
        ang = float(self.frame_angles(R9[None], None if R1 is None else R1[None])[0])
        self._buf.append((t, ang))
        self._sum += ang
        while self._buf and self._buf[0][0] <= t - self.window_s:
            self._sum -= self._buf.popleft()[1]

    def speed(self):
        """Current estimate (call at 200 Hz; holds the last frame's value)."""
        if not self._buf:
            return float("nan")
        return float(np.interp(self._sum / len(self._buf), self.ka, self.kv))

    # ---- persistence
    def to_dict(self):
        return {"feature": self.feature, "axis": self.axis.tolist(),
                "window_s": self.window_s,
                "knots_angle_deg": self.ka.tolist(), "knots_speed_mps": self.kv.tolist(),
                "meta": self.meta}

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["feature"], d["axis"], d["knots_angle_deg"], d["knots_speed_mps"],
                   d["window_s"], d.get("meta"))
