#!/usr/bin/env python3
"""Live wind speed from the AprilTag pendulum, sent to the Wind Tunnel Logger at 200 Hz.

Pipeline (same maths as training, models/extract_angles.py + models/best/final):
  camera (fast mode, 1332x990 @ 120 fps) -> detect tag 9 (pendulum) and tag 1 (fixed plate)
  -> pose (IPPE_SQUARE, calibrated K) -> 'start' angle zeroed on this session's own rest
  (models/best/final/physics_start.json; --no-zero: best_rest_calib, see below),
  v = sqrt(a*tan(theta) + b), causal 0.5 s mean -> "speed,uncertainty\n" on /dev/ttyAMA0, 200 lines/s.
  The uncertainty is computed per reading (models/uncertainty/uncertainty_params.json): it is
  larger at low speed (where an angle-zero error matters most) and grows while tag 9 is lost.

Start it with the TUNNEL OFF and the pendulum still (tap it, let it settle): the first
--rest-s seconds with both tags visible zero the angle. Until then it sends 0.000.
After the zero only tag 9 is needed.

--no-zero skips that start-up zero: the angle is then tag 9 relative to tag 1 minus the
rest angle of the 15 Dec zero video (ref_true_deg), fed to the best_rest_calib curve. The
rest angle changes between sessions (-9.5 to -3.7 deg seen), so this mode can be off by
~1 m/s; prefer the start-up zero. Tag 1 must then stay visible (held through short
misses and smoothed over 1 s).

Usage (Pi, comp0219 env):
  python3 realtime/wind_live.py                      # live camera -> serial
  python3 realtime/wind_live.py --log out.csv        # also log every frame's estimate
  python3 realtime/wind_live.py --input VIDEO.avi --port none --log replay.csv   # offline check

Live runs are recorded by default (greyscale MJPEG, like the training runs) to
realtime/videos/live_<date>_<time>.avi with _frames.csv, _camera.json and the per-frame
estimates in _wind.csv. A recording replays through this script with --input.
--no-record turns recording off.
Stop with Ctrl+C.
"""
import argparse
import collections
import csv
import json
import os
import sys
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "camera"))
sys.path.insert(0, os.path.join(ROOT, "models"))
import camera_calib as cc                       # noqa: E402
from wind_lut import angle_ref, smooth_rotations  # noqa: E402
from wind_physics import WindPhysics  # noqa: E402
from wind_physics_restcal import WindPhysicsRestCal  # noqa: E402

# start-up zero (default): the session's OWN rest is zero; curve trained with the same convention
MODEL_ZERO = os.path.join(ROOT, "models", "best", "final", "physics_start.json")
# --no-zero: angle = tag 9 vs tag 1 minus the rest angle of the 15 Dec zero video
MODEL_NOZERO = os.path.join(ROOT, "models", "best_rest_calib", "final", "physics_start_restcal.json")
UNC_PARAMS = os.path.join(ROOT, "models", "uncertainty", "uncertainty_params.json")
TAG9, TAG1 = 9, 1
TAG_SIZE_MM = 28.5
R1_SMOOTH_S = 1.0          # as in training (train_eval.R1_SMOOTH_S)
STILL_SD_DEG = 0.5         # rest-window ref angle sd above this: pendulum was moving
RATE_HZ = 200
LOST_S = 0.5               # a tag missing longer than this gets the slow searches less often
LOST_EVERY = 10
cv2.setNumThreads(2)       # leave cores for capture + JPEG encoding of the recording


class Sender(threading.Thread):
    """Sends the newest (speed, uncertainty) RATE_HZ times per second (tutorial example B)."""

    def __init__(self, port_name, baud=115200):
        super().__init__(daemon=True)
        self.port = None
        if port_name.lower() != "none":
            import serial
            self.port = serial.Serial(port_name, baud)
        self.latest = (0.0, 0.0)
        self.sent = 0
        self.stop = threading.Event()

    def run(self):
        start = time.monotonic()
        n = 0
        while not self.stop.is_set():
            speed, unc = self.latest                    # one tuple: never a mixed pair
            if self.port is not None:
                self.port.write(f"{speed:.3f},{unc:.3f}\n".encode())
            self.sent += 1
            n += 1
            time.sleep(max(0.0, start + n / RATE_HZ - time.monotonic()))


class TagTracker:
    """Finds the wanted tags each frame: a search around each tag's last position, then for
    any tag still missing the cascade used to extract the training angles (half-res,
    full-res, contrast-enhanced full frame)."""

    def __init__(self, K, dist):
        self.det = cc.TagDetector("DICT_APRILTAG_36h11")
        self.obj = cc.tag_object_points(TAG_SIZE_MM)
        self.K, self.dist = K, dist
        self.clahe = cv2.createCLAHE(3.0, (8, 8))
        self.last, self.prev = {}, {}       # tag id -> corners (last two frames)
        self.prev_R = {}
        self.seen = {}                      # tag id -> monotonic time last seen (or first wanted)
        self.n = 0

    def _keep(self, found, dets, want):
        for tid, c in dets:
            if tid in want and tid not in found:
                found[tid] = c

    def _detect_roi(self, gray, c):
        """Search a box around predicted corners c. The box starts on EVEN pixels so the
        half-res search samples the same 2x2 blocks as a full-frame search: corners then
        match the training extraction exactly (odd offsets gave errors of up to ~6 deg)."""
        h, w = gray.shape
        px = max(np.ptp(c[:, 0]), np.ptp(c[:, 1]))
        m = max(0.4 * px, 48)
        x0, y0 = (np.maximum(c.min(0) - m, 0) // 2 * 2).astype(int)
        x1, y1 = np.minimum(c.max(0) + m, [w, h]).astype(int)
        if x1 - x0 < 32 or y1 - y0 < 32:
            return []
        return [(i, d + [x0, y0]) for i, d in self.det.detect(gray[y0:y1, x0:x1], px)]

    def __call__(self, gray, want):
        found = {}
        last = {i: c for i, c in self.last.items() if i in want}
        for i, c in last.items():
            if i not in found:
                self._keep(found, self._detect_roi(gray, c + (c - self.prev[i]) if i in self.prev else c), want)
        # Any wanted tag still missing: the training cascade on the whole frame, every frame
        # (escalating only every N frames lost tag 9 for whole stretches in a replay).
        # A tag gone for > LOST_S (out of view) gets the slow full-res stages only every
        # LOST_EVERY frames, so a missing tag can't eat the CPU.
        now = time.monotonic()
        slow_ok = any(now - self.seen.get(i, now) <= LOST_S for i in want if i not in found) \
            or self.n % LOST_EVERY == 0
        stages = [lambda: self.det.detect(gray, 200)]                      # 1: half-res
        if slow_ok:
            stages += [lambda: self.det.detect(gray),                     # 2: full-res
                       lambda: self.det.detect(self.clahe.apply(gray))]   # 3: dark scenes
        for search in stages:
            if len(found) == len(want):
                break
            self._keep(found, search(), want)
        for i in want:
            if i in found or i not in self.seen:
                self.seen[i] = now
        self.prev, self.last = self.last, found
        self.n += 1
        poses = {}
        for tid, c in found.items():
            p = cc.solve_tag_pose(c, self.obj, self.K, self.dist, self.prev_R.get(tid))
            if p is not None:
                self.prev_R[tid] = p[0]
                poses[tid] = p[0]
        return poses


class R1Smoother:
    """Causal 1 s chordal mean of tag 1's rotation, holding the last pose through misses
    (the same treatment as training, train_eval.load_run, done frame by frame)."""

    def __init__(self, window_s=R1_SMOOTH_S):
        self.window_s = window_s
        self.buf = collections.deque()
        self.sum = np.zeros((3, 3))
        self.last = None

    def update(self, t, R1):
        if R1 is not None:
            self.last = R1
        if self.last is None:
            return None
        self.buf.append((t, self.last))
        self.sum += self.last
        while self.buf[0][0] <= t - self.window_s:
            self.sum -= self.buf.popleft()[1]
        U, _, Vt = np.linalg.svd(self.sum / len(self.buf))
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        return U @ D @ Vt


class Uncertainty:
    """Per-reading standard uncertainty (models/uncertainty_eval.py):
        u = sqrt(c0^2 + (|dv/dtheta| * s_zero)^2 + (k * |dv/dtheta| * sd_theta)^2)
    |dv/dtheta| = slope of the model's curve at the current smoothed angle (an angle-zero
    error matters most at low speed), sd_theta = spread of the angles in the 0.5 s window.
    While tag 9 is not seen the held speed gets older: u grows by lost_growth m/s per s.
    Everything is capped at max_mps."""

    def __init__(self, path, constant=None):
        self.constant = constant
        p = json.load(open(path)) if constant is None else {}
        self.c0, self.s_zero, self.k = p.get("c0", 0.0), p.get("s_zero", 0.0), p.get("k", 0.0)
        self.growth = p.get("lost_tag_growth_mps_per_s", 2.0)
        self.max = p.get("max_mps", 5.0)

    def __call__(self, model):
        """Uncertainty of the current reading from the model's angle window."""
        if self.constant is not None:
            return self.constant
        angles = np.array([a for _, a in model._buf])
        th = np.radians(np.clip(angles.mean(), -80, 80))
        v = np.sqrt(max(model.a * np.tan(th) + model.b, 0.25))
        g = abs(model.a / np.cos(th) ** 2 / (2 * v)) * np.pi / 180      # m/s per degree
        u = np.sqrt(self.c0 ** 2 + (g * self.s_zero) ** 2 + (self.k * g * angles.std()) ** 2)
        return float(min(u, self.max))

    def aged(self, u, lost_s):
        if self.constant is not None:
            return self.constant
        return float(min(u + self.growth * max(lost_s, 0.0), self.max))


def push_angle(model, t, ang):
    """Add one frame's angle to the model's causal window (as WindPhysics.update does)."""
    model._buf.append((t, ang))
    model._sum += ang
    while model._buf and model._buf[0][0] <= t - model.window_s:
        model._sum -= model._buf.popleft()[1]


class Grabber(threading.Thread):
    """Reads EVERY camera frame and records it, whatever the tracking speed; the tracking
    loop takes the newest frame (older ones it had no time for are only recorded)."""

    def __init__(self, source, rec):
        super().__init__(daemon=True)
        self.source, self.rec = source, rec
        self.cond = threading.Condition()
        self.latest, self.seq, self.taken = None, 0, 0
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            frame, ts = self.source.read()
            if self.rec:
                self.rec.write(frame, ts)
            with self.cond:
                self.latest = (frame, ts)
                self.seq += 1
                self.cond.notify()

    def read(self):
        with self.cond:
            while self.seq == self.taken:
                self.cond.wait()
            self.taken = self.seq
            return self.latest


def rest_calibrate(model, t, R9, R1, ref_axis):
    """Zero the model exactly as in training: tag 1 held through misses, back-filled,
    causally smoothed over 1 s; rest frames = those with tag 9 seen."""
    t = np.asarray(t)
    R9 = np.asarray(R9)
    R1 = np.asarray(R1)
    ok1 = np.isfinite(R1[:, 0, 0])
    R1f = R1.copy()
    last = None
    for i in range(len(R1f)):
        if ok1[i]:
            last = R1f[i]
        elif last is not None:
            R1f[i] = last
    R1f[:np.argmax(ok1)] = R1[np.argmax(ok1)]
    R1f = smooth_rotations(t, R1f, R1_SMOOTH_S)
    ok = np.isfinite(R9[:, 0, 0]) & np.isfinite(R1f[:, 0, 0])
    model.set_rest(R9[ok], R1f[ok])
    ref = angle_ref(R9[ok], R1f[ok], ref_axis)
    return int(ok.sum()), float(np.std(ref)), float(np.mean(ref))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="/dev/ttyAMA0", help="serial port, or 'none' for no output")
    p.add_argument("--model", default=None,
                   help="model JSON (default: models/best/final/physics_start.json with the start-up "
                        "zero, models/best_rest_calib/final/physics_start_restcal.json with --no-zero)")
    p.add_argument("--uncertainty", type=float, default=None,
                   help="send this constant standard uncertainty (m/s) instead of the "
                        "per-reading one")
    p.add_argument("--unc-params", default=UNC_PARAMS,
                   help="per-reading uncertainty parameters (models/uncertainty_eval.py)")
    p.add_argument("--rest-s", type=float, default=2.0, help="tunnel-off zeroing time at the start")
    p.add_argument("--no-zero", action="store_true",
                   help="skip the start-up zero: use tag 9 vs tag 1 minus the rest-video zero "
                        "(tag 1 must stay visible)")
    p.add_argument("--input", help="replay a recorded video instead of the live camera")
    p.add_argument("--log", help="CSV of every frame's estimate (default with recording: next to the video)")
    p.add_argument("--no-record", action="store_true", help="do not record the live camera video")
    p.add_argument("--video-dir", default=os.path.join(HERE, "videos"))
    p.add_argument("--quality", type=int, default=95, help="recording JPEG quality")
    p.add_argument("--calib", default=os.path.join(ROOT, "camera", "camera_calibration.yaml"))
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--mode", choices=list(cc.MODES), default="fast")
    p.add_argument("--exposure", type=int, default=2000, help="exposure time in us")
    p.add_argument("--gain", type=float, default=16.0, help="analogue gain (runs were recorded at 16)")
    p.add_argument("--fps", type=float)
    args = p.parse_args()

    ref_model = WindPhysicsRestCal.load(MODEL_NOZERO)       # tag-1 axis + 15 Dec rest angle
    if args.no_zero:
        args.model = args.model or MODEL_NOZERO
        model = WindPhysicsRestCal.load(args.model)
    else:
        args.model = args.model or MODEL_ZERO
        model = WindPhysics.load(args.model)                # own-session zero, no correction
        if model.feature != "start":
            sys.exit("the start-up zero needs a 'start' model")
    U = Uncertainty(args.unc_params, args.uncertainty)
    unc = U.max if args.uncertainty is None else args.uncertainty   # before the first reading
    print(f"model {os.path.relpath(args.model, ROOT)}: a={model.a:.3f} b={model.b:.3f} "
          f"window {model.window_s} s")
    if args.uncertainty is None:
        print(f"uncertainty per reading: c0 {U.c0:.2f} m/s, angle zero {U.s_zero:.1f} deg, "
              f"jitter k {U.k:.2f}, +{U.growth:g} m/s per s while tag 9 is lost, max {U.max:g} m/s")
    else:
        print(f"uncertainty: constant {unc:.3f} m/s")

    K_cal, dist, calib_size = cc.load_calibration(args.calib)
    if args.input:
        source = cc.VideoSource(args.input)
    else:
        args.size = cc.DEFAULT_SIZE
        source = cc.CameraSource(args, calib_size)
    K = cc.calibration_for_view(K_cal, calib_size, source.crop, source.size)
    tracker = TagTracker(K, dist)

    rec = None
    if not args.input and not args.no_record:
        path = cc.new_video_path(args.video_dir, "live")
        rec = cc.VideoRecorder(path, source.size, source.nominal_fps, args.quality,
                               info=source.info(), gray=True)
        args.log = args.log or path[:-4] + "_wind.csv"
        print("recording ->", os.path.relpath(path, ROOT))
    # live: capture + record in their own thread (every frame); replay: every frame in order
    grabber = None
    if not args.input:
        grabber = Grabber(source, rec)
        grabber.start()

    sender = Sender(args.port)
    sender.latest = (0.0, unc)
    sender.start()
    print(f"sending {RATE_HZ} lines/s to {args.port}")

    log = None
    if args.log:
        log = open(args.log, "w", newline="", buffering=1)
        lw = csv.writer(log)
        lw.writerow(["time_s", "frame", "tag9_ok", "tag1_ok", "phase", "angle_deg", "speed_mps", "unc_mps"])

    rest_t, rest_R9, rest_R1 = [], [], []
    rest_t0 = None
    zeroed = args.no_zero
    r1s = R1Smoother()
    t0 = None
    frame_no = 0
    last9 = None
    stat_t, stat_frames, stat_9, stat_sent = time.monotonic(), 0, 0, 0
    nan33 = np.full((3, 3), np.nan)
    u_now = unc
    if args.no_zero:
        print(f"NO ZERO: angle = tag 9 vs tag 1 - {model.ref_true_deg:.2f} deg (rest video); "
              "keep tag 1 in view. RUNNING")
    else:
        print(f"ZEROING: tunnel off, pendulum still - hold for {args.rest_s:g} s with tags 1 and 9 visible")
    try:
        while True:
            frame, ts = grabber.read() if grabber else source.read()
            if frame is None:
                break
            if t0 is None:
                t0 = ts
            t = ts - t0
            poses = tracker(frame.gray, (TAG9, TAG1) if not zeroed or args.no_zero else (TAG9,))
            R9 = poses.get(TAG9)
            angle = float("nan")
            if not zeroed:
                if rest_t0 is None and TAG9 in poses and TAG1 in poses:
                    rest_t0 = t
                if rest_t0 is not None:
                    rest_t.append(t)
                    rest_R9.append(R9 if R9 is not None else nan33)
                    rest_R1.append(poses.get(TAG1, nan33))
                    if t - rest_t0 >= args.rest_s:
                        n_ok, sd, ref_rest = rest_calibrate(model, rest_t, rest_R9, rest_R1,
                                                            ref_model.ref_axis)
                        if n_ok >= 10:
                            zeroed = True
                            print(f"ZERO SET from {n_ok} frames: this session's rest = 0 deg "
                                  f"(pendulum vs tag 1 {ref_rest:+.2f} deg, sd {sd:.2f}; "
                                  f"15 Dec zero video {ref_model.ref_true_deg:+.2f})")
                            if sd > STILL_SD_DEG:
                                print("  WARNING: pendulum was moving while zeroing - restart with it still")
                            print("RUNNING: you can start the tunnel")
                        else:
                            print(f"only {n_ok} usable zeroing frames - trying again")
                            rest_t, rest_R9, rest_R1, rest_t0 = [], [], [], None
            R1s = r1s.update(t, poses.get(TAG1)) if args.no_zero else None
            if args.no_zero and R9 is not None and R1s is not None:
                angle = float(angle_ref(R9[None], R1s[None], model.ref_axis)[0]) - model.ref_true_deg
                push_angle(model, t, angle)
                last9 = t
            elif zeroed and not args.no_zero and R9 is not None:
                model.update(t, R9)
                angle = model._buf[-1][1]
                last9 = t
            if last9 == t:
                v = model.speed()
                if np.isfinite(v):
                    u_now = U(model)
                    sender.latest = (v, u_now)
            elif last9 is not None and np.isfinite(sender.latest[0]):
                # tag 9 not seen this frame: hold the speed, let its uncertainty grow
                sender.latest = (sender.latest[0], U.aged(u_now, t - last9))
            if log:
                speed, u = sender.latest
                lw.writerow([f"{t:.6f}", frame_no, int(TAG9 in poses), int(TAG1 in poses),
                             "run" if zeroed else "zero", f"{angle:.4f}", f"{speed:.4f}", f"{u:.4f}"])
            frame_no += 1
            stat_frames += 1
            stat_9 += TAG9 in poses
            now = time.monotonic()
            if now - stat_t >= 1.0:
                dt = now - stat_t
                speed, _ = sender.latest
                warn = "  TAG 9 LOST" if zeroed and (last9 is None or t - last9 > 0.5) else ""
                if args.no_zero and r1s.last is None:
                    warn += "  TAG 1 NOT SEEN YET"
                if rec and rec.dropped:
                    warn += f"  REC DROPPED {rec.dropped}"
                print(f"t {t:7.1f} s  {stat_frames / dt:5.1f} fps  tag9 {stat_9 / max(stat_frames, 1):4.0%}  "
                      f"skipped {source.skipped}  "
                      f"{f'recorded {grabber.seq} ' if rec else ''}sent {(sender.sent - stat_sent) / dt:5.1f} Hz  "
                      f"{'run ' if zeroed else 'zero'}  angle {angle:6.2f}  speed {speed:6.3f} "
                      f"+/- {sender.latest[1]:.3f} m/s{warn}",
                      flush=True)
                stat_t, stat_frames, stat_9, stat_sent = now, 0, 0, sender.sent
    except KeyboardInterrupt:
        pass
    finally:
        sender.stop.set()
        sender.join(timeout=1)
        if grabber:
            grabber.stop.set()
            grabber.join(timeout=2)
        if rec:
            rec.close()
        source.close()
        if log:
            log.close()
            print("saved", args.log)


if __name__ == "__main__":
    main()
