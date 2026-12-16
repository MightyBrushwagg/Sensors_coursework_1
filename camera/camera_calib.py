#!/usr/bin/env python3
"""
Raspberry Pi HQ Camera (IMX477) on CAM/DISP 0 -- viewing + intrinsic calibration.

Subcommands
-----------
  preview     Live view with a focus-sharpness readout (use it to focus the
              manual lens and set the aperture).
  capture     Live view with live checkerboard detection. SPACE saves a
              full-resolution frame, 'a' toggles auto-capture, 'q' quits.
  calibrate   Runs cv2.calibrateCamera on the saved images and writes
              camera matrix + distortion coefficients to YAML.
  undistort   Live view, raw vs. undistorted side by side, using a
              calibration file.

Typical workflow
----------------
  python3 camera_calib.py preview
  python3 camera_calib.py capture
  python3 camera_calib.py calibrate
  python3 camera_calib.py undistort
  python3 camera_calib.py preview --undistort    # corrected view only
  python3 camera_calib.py track --log swing.csv  # AprilTag 36h11 pendulum tracking
  python3 camera_calib.py record                 # r = start/stop, saves videos/rec_*.avi
  python3 camera_calib.py track --record --log swing.csv   # track live AND save video
  python3 camera_calib.py track --input videos/rec_X.avi --log swing.csv  # analyse later
  python3 camera_calib.py track --mode fast --log swing.csv   # 120 fps (centre crop)
  python3 camera_calib.py record --mode fast                  # 120 fps video

Defaults match the COMP0241 ChArUco board: 7x5 squares, 30 mm squares,
18 mm markers, DICT_6X6_250. Override with --cols/--rows/--square/--marker/--dict.
For a plain chessboard use --board chessboard, and --cols/--rows are then the
INNER corners (a 10x7-square board has 9x6 inner corners).
Measure the printed square size with a ruler - printers often rescale.

Calibration is only valid for the resolution, focus and zoom it was taken at:
lock the lens focus ring before capturing, and do not change --width/--height
between capture and use.
"""

import argparse
import glob
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("OpenCV missing:  sudo apt install python3-opencv")

# IMX477 full-FOV sensor modes: 4056x3040 (~10 fps) or 2x2 binned 2028x1520 (~40 fps).
DEFAULT_SIZE = (2028, 1520)
DISPLAY_WIDTH = 1280           # preview windows are scaled to this width
SENSOR_FULL = (4056, 3040)     # IMX477 active pixel array

# Speed modes (COMP0219 week 6 tutorial, section 3.1). The frame rate is set by
# the SENSOR MODE, not by the output size: only the 1332x990 modes go above
# ~45 fps, and only at 10 or 8 bits per pixel (Picamera2 picks 12 bits unless
# told otherwise). The 1332x990 modes read just the central 2664x1980 pixels
# (2x2 binned), so the view is narrower: ~2/3 of the width and height.
MODES = {
    #          output size   bits  fps   window: show every Nth frame, width
    "full":  dict(size=(2028, 1520), bit_depth=12, fps=45, show_every=1, display=1280),
    "fast":  dict(size=(1332, 990), bit_depth=10, fps=120, show_every=6, display=666),
    "fast8": dict(size=(1332, 990), bit_depth=8, fps=148, show_every=7, display=666),
}
# Part of the sensor (ScalerCrop, full-res pixels) each output size shows. Used
# to pick the right calibration for a recorded video with no _camera.json.
KNOWN_CROPS = {
    (2028, 1520): (0, 0, 4056, 3040),
    (4056, 3040): (0, 0, 4056, 3040),
    (1332, 990): (696, 528, 2664, 1980),
    (2028, 1080): (0, 440, 4056, 2160),
}
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


# --------------------------------------------------------------------------- camera
def open_camera(size, camera_num=0, controls=None, bit_depth=None, buffers=4,
                fmt="RGB888"):
    """Start Picamera2 on the given port, returning BGR frames of `size`.

    `controls` is an optional dict of libcamera controls, e.g.
    {"ExposureTime": 2000, "AnalogueGain": 4.0, "FrameDurationLimits": (20000, 20000)}.
    With `bit_depth`, the sensor mode is requested explicitly as
    {"output_size": size, "bit_depth": bit_depth} (tutorial 3.1); that is how
    the fast 1332x990 modes are selected.
    """
    from picamera2 import Picamera2

    cam = Picamera2(camera_num)
    if bit_depth:
        mode = {"sensor": {"output_size": tuple(size), "bit_depth": bit_depth}}
    else:
        # Request a raw mode with the full sensor FOV so the image is not cropped
        # (cropped modes would invalidate a calibration taken in another mode).
        raw_size = (4056, 3040) if size[0] > 2028 else (2028, 1520)
        mode = {"raw": {"size": raw_size}}
    config = cam.create_video_configuration(
        main={"size": tuple(size), "format": fmt},  # RGB888 == BGR in memory
        buffer_count=buffers,
        **mode,
    )
    if controls:
        config["controls"].update(controls)
    cam.configure(config)
    cam.start()
    time.sleep(1.0)  # let AE/AWB settle
    return cam


def grab(cam):
    return cam.capture_array("main")


def grab_timed(cam):
    """Frame plus its sensor timestamp in seconds (start of exposure, monotonic)."""
    req = cam.capture_request()
    try:
        frame = req.make_array("main")
        ts = req.get_metadata().get("SensorTimestamp")
    finally:
        req.release()
    return frame, (ts * 1e-9 if ts else time.monotonic())


class Frame:
    """One camera/video frame. `gray` is always available cheaply; the colour
    (BGR) image is only made when something asks for it (window, recording).

    From the live camera, frames arrive as YUV420: the first plane IS the grey
    image, so tracking needs no colour conversion and copies 1/3 of the data
    of an RGB frame. That matters at 120 fps, where a frame has 8.3 ms.
    """
    __slots__ = ("gray", "_yuv", "_bgr", "_w")

    def __init__(self, gray, yuv=None, bgr=None, width=None):
        self.gray, self._yuv, self._bgr, self._w = gray, yuv, bgr, width

    @classmethod
    def from_yuv420(cls, yuv, size):
        w, h = size
        return cls(yuv[:h, :w], yuv=yuv, width=w)

    @classmethod
    def from_bgr(cls, bgr):
        return cls(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), bgr=bgr)

    def bgr(self):
        if self._bgr is None:
            self._bgr = cv2.cvtColor(self._yuv, cv2.COLOR_YUV2BGR_I420)[:, :self._w]
        return self._bgr


def to_display(img, width=DISPLAY_WIDTH):
    scale = width / img.shape[1]
    if scale >= 1:
        return img.copy()
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def sharpness(gray):
    """Variance of the Laplacian over the central region: higher = sharper."""
    h, w = gray.shape
    roi = gray[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    return cv2.Laplacian(roi, cv2.CV_64F).var()


def put_text(img, lines, color=(0, 255, 0)):
    for i, line in enumerate(lines):
        y = 28 + 28 * i
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


# --------------------------------------------------------------------------- board
class Board:
    """Calibration target: a ChArUco board (default) or a plain chessboard.

    detect(gray) -> (image_points (N,1,2), object_points (N,3)) or None.
    Works with OpenCV 4.6 (legacy aruco API) and 4.7+ (CharucoDetector).
    """

    def __init__(self, args):
        self.kind = args.board
        self.cols, self.rows = args.cols, args.rows
        self.square = args.square
        if self.kind == "chessboard":
            # cols/rows are INNER corners for a plain chessboard
            self.pattern = (self.cols, self.rows)
            objp = np.zeros((self.cols * self.rows, 3), np.float32)
            objp[:, :2] = np.mgrid[0:self.cols, 0:self.rows].T.reshape(-1, 2) * self.square
            self.objp = objp
            return
        # ChArUco: cols/rows are SQUARES, inner corners are (cols-1)*(rows-1)
        A = cv2.aruco
        self.dictionary = A.getPredefinedDictionary(getattr(A, args.dict))
        size = args.marker
        if hasattr(A, "CharucoBoard_create"):                      # OpenCV <= 4.6
            self.board = A.CharucoBoard_create(self.cols, self.rows, self.square, size, self.dictionary)
            self.corners3d = np.asarray(self.board.chessboardCorners, np.float32)
            self.detector = None
            self.params = A.DetectorParameters_create()
        else:                                                      # OpenCV >= 4.7
            self.board = A.CharucoBoard((self.cols, self.rows), self.square, size, self.dictionary)
            self.corners3d = np.asarray(self.board.getChessboardCorners(), np.float32)
            self.detector = A.CharucoDetector(self.board)
        self.min_corners = 8

    def detect(self, gray, fast=False):
        if self.kind == "chessboard":
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            if fast:
                flags |= cv2.CALIB_CB_FAST_CHECK
            ok, corners = cv2.findChessboardCorners(gray, self.pattern, flags)
            if not ok:
                return None
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)
            return corners, self.objp

        A = cv2.aruco
        if self.detector is not None:
            cc, ci, _, _ = self.detector.detectBoard(gray)
        else:
            mc, mi, _ = A.detectMarkers(gray, self.dictionary, parameters=self.params)
            if mi is None or len(mi) < 2:
                return None
            _, cc, ci = A.interpolateCornersCharuco(mc, mi, gray, self.board)
        if ci is None or len(ci) < self.min_corners:
            return None
        return cc.astype(np.float32), self.corners3d[ci.ravel()]

    def draw(self, img, corners):
        if self.kind == "chessboard":
            cv2.drawChessboardCorners(img, self.pattern, corners, True)
        else:
            for x, y in corners.reshape(-1, 2):
                cv2.circle(img, (int(x), int(y)), 5, (0, 255, 0), -1)


# --------------------------------------------------------------------------- commands
def make_undistort_maps(calib_path, alpha, size=None, crop=None):
    """Load a calibration and build remap tables. Returns (size, map1, map2).
    With `size` (and optionally `crop`) the calibration is converted to that
    sensor mode, e.g. the 1332x990 fast mode."""
    K, dist, calib_size = load_calibration(calib_path)
    if size is None or tuple(size) == calib_size and crop in (None, (0, 0) + SENSOR_FULL):
        size = calib_size
    else:
        size = tuple(size)
        K = calibration_for_view(K, calib_size, crop, size)
    # alpha=0 crops to valid pixels only; alpha=1 keeps every source pixel.
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, alpha, size)
    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, newK, size, cv2.CV_16SC2)
    return size, map1, map2


def cmd_preview(args):
    m = MODES[args.mode]
    size, maps = m["size"] if args.mode != "full" else tuple(args.size), None
    if args.undistort:
        size, map1, map2 = make_undistort_maps(args.calib, args.alpha,
                                               size if args.mode != "full" else None)
        maps = (map1, map2)
    cam = open_camera(size, args.camera, camera_controls(args, m),
                      m["bit_depth"] if args.mode != "full" else None, buffers=6)
    print("Sensor mode in use:", cam.camera_configuration()["sensor"])
    mode = "UNDISTORTED" if maps else "raw"
    print(f"Preview running ({mode}). 's' = save snapshot, 'q' = quit.")
    try:
        while True:
            frame = grab(cam)
            if maps:
                frame = cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            disp = to_display(frame, m["display"])
            put_text(disp, [f"{frame.shape[1]}x{frame.shape[0]}  {mode}",
                            f"sharpness (centre): {sharpness(gray):8.1f}"])
            cv2.imshow("HQ camera preview", disp)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                tag = "undistorted" if maps else "snapshot"
                name = time.strftime(f"{tag}_%Y%m%d_%H%M%S.png")
                cv2.imwrite(name, frame)  # saves what is shown (corrected if --undistort)
                print("saved", name)
    finally:
        cam.stop()
        cv2.destroyAllWindows()


def cmd_capture(args):
    board = Board(args)
    os.makedirs(args.dir, exist_ok=True)
    existing = len(glob.glob(os.path.join(args.dir, "*.png")))
    count = existing
    auto = False
    last_auto = 0.0
    last_centre = None

    cam = open_camera(args.size, args.camera)
    print(f"Saving to {args.dir}/ ({existing} already there).")
    print("SPACE = save (always), a = toggle auto-capture (only when board found), q = quit.")
    print("Aim for 20-30 images: cover all corners/edges of the frame, tilt the board,")
    print("vary distance. Keep the board still when saving (no motion blur).")
    print("Focus the lens first ('preview' mode) - blurry images give poor results.")
    try:
        while True:
            frame = grab(cam)
            disp = to_display(frame)
            scale = disp.shape[1] / frame.shape[1]
            # Detect on the downscaled image for a responsive preview.
            gray_small = cv2.cvtColor(disp, cv2.COLOR_BGR2GRAY)
            det = board.detect(gray_small, fast=True)
            found = det is not None
            corners = det[0] if found else None
            if found:
                board.draw(disp, corners)

            status = "AUTO ON" if auto else "manual"
            nc = len(corners) if found else 0
            put_text(disp, [f"saved: {count}   [{status}]",
                            f"board FOUND ({nc} corners)" if found else "board not found",
                            f"sharpness: {sharpness(gray_small):.0f}"],
                        (0, 255, 0) if found else (0, 0, 255))
            cv2.imshow("Calibration capture", disp)
            k = cv2.waitKey(1) & 0xFF

            save = k == ord(" ")
            if auto and found and time.time() - last_auto > args.interval:
                # Only auto-save if the board has moved noticeably since last save.
                centre = corners.reshape(-1, 2).mean(axis=0) / scale
                if last_centre is None or np.linalg.norm(centre - last_centre) > 0.08 * frame.shape[1]:
                    save = True
                    last_centre = centre
            if save:
                # SPACE always saves, even if the live (downscaled, fast-check)
                # detector missed the board; 'calibrate' re-detects at full
                # resolution and skips any image where the board isn't found.
                path = os.path.join(args.dir, f"calib_{count:03d}.png")
                cv2.imwrite(path, frame)  # full resolution, lossless
                count += 1
                last_auto = time.time()
                print("saved", path, "" if found else "(board NOT detected live)")
                flash = np.full_like(disp, 255)
                cv2.imshow("Calibration capture", flash)
                cv2.waitKey(60)
            if k == ord("a"):
                auto = not auto
                print("auto-capture", "ON" if auto else "OFF")
            if k == ord("q"):
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()
    print(f"{count} images in {args.dir}/")


def cmd_calibrate(args):
    board = Board(args)
    files = sorted(glob.glob(os.path.join(args.dir, "*.png")) +
                   glob.glob(os.path.join(args.dir, "*.jpg")))
    if not files:
        sys.exit(f"No images in {args.dir}/ - run 'capture' first.")

    obj_pts, img_pts, used = [], [], []
    image_size = None
    for f in files:
        img = cv2.imread(f)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = gray.shape[::-1]
        elif gray.shape[::-1] != image_size:
            print(f"  skip {f}: size {gray.shape[::-1]} != {image_size}")
            continue
        det = board.detect(gray)
        if det is None:
            print(f"  skip {f}: board not found")
            continue
        img_pts.append(det[0])
        obj_pts.append(det[1])
        used.append(f)
    print(f"Board found in {len(used)}/{len(files)} images, size {image_size}.")
    if len(used) < 10:
        print("WARNING: fewer than 10 usable views - result will be unreliable.")
    if len(used) < 3:
        sys.exit("Not enough views to calibrate.")

    flags = cv2.CALIB_RATIONAL_MODEL if args.rational else 0
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_pts, img_pts, image_size, None, None, flags=flags)

    # Per-view reprojection error, to spot bad frames.
    per_view = []
    for op, ip, rv, tv in zip(obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rv, tv, K, dist)
        per_view.append(np.sqrt(np.mean(np.sum((ip - proj) ** 2, axis=2))))

    print(f"\nRMS reprojection error: {rms:.4f} px  (good: < 0.5, ok: < 1.0)")
    print("\nPer-image error (worst first):")
    for e, f in sorted(zip(per_view, used), reverse=True)[:10]:
        flag = "   <-- consider deleting & recalibrating" if e > 2 * np.median(per_view) else ""
        print(f"  {e:6.3f} px  {os.path.basename(f)}{flag}")

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    # IMX477 pixel pitch is 1.55 um; at 2028-wide (2x2 binned) it is 3.1 um.
    pitch_mm = 1.55e-3 * (4056 / image_size[0])
    hfov = 2 * np.degrees(np.arctan(image_size[0] / (2 * fx)))
    vfov = 2 * np.degrees(np.arctan(image_size[1] / (2 * fy)))
    print("\nCamera matrix K:\n", K)
    print("Distortion coeffs:", dist.ravel())
    print(f"fx={fx:.1f} fy={fy:.1f} px  cx={cx:.1f} cy={cy:.1f} px")
    print(f"Equivalent focal length: {fx * pitch_mm:.2f} mm (pixel pitch {pitch_mm * 1e3:.2f} um)")
    print(f"FOV: {hfov:.1f} deg H x {vfov:.1f} deg V")

    fs = cv2.FileStorage(args.out, cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", image_size[0])
    fs.write("image_height", image_size[1])
    fs.write("camera_matrix", K)
    fs.write("distortion_coefficients", dist)
    fs.write("rms_reprojection_error", rms)
    fs.write("board_type", args.board)
    fs.write("board_cols", args.cols)
    fs.write("board_rows", args.rows)
    fs.write("square_size_mm", args.square)
    fs.write("num_views", len(used))
    fs.write("calibrated", time.strftime("%Y-%m-%d %H:%M:%S"))
    fs.release()
    print(f"\nSaved calibration to {args.out}")

    if args.show:
        img = cv2.imread(used[0])
        und = cv2.undistort(img, K, dist)
        cv2.imshow("first image: raw | undistorted", to_display(np.hstack([img, und])))
        print("Press any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def load_calibration(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        sys.exit(f"Cannot open {path} - run 'calibrate' first.")
    K = fs.getNode("camera_matrix").mat()
    dist = fs.getNode("distortion_coefficients").mat()
    size = (int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real()))
    fs.release()
    return K, dist, size


def calibration_for_view(K, calib_size, crop, out_size):
    """Camera matrix for a different sensor mode / crop than the calibration.

    The calibration images cover the whole sensor (capture uses full-FOV
    modes). A mode that shows `crop` = (x, y, w, h) of the full-resolution
    sensor, scaled to `out_size`, sees the same lens through a shifted and
    rescaled pixel grid: focal lengths scale, the principal point shifts.
    Distortion coefficients act on normalised coordinates and are unchanged.
    E.g. 2028x1520 calibration -> 1332x990 fast mode: same scale (both 2x2
    binned), principal point shifted by (-348, -264).
    """
    if crop is None:
        crop = KNOWN_CROPS.get(tuple(out_size), (0, 0) + SENSOR_FULL)
    sx_c, sy_c = SENSOR_FULL[0] / calib_size[0], SENSOR_FULL[1] / calib_size[1]
    sx_v, sy_v = crop[2] / out_size[0], crop[3] / out_size[1]
    K2 = K.astype(np.float64).copy()
    K2[0, 0] = K[0, 0] * sx_c / sx_v
    K2[1, 1] = K[1, 1] * sy_c / sy_v
    K2[0, 1] = K[0, 1] * sx_c / sx_v
    # pixel centres: full-res coordinate of calib pixel u is (u + 0.5) * s - 0.5
    K2[0, 2] = ((K[0, 2] + 0.5) * sx_c - crop[0]) / sx_v - 0.5
    K2[1, 2] = ((K[1, 2] + 0.5) * sy_c - crop[1]) / sy_v - 0.5
    return K2


def cmd_undistort(args):
    size, map1, map2 = make_undistort_maps(args.calib, args.alpha)
    if tuple(args.size) != size:
        print(f"Note: using calibrated resolution {size} instead of {tuple(args.size)}.")

    cam = open_camera(size, args.camera)
    print("Left: raw, right: undistorted. 'q' = quit.")
    try:
        while True:
            frame = grab(cam)
            und = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
            cv2.imshow("raw | undistorted", to_display(np.hstack([frame, und])))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()


# --------------------------------------------------------------------------- video
def camera_controls(args, mode=None):
    """libcamera controls from --exposure/--gain/--fps (and the mode's fps)."""
    controls = {}
    if getattr(args, "exposure", 0) and args.exposure > 0:
        frame_fps = getattr(args, "fps", None) or (mode or {}).get("fps")
        if frame_fps and args.exposure > 1e6 / frame_fps:
            print(f"WARNING: exposure {args.exposure} us is longer than one frame at "
                  f"{frame_fps:g} fps ({1e6 / frame_fps:.0f} us); the frame rate will drop.")
        controls.update({"AeEnable": False, "ExposureTime": int(args.exposure),
                         "AnalogueGain": float(args.gain)})
    fps = getattr(args, "fps", None) or (mode or {}).get("fps")
    if fps:
        frame_us = int(1e6 / fps)
        controls["FrameDurationLimits"] = (frame_us, frame_us)
    return controls


class CameraSource:
    """Live frames + sensor timestamps (s) from the Pi camera, in a speed mode."""
    live = True

    def __init__(self, args, size=None):
        self.mode = MODES[args.mode]
        fast = args.mode != "full"
        self.size = tuple(self.mode["size"] if fast else (size or args.size))
        self.cam = open_camera(self.size, args.camera, camera_controls(args, self.mode),
                               self.mode["bit_depth"] if fast else None,
                               buffers=8 if fast else 6, fmt="YUV420")
        self.sensor_mode = self.cam.camera_configuration()["sensor"]
        md = self.cam.capture_metadata()
        self.crop = tuple(md.get("ScalerCrop", KNOWN_CROPS.get(self.size, (0, 0) + SENSOR_FULL)))
        self.frame_duration = md.get("FrameDuration", 0) * 1e-6     # s
        self.nominal_fps = 1.0 / self.frame_duration if self.frame_duration else 30.0
        print(f"Sensor mode in use: {self.sensor_mode}  ScalerCrop {self.crop}  "
              f"camera set to {self.nominal_fps:.1f} fps")
        self.skipped = 0
        self._last_ts = None

    def read(self):
        yuv, ts = grab_timed(self.cam)
        frame = Frame.from_yuv420(yuv, self.size)
        # A gap of more than one frame time between sensor timestamps means
        # frames were skipped (tutorial 3.2).
        if self._last_ts is not None and self.frame_duration:
            self.skipped += max(0, round((ts - self._last_ts) / self.frame_duration) - 1)
        self._last_ts = ts
        return frame, ts

    def info(self):
        return {"size": list(self.size), "scaler_crop": list(self.crop),
                "sensor_mode": {k: (list(v) if isinstance(v, tuple) else v)
                                for k, v in self.sensor_mode.items()},
                "fps": round(self.nominal_fps, 3)}

    def close(self):
        self.cam.stop()
        self.cam.close()


def timestamps_path(video_path):
    return os.path.splitext(video_path)[0] + "_frames.csv"


def camera_info_path(video_path):
    return os.path.splitext(video_path)[0] + "_camera.json"


class VideoSource:
    """Frames from a recorded video; timestamps from its _frames.csv if present."""
    live = False

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            sys.exit(f"Cannot open video {path}")
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.times = None
        tp = timestamps_path(path)
        if os.path.exists(tp):
            self.times = np.loadtxt(tp, delimiter=",", skiprows=1, usecols=1, ndmin=1)
            print(f"using frame timestamps from {tp}")
        else:
            print(f"no {tp}: assuming a constant {self.fps:.2f} fps")
        self.crop = KNOWN_CROPS.get(self.size)
        ip = camera_info_path(path)
        if os.path.exists(ip):
            with open(ip) as f:
                self.crop = tuple(json.load(f)["scaler_crop"])
        print(f"video {self.size[0]}x{self.size[1]}, sensor crop {self.crop}")
        self.skipped = 0
        self.nominal_fps = self.fps
        self.i = 0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None, None
        if self.times is not None and self.i < len(self.times):
            ts = float(self.times[self.i])
        else:
            ts = self.i / self.fps
        self.i += 1
        return Frame.from_bgr(frame), ts

    def close(self):
        self.cap.release()


class VideoRecorder:
    """Records frames to an MJPEG .avi without slowing the live loop.

    Frames are JPEG-encoded on a small thread pool and streamed, in order, to
    ffmpeg, which only packs them into the .avi (no re-encoding). The true
    sensor timestamp of every frame goes to <name>_frames.csv, because the
    container's nominal frame rate is not exact. If encoding falls behind,
    frames are dropped (and counted) rather than stalling tracking; the
    timestamps then show the gap.
    """

    def __init__(self, path, size, fps=40.0, quality=95, workers=3, info=None, gray=False):
        if shutil.which("ffmpeg") is None:
            sys.exit("ffmpeg not found:  sudo apt install ffmpeg")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.quality = quality
        self.gray = gray
        self.proc = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", f"{fps:g}",
             "-i", "-", "-c:v", "copy", path],
            stdin=subprocess.PIPE)
        if info:
            with open(camera_info_path(path), "w") as f:
                json.dump(info, f, indent=1)
        self.ts_file = open(timestamps_path(path), "w", buffering=1)
        self.ts_file.write("frame,time_s\n")
        self.pool = ThreadPoolExecutor(workers)
        self.pending = queue.Queue(maxsize=max(12, int(fps // 4)))  # ~0.25 s of slack
        self.written = 0
        self.dropped = 0
        self.t0 = None
        self.writer = threading.Thread(target=self._write_loop, daemon=True)
        self.writer.start()

    def _encode(self, frame):
        if isinstance(frame, Frame):
            # greyscale: no colour conversion and ~3x cheaper to encode
            img = frame.gray if self.gray else frame.bgr()        # converted in the worker
        else:
            img = frame
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1].tobytes()

    def write(self, frame, ts):
        if self.t0 is None:
            self.t0 = ts
        try:
            self.pending.put_nowait((self.pool.submit(self._encode, frame), ts - self.t0))
        except queue.Full:
            self.dropped += 1

    def _write_loop(self):
        while True:
            item = self.pending.get()
            if item is None:
                break
            fut, t = item
            self.proc.stdin.write(fut.result())
            self.ts_file.write(f"{self.written},{t:.6f}\n")
            self.written += 1

    def close(self):
        self.pending.put(None)
        self.writer.join()
        self.pool.shutdown()
        self.proc.stdin.close()
        self.proc.wait()
        self.ts_file.close()
        msg = f"saved {self.path} ({self.written} frames"
        if self.written > 1:
            dur = np.loadtxt(timestamps_path(self.path), delimiter=",", skiprows=1,
                             usecols=1, ndmin=1)[-1]
            msg += f", {dur:.1f} s, {self.written / max(dur, 1e-9):.1f} fps"
        if self.dropped:
            msg += f", {self.dropped} DROPPED - lower --fps or --quality"
        print(msg + ")")


def new_video_path(directory, prefix="rec"):
    return os.path.join(directory, time.strftime(f"{prefix}_%Y%m%d_%H%M%S.avi"))


def open_window_early(name, mode):
    """Opening a window is slow; do it before the camera starts so the first
    frames aren't dropped (tutorial 3.2)."""
    w = mode["display"]
    cv2.imshow(name, np.zeros((w * 3 // 4, w, 3), np.uint8))
    cv2.waitKey(300)


def cmd_record(args):
    open_window_early("Record", MODES[args.mode])
    source = CameraSource(args)
    rec = None
    m = source.mode
    show_every = args.show_every or m["show_every"]

    def start():
        r = VideoRecorder(new_video_path(args.dir), source.size, source.nominal_fps,
                          args.quality, info=source.info(), gray=args.gray)
        print("recording ->", r.path)
        return r

    if args.start:
        rec = start()
    print("r = start/stop recording, q = quit.")
    fps_t, fps_n, fps = time.monotonic(), 0, 0.0
    n = 0
    try:
        while True:
            frame, ts = source.read()
            if rec:
                rec.write(frame, ts)
            n += 1
            fps_n += 1
            if time.monotonic() - fps_t >= 1.0:
                fps = fps_n / (time.monotonic() - fps_t)
                fps_t, fps_n = time.monotonic(), 0
            # Drawing the window is expensive: only every Nth frame (tutorial 3.1).
            if n % show_every:
                continue
            disp = to_display(frame.bgr(), m["display"])
            if rec:
                cv2.circle(disp, (disp.shape[1] - 30, 30), 12, (0, 0, 255), -1)
                info = [f"REC  {ts - rec.t0:6.1f} s  {rec.written} frames"
                        + (f"  dropped {rec.dropped}" if rec.dropped else ""),
                        f"{fps:5.1f} fps  skipped {source.skipped}"]
            else:
                info = ["not recording (r = start)", f"{fps:5.1f} fps  skipped {source.skipped}"]
            put_text(disp, info, (0, 0, 255) if rec else (0, 255, 0))
            cv2.imshow("Record", disp)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("r"):
                if rec:
                    rec.close()
                    rec = None
                else:
                    rec = start()
            if k == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if rec:
            rec.close()
        source.close()
        cv2.destroyAllWindows()


# --------------------------------------------------------------------------- tracking
class TagDetector:
    """AprilTag/ArUco detection for OpenCV 4.6 (legacy API) and 4.7+."""

    def __init__(self, dict_name):
        A = cv2.aruco
        self.dictionary = A.getPredefinedDictionary(getattr(A, dict_name))
        params = A.DetectorParameters() if hasattr(A, "DetectorParameters") \
            and not hasattr(A, "DetectorParameters_create") else A.DetectorParameters_create()
        params.cornerRefinementMethod = A.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 3
        # Default 7 is too strict for low-contrast images (e.g. through the
        # tunnel wall): tag edges weren't thresholded and tags were missed.
        params.adaptiveThreshConstant = 2
        self.params = params
        self.detector = A.ArucoDetector(self.dictionary, params) if hasattr(A, "ArucoDetector") else None

    def detect_rois(self, gray, predicted):
        """Search a small box around where each tag is expected (one box per
        tag, so tags far apart don't make one huge box). `predicted` maps
        tag id -> expected corners. Returns detections in image coordinates."""
        h, w = gray.shape
        boxes = []                                # [x0, y0, x1, y1, tag_px]
        for pc in predicted.values():
            tag_px = max(np.ptp(pc[:, 0]), np.ptp(pc[:, 1]))
            margin = max(0.4 * tag_px, 48)        # room for motion + prediction error
            x0, y0 = np.maximum(pc.min(0) - margin, 0)
            x1, y1 = np.minimum(pc.max(0) + margin, [w, h])
            boxes.append([x0, y0, x1, y1, tag_px])
        # merge overlapping boxes so no area is searched twice
        merged = True
        while merged and len(boxes) > 1:
            merged = False
            for a in range(len(boxes)):
                for b in range(a + 1, len(boxes)):
                    A, B = boxes[a], boxes[b]
                    if A[0] < B[2] and B[0] < A[2] and A[1] < B[3] and B[1] < A[3]:
                        boxes[a] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]),
                                    max(A[3], B[3]), min(A[4], B[4])]
                        del boxes[b]
                        merged = True
                        break
                if merged:
                    break
        found = {}
        for x0, y0, x1, y1, tag_px in boxes:
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
            if x1 - x0 < 32 or y1 - y0 < 32:
                continue
            for i, c in self.detect(gray[y0:y1, x0:x1], tag_px):
                found.setdefault(i, c + [x0, y0])
        return list(found.items())

    def detect(self, gray, tag_px=None):
        """Detect tags. If tags are known to be large (`tag_px` > 120 px), search
        a half-size image (4x fewer pixels) and refine the corners on the full
        image, so accuracy is kept."""
        if tag_px and tag_px > 120:
            small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            out = []
            for i, c in self._detect(small):
                c = (c * 2.0 + 0.5).astype(np.float32).reshape(-1, 1, 2)
                c = cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), CRITERIA)
                out.append((i, c.reshape(4, 2)))
            return out
        return self._detect(gray)

    def _detect(self, gray):
        if self.detector is not None:
            corners, ids, _ = self.detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)
        if ids is None:
            return []
        return [(int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners)]


def tag_object_points(size):
    """Tag corners in the tag frame (x right, y up, z out of the tag), mm.
    Order matches ArUco/AprilTag detection: TL, TR, BR, BL."""
    h = size / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)


def solve_tag_pose(img_pts, obj_pts, K, dist, prev_R=None):
    """IPPE_SQUARE gives two candidate poses for a planar square (the classic
    flip ambiguity when the tag faces the camera). Keep the one closest to the
    previous frame's rotation so the angle doesn't jump between them."""
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
        obj_pts, img_pts.astype(np.float32), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not n:
        return None
    best = 0
    if prev_R is not None and n > 1:
        def dist_to_prev(rv):
            R, _ = cv2.Rodrigues(rv)
            return np.linalg.norm(cv2.Rodrigues(prev_R.T @ R)[0])
        best = min(range(n), key=lambda i: dist_to_prev(rvecs[i]))
    R, _ = cv2.Rodrigues(rvecs[best])
    return R, tvecs[best].reshape(3), float(np.ravel(errs)[best])


def draw_strip_chart(img, history, y0, height, span_deg, label, seconds):
    """Scrolling plot of (time, value) samples from the last `seconds`."""
    w = img.shape[1]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, y0), (w, y0 + height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    mid = y0 + height // 2
    cv2.line(img, (0, mid), (w, mid), (90, 90, 90), 1)
    if len(history) > 1:
        h = np.asarray(history, np.float32)
        t, v = h[:, 0], h[:, 1]
        xs = (w - 1) * (1 - (t[-1] - t) / seconds)
        ys = mid - np.clip(v / span_deg, -1, 1) * (height / 2 - 4)
        pts = np.stack([xs, ys], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, (0, 255, 255), 2)
    cv2.putText(img, f"{label}  (+/-{span_deg:g} deg, {seconds:g} s)", (8, y0 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)


def cmd_track(args):
    K_cal, dist, calib_size = load_calibration(args.calib)
    detector = TagDetector(args.dict)
    obj_pts = tag_object_points(args.tag_size)
    axis_len = args.tag_size * 0.75

    if args.input:
        source = VideoSource(args.input)
        m = MODES["fast"] if source.size == MODES["fast"]["size"] else MODES["full"]
    else:
        open_window_early("Tag tracking", MODES[args.mode])
        source = CameraSource(args, calib_size)
        m = source.mode
    size = source.size
    # Calibration converted to this sensor mode / crop (identity for full view).
    K = calibration_for_view(K_cal, calib_size, source.crop, size)
    if not np.allclose(K, K_cal):
        print(f"calibration converted to {size[0]}x{size[1]} crop {source.crop}: "
              f"fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}")
    show_every = args.show_every or m["show_every"]
    full_every = max(15, int(source.nominal_fps / 4))   # periodic full-frame search
    rec = None
    if args.record is not None:
        if args.input:
            sys.exit("--record only works with the live camera.")
        path = args.record or new_video_path(os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "videos"), "track")
        rec = VideoRecorder(path, size, source.nominal_fps, args.quality,
                            info=source.info(), gray=args.gray)
        print("recording raw video ->", path)

    log = None
    if args.log:
        log = open(args.log, "w", buffering=1)  # line-buffered: data survives Ctrl+C
        log.write("time_s,frame,tag_id,x_mm,y_mm,z_mm,dx_mm,dy_mm,dz_mm,"
                  "rot_x_deg,rot_y_deg,rot_z_deg,swing_deg,reproj_px\n")
        print("logging to", args.log)

    axis_idx = {"x": 0, "y": 1, "z": 2}
    ref = {}                  # tag_id -> (R_ref, t_ref)  rest pose
    prev_R = {}               # tag_id -> last rotation (for flip disambiguation)
    history = []              # (t, swing angle) of the primary tag for the chart
    proc_ms = []              # per-frame processing time, for the status line
    t0 = None
    frame_no = 0
    last_corners, prev_corners, last_full = {}, {}, 0
    tag_size_px, last_fullres = None, -10**9   # smallest tag seen (px) for search scale
    fps_t, fps_n, fps = time.monotonic(), 0, 0.0
    med = 0.0

    print("Tracking", args.dict, f"tags, size {args.tag_size} mm.")
    print("z = zero (set rest pose: pendulum still, tunnel off), "
          "c = clear chart, q = quit." + ("  SPACE = pause." if args.input else ""))
    try:
        while True:
            frame, ts = source.read()
            if frame is None:            # end of video file
                break
            p_start = time.perf_counter()
            if rec:
                rec.write(frame, ts)
            if t0 is None:
                t0 = ts
            t = ts - t0
            gray = frame.gray
            tags = None
            if last_corners and frame_no - last_full < full_every:
                # Predict where each tag is now (constant velocity) and search
                # only a small box around it.
                pred = {i: c + (c - prev_corners[i]) if i in prev_corners else c
                        for i, c in last_corners.items()}
                tags = detector.detect_rois(gray, pred)
                if args.ids:
                    tags = [tg for tg in tags if tg[0] in args.ids]
                if not tags:
                    tags = None          # lost everything -> full search now
                # A tag that drops out is picked up again by the periodic
                # full search (every `full_every` frames), not on every frame.
            if tags is None and not last_corners and frame_no % 2:
                tags = []                # lost: search only every 2nd frame
            if tags is None:
                # Full search at half resolution (~6 ms instead of ~22 ms in a
                # cluttered scene, and it finds blurred tags more often), unless
                # the tags seen so far were small. A full-resolution search, for
                # small or distant tags, runs only every `full_every` frames.
                tags = detector.detect(gray, tag_size_px or 200)
                if args.ids:
                    tags = [tg for tg in tags if tg[0] in args.ids]
                if not tags and frame_no - last_fullres >= full_every:
                    tags = detector.detect(gray)
                    last_fullres = frame_no
                    if args.ids:
                        tags = [tg for tg in tags if tg[0] in args.ids]
                last_full = frame_no
            if tags:
                tag_size_px = min(max(np.ptp(c[:, 0]), np.ptp(c[:, 1])) for _, c in tags)
            prev_corners = last_corners
            last_corners = {i: c for i, c in tags}

            # The window is only drawn every Nth frame: drawing it on every
            # frame would make the camera drop frames (tutorial 3.1/3.2).
            show = frame_no % show_every == 0
            if show:
                disp = to_display(frame.bgr(), m["display"])
                sc = disp.shape[1] / gray.shape[1]
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 255
            lines = []

            for tag_id, corners in sorted(tags):
                pose = solve_tag_pose(corners, obj_pts, K, dist, prev_R.get(tag_id))
                if pose is None:
                    continue
                R, tvec, err = pose
                prev_R[tag_id] = R
                if tag_id not in ref or key == ord("z"):
                    ref[tag_id] = (R.copy(), tvec.copy())
                    if key == ord("z"):
                        print(f"tag {tag_id}: rest pose set")
                R0, t0vec = ref[tag_id]
                # rotation since rest, expressed in the tag's own (rest) frame
                rel = cv2.Rodrigues(R0.T @ R)[0].ravel()
                rel_deg = np.degrees(rel)
                if args.axis == "auto":
                    ax = int(np.argmax(np.abs(rel_deg)))
                else:
                    ax = axis_idx[args.axis]
                swing = float(rel_deg[ax])
                d = tvec - t0vec

                if log:
                    log.write(f"{t:.6f},{frame_no},{tag_id},"
                              f"{tvec[0]:.3f},{tvec[1]:.3f},{tvec[2]:.3f},"
                              f"{d[0]:.3f},{d[1]:.3f},{d[2]:.3f},"
                              f"{rel_deg[0]:.4f},{rel_deg[1]:.4f},{rel_deg[2]:.4f},"
                              f"{swing:.4f},{err:.4f}\n")

                if tag_id == min(tid for tid, _ in tags):
                    history.append((t, swing))
                if not show:
                    continue
                # drawing (in display coordinates)
                cv2.polylines(disp, [(corners * sc).astype(np.int32)], True, (0, 255, 0), 2)
                rvec = cv2.Rodrigues(R)[0]
                axes3d = np.float32([[0, 0, 0], [axis_len, 0, 0], [0, axis_len, 0], [0, 0, axis_len]])
                p2d, _ = cv2.projectPoints(axes3d, rvec, tvec, K, dist)
                p2d = (p2d.reshape(-1, 2) * sc).astype(np.int32)
                for end, col in zip(p2d[1:], [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
                    cv2.line(disp, tuple(p2d[0]), tuple(end), col, 2)
                cv2.putText(disp, f"id {tag_id}", tuple(p2d[0] + [8, -8]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                lines.append(f"id {tag_id}: X {tvec[0]:7.1f}  Y {tvec[1]:7.1f}  Z {tvec[2]:7.1f} mm")
                lines.append(f"   swing {swing:+6.2f} deg  (rx {rel_deg[0]:+.1f} ry {rel_deg[1]:+.1f}"
                             f" rz {rel_deg[2]:+.1f})  disp {np.linalg.norm(d):5.1f} mm")

            if history and t - history[0][0] > args.chart_seconds:
                history = [h for h in history if t - h[0] <= args.chart_seconds]
            proc_ms.append((time.perf_counter() - p_start) * 1000)
            fps_n += 1
            if time.monotonic() - fps_t >= 1.0:
                fps = fps_n / (time.monotonic() - fps_t)
                med = float(np.median(proc_ms)) if proc_ms else 0.0
                fps_t, fps_n, proc_ms = time.monotonic(), 0, []
            if show:
                avg = (frame_no + 1) / t if t > 0 else 0.0
                head = [f"t {t:7.2f} s  {fps:5.1f} fps (avg {avg:5.1f})  skipped {source.skipped}  "
                        f"tags: {len(tags)}" + ("  LOG" if log else "") + ("  REC" if rec else ""),
                        f"processing {med if fps else 0:4.1f} ms/frame"
                        + (f"  rec dropped {rec.dropped}" if rec and rec.dropped else "")]
                put_text(disp, head + (lines or ["no tag"]),
                         (0, 255, 0) if lines else (0, 0, 255))
                ch = disp.shape[0] // 4
                draw_strip_chart(disp, history, disp.shape[0] - ch, ch, args.chart_span,
                                 "swing angle (lowest tag id)", args.chart_seconds)
                cv2.imshow("Tag tracking", disp)

            if key == ord("c"):
                history.clear()
            if key == ord(" ") and not source.live:
                cv2.waitKey(0)           # pause playback until any key
            if key == ord("q"):
                break
            frame_no += 1
    except KeyboardInterrupt:
        pass
    finally:
        if t0 is not None and frame_no > 1:
            print(f"{frame_no} frames in {t:.1f} s ({frame_no / max(t, 1e-9):.1f} fps), "
                  f"skipped {source.skipped}")
        if rec:
            rec.close()
        source.close()
        cv2.destroyAllWindows()
        if log:
            log.close()
            print("saved", args.log)


# --------------------------------------------------------------------------- main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0, help="camera index (0 = CAM/DISP 0)")
    p.add_argument("--width", type=int, default=DEFAULT_SIZE[0])
    p.add_argument("--height", type=int, default=DEFAULT_SIZE[1])
    sub = p.add_subparsers(dest="cmd", required=True)

    def board_args(sp):
        sp.add_argument("--board", choices=["charuco", "chessboard"], default="charuco")
        sp.add_argument("--cols", type=int, default=7,
                        help="charuco: SQUARES across; chessboard: INNER corners across")
        sp.add_argument("--rows", type=int, default=5,
                        help="charuco: SQUARES down; chessboard: INNER corners down")
        sp.add_argument("--square", type=float, default=30.0, help="square size in mm")
        sp.add_argument("--marker", type=float, default=18.0, help="charuco marker size in mm")
        sp.add_argument("--dict", default="DICT_6X6_250", help="charuco ArUco dictionary")
        sp.add_argument("--dir", default=os.path.join(here, "calib_images"))

    def camera_args(sp):
        sp.add_argument("--mode", choices=list(MODES), default="full",
                        help="full = whole sensor 2028x1520 (~45 fps); "
                             "fast = 1332x990 centre crop, 10-bit, 120 fps; "
                             "fast8 = same crop, 8-bit, ~148 fps")
        sp.add_argument("--show-every", type=int,
                        help="draw the window every Nth frame (default: 1 full, 6-7 fast)")
        sp.add_argument("--exposure", type=int, default=2000,
                        help="fixed exposure in us; short = less motion blur (0 = auto)")
        sp.add_argument("--gain", type=float, default=8.0,
                        help="analogue gain with fixed exposure (raise if image is dark)")
        sp.add_argument("--fps", type=float, help="fixed camera frame rate")
        sp.add_argument("--quality", type=int, default=95, help="recording JPEG quality")
        sp.add_argument("--gray", action="store_true",
                        help="record greyscale video: much cheaper, so tracking + recording "
                             "can keep up at 120 fps (tracking only uses the grey image)")

    sp = sub.add_parser("preview")
    sp.add_argument("--mode", choices=list(MODES), default="full")
    sp.add_argument("--exposure", type=int, default=0, help="fixed exposure in us (0 = auto)")
    sp.add_argument("--gain", type=float, default=8.0)
    sp.add_argument("--fps", type=float)
    sp.add_argument("--undistort", action="store_true",
                    help="apply the calibration (show and save the corrected image)")
    sp.add_argument("--calib", default=os.path.join(here, "camera_calibration.yaml"))
    sp.add_argument("--alpha", type=float, default=0.0, help="0 = crop, 1 = keep all pixels")

    sp = sub.add_parser("capture")
    board_args(sp)
    sp.add_argument("--interval", type=float, default=1.5, help="auto-capture min seconds")

    sp = sub.add_parser("calibrate")
    board_args(sp)
    sp.add_argument("--out", default=os.path.join(here, "camera_calibration.yaml"))
    sp.add_argument("--rational", action="store_true",
                    help="8-coefficient distortion model (for strongly distorted lenses)")
    sp.add_argument("--show", action="store_true", help="show an undistorted example")

    sp = sub.add_parser("undistort")
    sp.add_argument("--calib", default=os.path.join(here, "camera_calibration.yaml"))
    sp.add_argument("--alpha", type=float, default=0.0, help="0 = crop, 1 = keep all pixels")

    sp = sub.add_parser("record", help="record video (with frame timestamps) for later")
    camera_args(sp)
    sp.add_argument("--dir", default=os.path.join(here, "videos"))
    sp.add_argument("--start", action="store_true", help="start recording immediately")

    sp = sub.add_parser("track", help="track AprilTags and measure pendulum swing")
    sp.add_argument("--calib", default=os.path.join(here, "camera_calibration.yaml"))
    sp.add_argument("--dict", default="DICT_APRILTAG_36h11", help="tag family")
    sp.add_argument("--tag-size", type=float, default=28.5,
                    help="black square edge length in mm")
    sp.add_argument("--ids", type=int, nargs="*", help="only track these tag ids")
    sp.add_argument("--axis", choices=["auto", "x", "y", "z"], default="auto",
                    help="tag axis the pendulum swings about (auto = largest rotation)")
    sp.add_argument("--log", help="write per-frame poses to this CSV file")
    camera_args(sp)
    sp.add_argument("--input", help="track a recorded video instead of the live camera")
    sp.add_argument("--record", nargs="?", const="",
                    help="also save the raw video (optional path; default videos/track_*.avi)")
    sp.add_argument("--chart-seconds", type=float, default=5.0, help="seconds shown in chart")
    sp.add_argument("--chart-span", type=float, default=30.0, help="chart +/- range in deg")

    args = p.parse_args()
    args.size = (args.width, args.height)
    {"preview": cmd_preview, "capture": cmd_capture, "calibrate": cmd_calibrate,
     "undistort": cmd_undistort, "record": cmd_record, "track": cmd_track}[args.cmd](args)


if __name__ == "__main__":
    main()
