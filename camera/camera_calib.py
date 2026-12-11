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
import os
import sys
import time

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("OpenCV missing:  sudo apt install python3-opencv")

# IMX477 full-FOV sensor modes: 4056x3040 (~10 fps) or 2x2 binned 2028x1520 (~40 fps).
DEFAULT_SIZE = (2028, 1520)
DISPLAY_WIDTH = 1280           # preview windows are scaled to this width
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


# --------------------------------------------------------------------------- camera
def open_camera(size, camera_num=0):
    """Start Picamera2 on the given port, returning BGR frames of `size`."""
    from picamera2 import Picamera2

    cam = Picamera2(camera_num)
    # Request a raw mode with the full sensor FOV so the image is not cropped
    # (cropped modes would invalidate a calibration taken in another mode).
    raw_size = (4056, 3040) if size[0] > 2028 else (2028, 1520)
    config = cam.create_video_configuration(
        main={"size": tuple(size), "format": "RGB888"},  # RGB888 == BGR in memory
        raw={"size": raw_size},
        buffer_count=4,
    )
    cam.configure(config)
    cam.start()
    time.sleep(1.0)  # let AE/AWB settle
    return cam


def grab(cam):
    return cam.capture_array("main")


def to_display(img):
    scale = DISPLAY_WIDTH / img.shape[1]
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
def cmd_preview(args):
    cam = open_camera(args.size, args.camera)
    print("Preview running. 's' = save snapshot, 'q' = quit.")
    try:
        while True:
            frame = grab(cam)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            disp = to_display(frame)
            put_text(disp, [f"{frame.shape[1]}x{frame.shape[0]}",
                            f"sharpness (centre): {sharpness(gray):8.1f}"])
            cv2.imshow("HQ camera preview", disp)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                name = time.strftime("snapshot_%Y%m%d_%H%M%S.png")
                cv2.imwrite(name, frame)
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


def cmd_undistort(args):
    K, dist, size = load_calibration(args.calib)
    if tuple(args.size) != size:
        print(f"Note: using calibrated resolution {size} instead of {tuple(args.size)}.")
    # alpha=0 crops to valid pixels only; alpha=1 keeps every source pixel.
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, args.alpha, size)
    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, newK, size, cv2.CV_16SC2)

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

    sub.add_parser("preview")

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

    args = p.parse_args()
    args.size = (args.width, args.height)
    {"preview": cmd_preview, "capture": cmd_capture,
     "calibrate": cmd_calibrate, "undistort": cmd_undistort}[args.cmd](args)


if __name__ == "__main__":
    main()
