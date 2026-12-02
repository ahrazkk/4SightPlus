"""Camera calibration with an OpenCV checkerboard -> config/camera.yaml.

Print a checkerboard (e.g. 9x6 inner corners, 25 mm squares), hold it in front of
the camera at different angles and distances, press SPACE to capture views (aim
for 15-20), then ENTER to solve. The reprojection error tells you how well it fit:
under about 0.5 px is good.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from foursight.perception.geometry import CameraIntrinsics


def calibrate_interactive(
    out: Path, index: int = 0, cols: int = 9, rows: int = 6, square_mm: float = 25.0
) -> CameraIntrinsics | None:
    import cv2

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    obj_pts: list[np.ndarray] = []
    img_pts: list[np.ndarray] = []
    size: tuple[int, int] | None = None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            size = (gray.shape[1], gray.shape[0])
            found, corners = cv2.findChessboardCorners(gray, (cols, rows))
            view = img.copy()
            if found:
                cv2.drawChessboardCorners(view, (cols, rows), corners, found)
            cv2.putText(
                view,
                f"views: {len(obj_pts)}  SPACE=capture ENTER=solve q=quit",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.imshow("calibrate", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and found:
                refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
                obj_pts.append(objp)
                img_pts.append(refined)
            elif key in (13, 10) and len(obj_pts) >= 8:
                break
            elif key == ord("q"):
                return None
    finally:
        cap.release()
        cv2.destroyAllWindows()
    assert size is not None
    rms, k, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    intr = CameraIntrinsics(
        width=size[0],
        height=size[1],
        fx=float(k[0, 0]),
        fy=float(k[1, 1]),
        cx=float(k[0, 2]),
        cy=float(k[1, 2]),
        dist=tuple(float(d) for d in dist.ravel()),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    intr.save(out)
    print(f"RMS reprojection error: {rms:.3f} px [measured]")
    print(
        f"fx={intr.fx:.1f} fy={intr.fy:.1f} cx={intr.cx:.1f} cy={intr.cy:.1f} "
        f"-> HFOV {intr.hfov_deg:.1f} deg, VFOV {intr.vfov_deg:.1f} deg"
    )
    return intr
