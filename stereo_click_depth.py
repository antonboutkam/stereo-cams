#!/usr/bin/env python3

import cv2
import numpy as np

# Camera configuration
CAM_L = 0
CAM_R = 2
IMG_SIZE = (640, 480)  # (width, height)
FPS=10
CALIB_PATH = "calibration/stereo_calib.npz"

# Stereo matcher parameters
NUM_DISPARITIES = 192  # must be divisible by 16
BLOCK_SIZE = 5
MIN_DISPARITY = 0


def load_calibration():
    calib = np.load(CALIB_PATH)
    mtxL = calib["mtxL"]
    distL = calib["distL"]
    mtxR = calib["mtxR"]
    distR = calib["distR"]
    R = calib["R"]
    T = calib["T"]

    img_size = IMG_SIZE
    if "img_size" in calib:
        arr = np.array(calib["img_size"]).ravel()
        if arr.size >= 2:
            img_size = (int(arr[0]), int(arr[1]))

    return img_size, mtxL, distL, mtxR, distR, R, T


def build_matcher():
    return cv2.StereoSGBM_create(
        minDisparity=MIN_DISPARITY,
        numDisparities=NUM_DISPARITIES,
        blockSize=BLOCK_SIZE,
        P1=8 * 3 * BLOCK_SIZE**2,
        P2=32 * 3 * BLOCK_SIZE**2,
        disp12MaxDiff=1,
        uniquenessRatio=5,
        speckleWindowSize=80,
        speckleRange=32,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


img_size, mtxL, distL, mtxR, distR, R, T = load_calibration()
stereo = build_matcher()

camL = cv2.VideoCapture(CAM_L, cv2.CAP_V4L2)
camR = cv2.VideoCapture(CAM_R, cv2.CAP_V4L2)
for cam in (camL, camR):
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, img_size[0])
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, img_size[1])
    cam.set(cv2.CAP_PROP_FPS, FPS)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
    mtxL, distL, mtxR, distR, img_size, R, T
)
mapLx, mapLy = cv2.initUndistortRectifyMap(
    mtxL, distL, R1, P1, img_size, cv2.CV_32FC1
)
mapRx, mapRy = cv2.initUndistortRectifyMap(
    mtxR, distR, R2, P2, img_size, cv2.CV_32FC1
)

roi_mask = np.zeros((img_size[1], img_size[0]), dtype=bool)
if roi1[2] > 0 and roi1[3] > 0:
    roi_mask[roi1[1] : roi1[1] + roi1[3], roi1[0] : roi1[0] + roi1[2]] = True
if roi2[2] > 0 and roi2[3] > 0:
    mask2 = np.zeros_like(roi_mask)
    mask2[roi2[1] : roi2[1] + roi2[3], roi2[0] : roi2[0] + roi2[2]] = True
    roi_mask = roi_mask & mask2 if roi_mask.any() else mask2
if not roi_mask.any():
    roi_mask[:, :] = True

depth_map = None
valid_mask = None
last_point = None
last_depth = None


def on_click(event, x, y, flags, param):
    global last_point, last_depth
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if depth_map is None or valid_mask is None:
        print("Depth not ready yet")
        return
    if not (0 <= x < depth_map.shape[1] and 0 <= y < depth_map.shape[0]):
        return
    if not valid_mask[y, x]:
        print(f"Depth at ({x},{y}) invalid")
        return
    d = float(depth_map[y, x])
    if not np.isfinite(d) or d <= 0:
        print(f"Depth at ({x},{y}) invalid value")
        return
    last_point = (x, y)
    last_depth = d
    print(f"Depth at ({x},{y}): {d:.2f} m")


cv2.namedWindow("combined")
cv2.setMouseCallback("combined", on_click)
print("Click anywhere on the combined image to read depth. Press q to quit.")

while True:
    okL, frameL = camL.read()
    okR, frameR = camR.read()
    if not okL:
        print("No frames from left camera")
        continue

    if not okR:
        print("No frames from right camera")
        continue

    rectL = cv2.remap(frameL, mapLx, mapLy, cv2.INTER_LINEAR)
    rectR = cv2.remap(frameR, mapRx, mapRy, cv2.INTER_LINEAR)
    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

    disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
    valid_mask = (disparity > 0.5) & np.isfinite(disparity) & roi_mask
    disparity_masked = np.where(valid_mask, disparity, 0)
    points_3d = cv2.reprojectImageTo3D(disparity_masked, Q)
    points_3d[~valid_mask] = np.nan
    depth_map = np.abs(points_3d[:, :, 2])

    combined = rectL.copy()
    combined[~roi_mask] = 0

    if last_point is not None and last_depth is not None:
        cv2.circle(combined, last_point, 5, (0, 255, 255), 2)
        cv2.putText(
            combined,
            f"{last_depth:.2f} m",
            (last_point[0] + 8, last_point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

    cv2.putText(
        combined,
        "Click to measure depth | q to quit",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    cv2.imshow("combined", combined)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camL.release()
camR.release()
cv2.destroyAllWindows()
