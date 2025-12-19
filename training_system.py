#!/usr/bin/env python3

import json
import time
from pathlib import Path

import cv2
import numpy as np

# Camera configuration
CAM_L = 0
CAM_R = 2
IMG_SIZE = (640, 480)  # (width, height)
FPS = 10
CALIB_PATH = "calibration/stereo_calib.npz"

# Stereo matcher parameters
NUM_DISPARITIES = 192  # must be divisible by 16
BLOCK_SIZE = 5
MIN_DISPARITY = 0

# Training data parameters
TRAINING_DIR = Path("training_data")
COUNTDOWN_SECONDS = 5
CLOSE_RADIUS_PX = 12
POINT_COLORS = [
    (0, 255, 0),  # green
    (255, 0, 0),  # blue
    (0, 0, 255),  # red
    (255, 0, 255),  # purple
]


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
TRAINING_DIR.mkdir(exist_ok=True)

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
annotation_state = None
countdown_until = None
next_capture_ready = True
capture_index = 1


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


def on_annotation_click(event, x, y, flags, param):
    global annotation_state
    if annotation_state is None or event != cv2.EVENT_LBUTTONDOWN:
        return
    state = annotation_state
    if state["done"]:
        return

    pts = state["points"]
    if len(pts) >= 3:
        first_pt = pts[0]
        dx = x - first_pt[0]
        dy = y - first_pt[1]
        if dx * dx + dy * dy <= CLOSE_RADIUS_PX**2:
            pts.append(first_pt)
            state["closed_with_first"] = True
            state["done"] = True
            return

    if len(pts) >= 4:
        return

    pts.append((x, y))
    if len(pts) == 4:
        state["done"] = True


def build_annotation_overlay(state):
    overlay = state["image"].copy()
    pts = state["points"]
    for idx, pt in enumerate(pts):
        color = POINT_COLORS[min(idx, len(POINT_COLORS) - 1)]
        cv2.circle(overlay, pt, 6, color, 2)
    for i in range(1, len(pts)):
        cv2.line(overlay, pts[i - 1], pts[i], (0, 255, 255), 2)

    text = (
        "Saved!"
        if state["done"]
        else "Click up to 4 corners; click first again after 3 to close"
    )
    cv2.putText(
        overlay,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )
    return overlay


def draw_annotation_overlay():
    if annotation_state is None:
        return
    overlay = build_annotation_overlay(annotation_state)
    cv2.imshow("annotation", overlay)


def start_annotation(image_path: Path):
    global annotation_state
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Failed to load saved image {image_path}")
        return
    annotation_state = {
        "image": img,
        "filename": image_path,
        "points": [],
        "done": False,
        "closed_with_first": False,
        "saved": False,
    }
    cv2.namedWindow("annotation")
    cv2.setMouseCallback("annotation", on_annotation_click)
    draw_annotation_overlay()


def save_annotation():
    if annotation_state is None:
        return None
    pts = annotation_state["points"]
    if annotation_state["closed_with_first"] and len(pts) > 0:
        pts_to_store = pts[:-1]
    else:
        pts_to_store = pts
    overlay = build_annotation_overlay(annotation_state)
    data = {
        "image": annotation_state["filename"].name,
        "points": [{"x": int(p[0]), "y": int(p[1])} for p in pts_to_store],
        "closed_with_first_point": annotation_state["closed_with_first"],
        "timestamp": time.time(),
    }
    json_path = annotation_state["filename"].with_suffix(".json")
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    annotated_path = annotation_state["filename"].with_name(
        annotation_state["filename"].stem + "_annotated.png"
    )
    cv2.imwrite(str(annotated_path), overlay)
    print(f"Saved annotated image to {annotated_path}")
    annotation_state["saved"] = True
    return json_path


def save_training_frame(image_to_save: np.ndarray):
    global capture_index
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = TRAINING_DIR / f"capture_{timestamp}_{capture_index:04d}.png"
    capture_index += 1
    cv2.imwrite(str(filename), image_to_save)
    print(f"Saved image to {filename}")
    return filename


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
    display_frame = combined.copy()

    if last_point is not None and last_depth is not None:
        cv2.circle(display_frame, last_point, 5, (0, 255, 255), 2)
        cv2.putText(
            display_frame,
            f"{last_depth:.2f} m",
            (last_point[0] + 8, last_point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

    if annotation_state is None and countdown_until is None and next_capture_ready:
        saved_path = save_training_frame(combined)
        start_annotation(saved_path)
        next_capture_ready = annotation_state is not None
        if not next_capture_ready:
            print("Annotation did not start; will retry capture.")

    if annotation_state is not None:
        draw_annotation_overlay()
        if annotation_state["done"] and not annotation_state["saved"]:
            saved_json = save_annotation()
            if saved_json:
                print(f"Saved annotation to {saved_json}")
            cv2.destroyWindow("annotation")
            annotation_state = None
            countdown_until = time.time() + COUNTDOWN_SECONDS

    if countdown_until is not None:
        remaining = countdown_until - time.time()
        if remaining <= 0:
            countdown_until = None
            next_capture_ready = True
        else:
            countdown_text = f"Next capture in {int(np.ceil(remaining))}s"
            cv2.putText(
                display_frame,
                countdown_text,
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

    cv2.putText(
        display_frame,
        "Click to measure depth | q to quit",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    cv2.imshow("combined", display_frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

camL.release()
camR.release()
cv2.destroyAllWindows()
