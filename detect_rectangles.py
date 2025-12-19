#!/usr/bin/env python3

import argparse
import json
import os
import math
import time
from dataclasses import dataclass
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

# Detection parameters
MIN_RECT_AREA = 0.01   # fraction of image area
MAX_RECT_AREA = 0.3    # fraction of image area
APPROX_EPS_FRAC = 0.03
NEIGHBOR_RADIUS = 6
RECT_SOLIDITY_MIN = 0.6
RECT_ASPECT_RATIO_RANGE = (0.25, 4.5)
BORDER_MARGIN_PX = 3
ADAPTIVE_BLOCK_SIZE = 21
ADAPTIVE_C = 5
POINT_COLORS = [
    (0, 255, 0),    # green
    (255, 0, 0),    # blue
    (0, 0, 255),    # red
    (255, 0, 255),  # purple
]
REAL_DATA_DIR = Path("real_data")
PROJECTION_VIDEO_PATH = "hyper-tunnel.mp4"


@dataclass
class Corner3D:
    pixel: tuple[int, int]
    point: np.ndarray
    predicted: bool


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


def order_points_clockwise(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]  # top-left
    ordered[2] = pts[np.argmax(s)]  # bottom-right
    ordered[1] = pts[np.argmin(diff)]  # top-right
    ordered[3] = pts[np.argmax(diff)]  # bottom-left
    return ordered


def find_rectangle(image: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)
    _, th_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY_INV)
    high_thresh_val = max(220.0, min(252.0, float(gray.max()) - 5.0))
    _, bright = cv2.threshold(blur, high_thresh_val, 255, cv2.THRESH_BINARY)
    adap = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, ADAPTIVE_BLOCK_SIZE, ADAPTIVE_C
    )
    adap_inv = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, ADAPTIVE_BLOCK_SIZE, ADAPTIVE_C
    )

    edges = np.maximum.reduce(
        [
            cv2.Canny(blur, 40, 120),
            cv2.Canny(th, 30, 90),
            cv2.Canny(th_inv, 30, 90),
            cv2.Canny(adap, 30, 90),
            cv2.Canny(adap_inv, 30, 90),
        ]
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours = []
    bright_contours, _ = cv2.findContours(bright, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for mask in (edges, th, th_inv, adap, adap_inv, bright):
        cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours.extend(cnts)
    if not contours and not bright_contours:
        return None

    img_area = image.shape[0] * image.shape[1]
    img_h, img_w = image.shape[:2]
    best = None
    best_score = 0.0
    ideal_area_frac = 0.07
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask_buffer = np.zeros((img_h, img_w), dtype=np.uint8)
    center_target = np.array([img_w / 2.0, img_h / 2.0], dtype=np.float32)

    def touches_border(cnt):
        x, y, w, h = cv2.boundingRect(cnt)
        at_border = (
            x <= BORDER_MARGIN_PX
            or y <= BORDER_MARGIN_PX
            or (x + w) >= (img_w - BORDER_MARGIN_PX)
            or (y + h) >= (img_h - BORDER_MARGIN_PX)
        )
        if not at_border:
            return False
        # Only reject border contours that cover a large portion of the image (likely the frame/background).
        return cv2.contourArea(cnt) > 0.4 * img_area

    def max_angle_cos(ordered_pts):
        ordered_pts = ordered_pts.reshape(4, 2)
        def cosine(p0, p1, p2):
            d1 = p0 - p1
            d2 = p2 - p1
            denom = (np.linalg.norm(d1) * np.linalg.norm(d2)) + 1e-6
            return abs(np.dot(d1, d2) / denom)
        cosines = [
            cosine(ordered_pts[i], ordered_pts[(i + 1) % 4], ordered_pts[(i + 2) % 4])
            for i in range(4)
        ]
        return max(cosines)

    # primary: polygon approximation
    for cnt in contours:
        if touches_border(cnt):
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, APPROX_EPS_FRAC * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        area = cv2.contourArea(approx)
        if area < MIN_RECT_AREA * img_area or area > MAX_RECT_AREA * img_area:
            continue
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull) + 1e-6
        solidity = area / hull_area
        if solidity < RECT_SOLIDITY_MIN:
            continue
        rect_pts = approx[:, 0, :]
        ordered = order_points_clockwise(rect_pts)
        if max_angle_cos(ordered) > 0.35:
            continue
        (tl, tr, br, bl) = ordered
        width_top = np.linalg.norm(tr - tl)
        width_bottom = np.linalg.norm(br - bl)
        height_left = np.linalg.norm(bl - tl)
        height_right = np.linalg.norm(br - tr)
        mean_w = (width_top + width_bottom) / 2.0
        mean_h = (height_left + height_right) / 2.0
        if mean_h == 0 or mean_w == 0:
            continue
        aspect = mean_w / mean_h
        if not (RECT_ASPECT_RATIO_RANGE[0] <= aspect <= RECT_ASPECT_RATIO_RANGE[1]):
            continue
        area_frac = area / img_area
        closeness = math.exp(-abs(area_frac - ideal_area_frac) / max(ideal_area_frac, 1e-6))
        aspect_score = math.exp(-abs(math.log(aspect)))
        center = ordered.mean(axis=0)
        center_dist = np.linalg.norm(center - center_target) / max(img_w, img_h)
        center_score = math.exp(-(center_dist**2) / 0.05)
        mask_buffer.fill(0)
        cv2.fillPoly(mask_buffer, [np.int32(ordered)], 255)
        ring = cv2.subtract(cv2.dilate(mask_buffer, ring_kernel), mask_buffer)
        inside_mean = cv2.mean(gray, mask=mask_buffer)[0]
        ring_mean = cv2.mean(gray, mask=ring)[0]
        contrast = max(0.0, (inside_mean - ring_mean) / 255.0)
        score = solidity * closeness * aspect_score * center_score * (0.5 + contrast)
        if score > best_score:
            best = ordered
            best_score = score

    # prioritize bright mask candidates
    if bright_contours:
        for cnt in bright_contours:
            if touches_border(cnt):
                continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (w, h), angle = rect
            if w == 0 or h == 0:
                continue
            area = w * h
            if area < MIN_RECT_AREA * img_area or area > MAX_RECT_AREA * img_area:
                continue
            box = cv2.boxPoints(rect)
            box = order_points_clockwise(box)
            aspect = max(w, h) / min(w, h)
            if not (RECT_ASPECT_RATIO_RANGE[0] <= aspect <= RECT_ASPECT_RATIO_RANGE[1]):
                continue
            fill = cv2.contourArea(cnt) / (area + 1e-6)
            area_frac = area / img_area
            closeness = math.exp(-abs(area_frac - ideal_area_frac) / max(ideal_area_frac, 1e-6))
            aspect_score = math.exp(-abs(math.log(aspect)))
            center = box.mean(axis=0)
            center_dist = np.linalg.norm(center - center_target) / max(img_w, img_h)
            center_score = math.exp(-(center_dist**2) / 0.05)
            box_mask = mask_buffer
            box_mask.fill(0)
            cv2.fillPoly(box_mask, [np.int32(box)], 255)
            ring = cv2.subtract(cv2.dilate(box_mask, ring_kernel), box_mask)
            inside_mean = cv2.mean(gray, mask=box_mask)[0]
            ring_mean = cv2.mean(gray, mask=ring)[0]
            contrast = max(0.0, (inside_mean - ring_mean) / 255.0)
            score = fill * closeness * aspect_score * center_score * (0.5 + contrast)
            if score > best_score:
                best = box
                best_score = score * 1.5  # bias toward brightest regions
        if best is not None:
            return best

    # fallback: rotated bounding rectangles
    if best is None:
        for cnt in contours:
            if touches_border(cnt):
                continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (w, h), angle = rect
            if w == 0 or h == 0:
                continue
            box = cv2.boxPoints(rect)
            box = order_points_clockwise(box)
            area = w * h
            if area < MIN_RECT_AREA * img_area or area > MAX_RECT_AREA * img_area:
                continue
            aspect = max(w, h) / min(w, h)
            if not (RECT_ASPECT_RATIO_RANGE[0] <= aspect <= RECT_ASPECT_RATIO_RANGE[1]):
                continue
            fill = cv2.contourArea(cnt) / (area + 1e-6)
            if fill < 0.05:
                continue
            area_frac = area / img_area
            closeness = math.exp(-abs(area_frac - ideal_area_frac) / max(ideal_area_frac, 1e-6))
            aspect_score = math.exp(-abs(math.log(aspect)))
            center = box.mean(axis=0)
            center_dist = np.linalg.norm(center - center_target) / max(img_w, img_h)
            center_score = math.exp(-(center_dist**2) / 0.05)
            box_mask = mask_buffer
            box_mask.fill(0)
            cv2.fillPoly(box_mask, [np.int32(box)], 255)
            ring = cv2.subtract(cv2.dilate(box_mask, ring_kernel), box_mask)
            inside_mean = cv2.mean(gray, mask=box_mask)[0]
            ring_mean = cv2.mean(gray, mask=ring)[0]
            contrast = max(0.0, (inside_mean - ring_mean) / 255.0)
            score = fill * closeness * aspect_score * center_score * (0.5 + contrast)
            if score > best_score:
                best = box
                best_score = score

    if best is None:
        return None
    return best


def median_depth_from_mask(points_3d: np.ndarray, valid_mask: np.ndarray, mask: np.ndarray, max_depth_m: float):
    z = np.abs(points_3d[:, :, 2])
    mask_ok = valid_mask & np.isfinite(z) & (z <= max_depth_m) & mask
    if not np.any(mask_ok):
        return None
    return float(np.median(z[mask_ok]))


def sample_corner(point_px, points_3d, valid_mask, max_depth_m, region_mask=None):
    orig_x, orig_y = point_px
    x = int(round(orig_x))
    y = int(round(orig_y))
    h, w = valid_mask.shape
    predicted = False
    z_map = np.abs(points_3d[:, :, 2])

    def clip(val, low, high):
        return max(low, min(high, val))

    y = clip(y, 0, h - 1)
    x = clip(x, 0, w - 1)

    y0 = clip(y - NEIGHBOR_RADIUS, 0, h - 1)
    y1 = clip(y + NEIGHBOR_RADIUS + 1, 0, h)
    x0 = clip(x - NEIGHBOR_RADIUS, 0, w - 1)
    x1 = clip(x + NEIGHBOR_RADIUS + 1, 0, w)

    local_valid = valid_mask[y0:y1, x0:x1]
    local_z = z_map[y0:y1, x0:x1]
    local_mask = local_valid & np.isfinite(local_z) & (local_z <= max_depth_m)

    def base_point():
        pt = points_3d[y, x].copy()
        if not np.isfinite(pt).all():
            pt = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        return pt

    if valid_mask[y, x] and np.isfinite(z_map[y, x]) and z_map[y, x] <= max_depth_m:
        pt3d = base_point()
        pt3d[2] = abs(pt3d[2])
        return Corner3D((x, y), pt3d, predicted)

    if np.any(local_mask):
        z_med = float(np.median(local_z[local_mask]))
        predicted = True
        pt3d = base_point()
        pt3d[2] = z_med
        return Corner3D((x, y), pt3d, predicted)

    if region_mask is not None:
        region_z = median_depth_from_mask(points_3d, valid_mask, region_mask, max_depth_m)
        if region_z is not None:
            predicted = True
            pt3d = base_point()
            pt3d[2] = region_z
            return Corner3D((x, y), pt3d, predicted)

    predicted = True
    pt3d = base_point()
    pt3d[2] = max_depth_m
    return Corner3D((x, y), pt3d, predicted)


def annotate(image, rect_pts, corners, max_depth_m):
    annotated = image.copy()
    if rect_pts is not None:
        cv2.polylines(
            annotated, [np.int32(rect_pts)], True, (0, 255, 255), 2, cv2.LINE_AA
        )
    def fmt_val(v):
        return "--" if (v is None or not np.isfinite(v)) else f"{v:.2f}"
    for idx, corner in enumerate(corners):
        color = POINT_COLORS[min(idx, len(POINT_COLORS) - 1)]
        cv2.circle(annotated, corner.pixel, 6, color, 2)
        xw, yw, zw = corner.point
        label = f"P{idx+1}: {fmt_val(xw)},{fmt_val(yw)},{fmt_val(zw)}m"
        if corner.predicted:
            label += " *"
        cv2.putText(
            annotated,
            label,
            (corner.pixel[0] + 5, corner.pixel[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )
    cv2.putText(
        annotated,
        f"Max depth: {max_depth_m:.1f}m (* = predicted beyond valid)",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )
    return annotated


def warp_video_onto_rect(
    frame: np.ndarray | None, target_shape: tuple[int, int], rect_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    h, w = target_shape
    if frame is None:
        empty = np.zeros((h, w, 3), dtype=np.uint8)
        return empty, np.zeros((h, w), dtype=np.uint8)
    src_h, src_w = frame.shape[:2]
    src = np.float32([[0, 0], [src_w - 1, 0], [src_w - 1, src_h - 1], [0, src_h - 1]])
    dst = np.float32(rect_pts)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(frame, M, (w, h))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.int32(dst)], 255)
    return warped, mask


def build_json_data(image_name, rect_pts, corners, simple=False):
    entries = []
    if simple:
        if rect_pts is not None:
            for p in rect_pts:
                entries.append({"x": int(p[0]), "y": int(p[1])})
        return {
            "image": image_name,
            "points": entries,
            "closed_with_first_point": False,
            "timestamp": time.time(),
        }

    if corners:
        for corner in corners:
            x_px, y_px = corner.pixel
            xw, yw, zw = [float(v) if np.isfinite(v) else None for v in corner.point]
            entries.append(
                {
                    "x": int(x_px),
                    "y": int(y_px),
                    "x_m": xw,
                    "y_m": yw,
                    "z_m": zw,
                    "predicted": bool(corner.predicted),
                }
            )
    elif rect_pts is not None:
        for p in rect_pts:
            entries.append(
                {
                    "x": int(p[0]),
                    "y": int(p[1]),
                    "x_m": None,
                    "y_m": None,
                    "z_m": None,
                    "predicted": True,
                }
            )
    return {
        "image": image_name,
        "points": entries,
        "closed_with_first_point": False,
        "timestamp": time.time(),
    }


def main():
    parser = argparse.ArgumentParser(description="Auto-detect rectangles and annotate corner 3D positions.")
    parser.add_argument(
        "--max-depth",
        type=float,
        default=5.0,
        help="Distance in meters treated as infinity; values beyond are predicted/clamped.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save original and annotated frames with detections into real_data.",
    )
    parser.add_argument(
        "--images",
        type=str,
        help="Optional: run offline on images in this directory instead of live cameras.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV windows (useful in headless runs).",
    )
    args = parser.parse_args()
    max_depth_m = max(args.max_depth, 0.5)
    REAL_DATA_DIR.mkdir(exist_ok=True)
    show_windows = (not args.no_display) and bool(os.environ.get("DISPLAY"))
    if args.images:
        detection_count = 0
        img_dir = Path(args.images)
        image_files = sorted(
            [
                p
                for p in img_dir.iterdir()
                if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and "_annotated" not in p.stem
            ]
        )
        print(f"Offline mode: {len(image_files)} images in {img_dir}")
        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"Skip unreadable {img_path}")
                continue

            rect_pts = find_rectangle(img)
            detected = rect_pts is not None
            corners = []
            # No depth in offline mode; only 2D points are stored.
            if rect_pts is not None:
                detection_count += 1
            annotated = annotate(img, rect_pts, corners, max_depth_m)

            gt_path = img_path.with_suffix(".json")
            if gt_path.exists():
                try:
                    gt = json.loads(gt_path.read_text())
                    gt_raw = np.array([[p["x"], p["y"]] for p in gt.get("points", [])], dtype=np.float32)
                    if len(gt_raw) >= 4:
                        gt_pts = order_points_clockwise(gt_raw[:4])
                        cv2.polylines(
                            annotated, [np.int32(gt_pts)], True, (255, 0, 255), 1, cv2.LINE_AA
                        )
                    else:
                        gt_pts = None
                    if rect_pts is not None and gt_pts is not None and len(gt_pts) == 4:
                        dists = np.linalg.norm(rect_pts - gt_pts, axis=1)
                        print(f"{img_path.name}: mean pixel error {dists.mean():.2f}")
                except Exception as e:
                    print(f"Failed reading gt for {gt_path}: {e}")

            cv2.putText(
                annotated,
                f"Offline detections: {detection_count}",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            if args.save:
                ann_path = img_path.with_name(f"{img_path.stem}_annotated.png")
                cv2.imwrite(str(ann_path), annotated)
                json_path = img_path.with_suffix(".json")
                data = build_json_data(img_path.name, rect_pts, corners, simple=True)
                json_path.write_text(json.dumps(data, indent=2))

            if show_windows:
                cv2.imshow("annotated", annotated)
                key = cv2.waitKey(200) & 0xFF
                if key == ord("q"):
                    break
        if show_windows:
            cv2.destroyAllWindows()
        print(f"Offline detections: {detection_count} / {len(image_files)} images")
        return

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

    print("Press q to quit.")
    detection_count = 0
    proj_cap = cv2.VideoCapture(PROJECTION_VIDEO_PATH)
    proj_ok, proj_frame = proj_cap.read()
    last_proj_frame = proj_frame if proj_ok else None
    while True:
        okL, frameL = camL.read()
        okR, frameR = camR.read()
        if not okL or not okR:
            print("No frames from camera(s)")
            continue
        if proj_cap.isOpened():
            ok_vid, vid_frame = proj_cap.read()
            if not ok_vid:
                proj_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok_vid, vid_frame = proj_cap.read()
            if ok_vid:
                last_proj_frame = vid_frame

        rectL = cv2.remap(frameL, mapLx, mapLy, cv2.INTER_LINEAR)
        rectR = cv2.remap(frameR, mapRx, mapRy, cv2.INTER_LINEAR)

        grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

        disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
        valid_mask = (disparity > 0.5) & np.isfinite(disparity) & roi_mask
        disparity_masked = np.where(valid_mask, disparity, 0)
        points_3d = cv2.reprojectImageTo3D(disparity_masked, Q)
        points_3d[~valid_mask] = np.nan

        rect_pts = find_rectangle(rectL)
        region_mask = None
        corners = []
        detected = rect_pts is not None

        if rect_pts is not None:
            region_mask_draw = np.zeros_like(valid_mask, dtype=np.uint8)
            cv2.fillPoly(region_mask_draw, [np.int32(rect_pts)], 1)
            region_mask = region_mask_draw.astype(bool)
            region_pixels = int(region_mask.sum())
            valid_pixels = int((region_mask & valid_mask).sum())
            depth_ratio = valid_pixels / region_pixels if region_pixels else 0.0
            if depth_ratio < 0.1:
                rect_pts = None
                region_mask = None
                detected = False
            else:
                for pt in rect_pts:
                    corner = sample_corner(tuple(int(v) for v in pt), points_3d, valid_mask, max_depth_m, region_mask)
                    corners.append(corner)
                detection_count += 1

        annotated = annotate(rectL, rect_pts, corners, max_depth_m)
        cv2.putText(
            annotated,
            f"Detections: {detection_count}",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        if detected and args.save:
            ts = time.strftime("%Y%m%d_%H%M%S")
            base_root = f"real_{ts}_{detection_count:04d}"
            src_path = REAL_DATA_DIR / f"{base_root}_source.png"
            ann_path = REAL_DATA_DIR / f"{base_root}_annotated.png"
            cv2.imwrite(str(src_path), rectL)
            cv2.imwrite(str(ann_path), annotated)
            json_path = REAL_DATA_DIR / f"{base_root}.json"
            data = build_json_data(src_path.name, rect_pts, corners)
            json_path.write_text(json.dumps(data, indent=2))

        cv2.imshow("original", rectL)
        cv2.imshow("annotated", annotated)
        projection_view = rectL.copy()
        if rect_pts is not None and last_proj_frame is not None:
            warped, mask = warp_video_onto_rect(
                last_proj_frame, (rectL.shape[0], rectL.shape[1]), rect_pts
            )
            projection_view[mask == 255] = warped[mask == 255]
        cv2.imshow("projection", projection_view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    camL.release()
    camR.release()
    if proj_cap.isOpened():
        proj_cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
