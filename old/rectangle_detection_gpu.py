import cv2
import numpy as np

# Camera indexes
CAM_L = 3
CAM_R = 0


def get_calib_size(calib, fallback=(640, 480)):
    """Read image size from calibration file if present."""
    for key in ("img_size", "image_size", "imageSize", "imgSize", "size"):
        if key in calib:
            arr = np.array(calib[key]).ravel()
            if arr.size >= 2:
                return (int(arr[0]), int(arr[1]))
    return fallback


# Load stereo calibration
data = np.load("calibration/stereo_calib.npz")
mtxL = data["mtxL"]
distL = data["distL"]
mtxR = data["mtxR"]
distR = data["distR"]
R = data["R"]
T = data["T"]

img_size = get_calib_size(data, (640, 480))  # (width, height)

print(f"Calibratie geladen, verwacht resolutie {img_size[0]}x{img_size[1]}")

# Open cameras
camL = cv2.VideoCapture(CAM_L, cv2.CAP_V4L2)
camR = cv2.VideoCapture(CAM_R, cv2.CAP_V4L2)
for cam in (camL, camR):
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, img_size[0])
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, img_size[1])
    cam.set(cv2.CAP_PROP_FPS, 30)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Stereo rectify
R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
    mtxL, distL,
    mtxR, distR,
    img_size, R, T
)

mapLx, mapLy = cv2.initUndistortRectifyMap(
    mtxL, distL, R1, P1, img_size, cv2.CV_32FC1
)
mapRx, mapRy = cv2.initUndistortRectifyMap(
    mtxR, distR, R2, P2, img_size, cv2.CV_32FC1
)

roi_mask = np.zeros((img_size[1], img_size[0]), dtype=bool)
if roi1[2] > 0 and roi1[3] > 0:
    roi_mask[roi1[1]:roi1[1] + roi1[3], roi1[0]:roi1[0] + roi1[2]] = True
if roi2[2] > 0 and roi2[3] > 0:
    mask2 = np.zeros_like(roi_mask)
    mask2[roi2[1]:roi2[1] + roi2[3], roi2[0]:roi2[0] + roi2[2]] = True
    roi_mask = roi_mask & mask2 if roi_mask.any() else mask2
if not roi_mask.any():
    roi_mask[:, :] = True  # fallback if rois missing

print("Rectificatie klaar")

# Decide GPU usage
use_cuda = cv2.cuda.getCudaEnabledDeviceCount() > 0
stereo_gpu = None
if use_cuda:
    try:
        stereo_gpu = cv2.cuda_StereoSGM_create(0, 192)
        print("Gebruik GPU StereoSGM")
    except Exception:
        use_cuda = False
        print("GPU StereoSGM niet beschikbaar, val terug op CPU")

if not use_cuda:
    stereo_cpu = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=192,
        blockSize=5,
        P1=8 * 3 * 7**2,
        P2=32 * 3 * 7**2,
        disp12MaxDiff=1,
        uniquenessRatio=5,
        speckleWindowSize=100,
        speckleRange=32,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )
    print("Gebruik CPU StereoSGBM")


def angle_cos(p0, p1, p2):
    d1 = p0 - p1
    d2 = p2 - p1
    denom = np.linalg.norm(d1) * np.linalg.norm(d2)
    if denom < 1e-6:
        return 1.0
    return float(np.dot(d1, d2) / denom)


def find_rectangles(gray: np.ndarray):
    """Detect rectangles robustly for high-contrast targets."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 140)
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15, 5
    )
    combined = cv2.bitwise_or(edges, thresh)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
    combined = cv2.dilate(combined, None, iterations=1)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    min_area = 0.002 * gray.shape[0] * gray.shape[1]  # dynamic threshold
    for c in contours:
        area = cv2.contourArea(c)
        if area < max(400, min_area):
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        pts = approx.reshape(-1, 2).astype(np.float32)
        w, h = cv2.boundingRect(approx)[2:]
        if h == 0 or w == 0:
            continue
        fill_ratio = area / float(w * h)
        if fill_ratio < 0.4:
            continue
        max_cos = max(
            abs(angle_cos(pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]))
            for i in range(4)
        )
        if max_cos > 0.3:  # allow some skew
            continue
        rects.append(approx.reshape(-1, 2))
    return rects, combined


print("Druk op q om te stoppen")

warned_resize = False

def ensure_size(frame, target_size):
    """Resize frame to calibration size if capture resolution differs."""
    global warned_resize
    h, w = frame.shape[:2]
    if (w, h) != target_size:
        if not warned_resize:
            print(f"ℹ️ Frame {w}x{h} geschaald naar {target_size[0]}x{target_size[1]} om calibratie te matchen")
            warned_resize = True
        return cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)
    return frame

while True:
    retL, frameL = camL.read()
    retR = False
    if retL:
        retR, frameR = camR.read()
    if not retL or not retR:
        print("Geen frames")
        continue

    frameL = ensure_size(frameL, img_size)
    frameR = ensure_size(frameR, img_size)

    rectL = cv2.remap(frameL, mapLx, mapLy, cv2.INTER_LINEAR)
    rectR = cv2.remap(frameR, mapRx, mapRy, cv2.INTER_LINEAR)

    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

    if use_cuda and stereo_gpu is not None:
        gL = cv2.cuda_GpuMat()
        gR = cv2.cuda_GpuMat()
        gL.upload(grayL)
        gR.upload(grayR)
        disparity_gpu = stereo_gpu.compute(gL, gR)
        disparity = disparity_gpu.download().astype(np.float32) / 16.0
    else:
        disparity = stereo_cpu.compute(grayL, grayR).astype(np.float32) / 16.0

    # Mask invalid/flat disparities (common on image borders) and outside ROI overlap
    valid_mask = (disparity > 0.5) & np.isfinite(disparity) & roi_mask
    disparity_masked = np.where(valid_mask, disparity, 0)

    points_3d = cv2.reprojectImageTo3D(disparity_masked, Q)
    points_3d[~valid_mask] = np.nan

    disp_vis = np.clip(disparity_masked, 0, 128)
    disp_vis = cv2.medianBlur((disp_vis / 128.0 * 255).astype(np.uint8), 5)
    disp_vis[~valid_mask] = 0  # show invalid as black/gray

    rectL_vis = rectL.copy()
    rects, mask_vis = find_rectangles(grayL)

    for rect in rects:
        cv2.polylines(rectL_vis, [rect], True, (0, 255, 0), 3)
        x, y, w, h = cv2.boundingRect(rect)
        cv2.rectangle(rectL_vis, (x, y), (x + w, y + h), (0, 150, 255), 2)
        cx, cy = np.mean(rect, axis=0).astype(int)
        h_img, w_img = grayL.shape
        if 0 <= cx < w_img and 0 <= cy < h_img:
            point = points_3d[cy, cx]
            if np.isfinite(point).all() and point[2] > 0:
                label = f"X:{point[0]:.2f} Y:{point[1]:.2f} Z:{point[2]:.2f} m"
            else:
                label = "diepte onbekend"
        else:
            label = "buiten beeld"
        cv2.circle(rectL_vis, (cx, cy), 5, (0, 255, 255), -1)
        cv2.putText(
            rectL_vis,
            label,
            (cx + 5, cy - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2
        )

    cv2.imshow("rectangles", rectL_vis)
    cv2.imshow("depth", disp_vis)
    cv2.imshow("rect_mask_debug", mask_vis)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camL.release()
camR.release()
cv2.destroyAllWindows()
