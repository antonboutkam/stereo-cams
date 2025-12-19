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
    roi_mask[:, :] = True

print("Rectificatie klaar")

# Stereo matcher
stereo = cv2.StereoSGBM_create(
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


def find_rectangles(gray: np.ndarray):
    """Detect roughly rectangular contours."""
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, None, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 500:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            rects.append(approx.reshape(-1, 2))
    return rects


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

    disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0

    valid_mask = (disparity > 0.5) & np.isfinite(disparity) & roi_mask
    disparity_masked = np.where(valid_mask, disparity, 0)
    points_3d = cv2.reprojectImageTo3D(disparity_masked, Q)
    points_3d[~valid_mask] = np.nan

    rectL_vis = rectL.copy()
    disp_vis = np.clip(disparity_masked, 0, 128)
    disp_vis = (disp_vis / 128.0 * 255).astype(np.uint8)
    disp_vis[~valid_mask] = 0

    rects = find_rectangles(grayL)

    for rect in rects:
        cv2.polylines(rectL_vis, [rect], True, (0, 255, 0), 2)
        cx, cy = np.mean(rect, axis=0).astype(int)
        h, w = grayL.shape
        if 0 <= cx < w and 0 <= cy < h:
            point = points_3d[cy, cx]
            if np.isfinite(point).all() and point[2] > 0:
                label = f"X:{point[0]:.2f} Y:{point[1]:.2f} Z:{point[2]:.2f} m"
            else:
                label = "diepte onbekend"
        else:
            label = "buiten beeld"

        cv2.putText(
            rectL_vis,
            label,
            (cx + 5, cy - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2
        )
        cv2.circle(rectL_vis, (cx, cy), 4, (0, 255, 255), -1)

    cv2.imshow("rectangles", rectL_vis)
    cv2.imshow("depth", disp_vis)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camL.release()
camR.release()
cv2.destroyAllWindows()
