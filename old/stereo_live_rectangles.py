import cv2
import numpy as np

# Camera indexes
CAM_L = 0
CAM_R = 2

# Image size to request from cameras
IMG_SIZE = (352, 240)  # (width, height)
FPS=10

# Load stereo calibration
calib = np.load("calibration/stereo_calib.npz")
mtxL = calib["mtxL"]
distL = calib["distL"]
mtxR = calib["mtxR"]
distR = calib["distR"]
R = calib["R"]
T = calib["T"]

# Use calibration size if present
if "img_size" in calib:
    arr = np.array(calib["img_size"]).ravel()
    if arr.size >= 2:
        print(f"Using calibration size {arr[0]}x{arr[1]}, ignore specified resulution")
        IMG_SIZE = (int(arr[0]), int(arr[1]))

print(f"Calibration loaded, using size {IMG_SIZE[0]}x{IMG_SIZE[1]}")

# Open cameras
camL = cv2.VideoCapture(CAM_L, cv2.CAP_V4L2)
camR = cv2.VideoCapture(CAM_R, cv2.CAP_V4L2)
for cam in (camL, camR):
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, IMG_SIZE[0])
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, IMG_SIZE[1])
    cam.set(cv2.CAP_PROP_FPS, FPS)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Rectification maps and ROI overlap
R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
    mtxL, distL, mtxR, distR, IMG_SIZE, R, T
)
mapLx, mapLy = cv2.initUndistortRectifyMap(mtxL, distL, R1, P1, IMG_SIZE, cv2.CV_32FC1)
mapRx, mapRy = cv2.initUndistortRectifyMap(mtxR, distR, R2, P2, IMG_SIZE, cv2.CV_32FC1)

roi_mask = np.zeros((IMG_SIZE[1], IMG_SIZE[0]), dtype=bool)
if roi1[2] > 0 and roi1[3] > 0:
    roi_mask[roi1[1]:roi1[1] + roi1[3], roi1[0]:roi1[0] + roi1[2]] = True
if roi2[2] > 0 and roi2[3] > 0:
    mask2 = np.zeros_like(roi_mask)
    mask2[roi2[1]:roi2[1] + roi2[3], roi2[0]:roi2[0] + roi2[2]] = True
    roi_mask = roi_mask & mask2 if roi_mask.any() else mask2
if not roi_mask.any():
    roi_mask[:, :] = True

print("Rectification ready")

# Stereo matcher (GPU if available)
use_cuda = cv2.cuda.getCudaEnabledDeviceCount() > 0
stereo_gpu = None
if use_cuda:
    try:
        stereo_gpu = cv2.cuda_StereoSGM_create(0, 192)
        print("Using GPU StereoSGM")
    except Exception:
        use_cuda = False
        print("GPU StereoSGM unavailable, falling back to CPU")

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
    print("Using CPU StereoSGBM")

# State for click
last_depth = None
last_point = None
depth_map = None
valid_mask = None


def on_click(event, x, y, flags, param):
    global last_depth, last_point
    if event == cv2.EVENT_LBUTTONDOWN:
        if depth_map is None or valid_mask is None:
            print("Depth map not ready")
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
        last_depth = d
        last_point = (x, y)
        print(f"Depth at ({x},{y}): {d:.2f} m")


cv2.namedWindow("combined")
cv2.setMouseCallback("combined", on_click)


def find_rectangles(gray):
    """Find large rect-like surfaces."""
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
    min_area = 0.01 * gray.shape[0] * gray.shape[1]
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        rects.append(approx.reshape(-1, 2))
    return rects, combined


print("Press q to quit")

while True:
    retL, frameL = camL.read()
    retR, frameR = camR.read()
    if not retL:
        print("No frame on left")
        continue
    if not retR:
        print("No frame on right")
        continue

    if (frameL.shape[1], frameL.shape[0]) != IMG_SIZE:
        frameL = cv2.resize(frameL, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
    if (frameR.shape[1], frameR.shape[0]) != IMG_SIZE:
        frameR = cv2.resize(frameR, IMG_SIZE, interpolation=cv2.INTER_LINEAR)

    rectL = cv2.remap(frameL, mapLx, mapLy, cv2.INTER_LINEAR)
    rectR = cv2.remap(frameR, mapRx, mapRy, cv2.INTER_LINEAR)

    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

    if use_cuda and stereo_gpu is not None:
        gL = cv2.cuda_GpuMat()
        gR = cv2.cuda_GpuMat()
        gL.upload(grayL)
        gR.upload(grayR)
        disp_gpu = stereo_gpu.compute(gL, gR)
        disparity = disp_gpu.download().astype(np.float32) / 16.0
    else:
        disparity = stereo_cpu.compute(grayL, grayR).astype(np.float32) / 16.0

    valid_mask = (disparity > 0.5) & np.isfinite(disparity) & roi_mask
    disparity_masked = np.where(valid_mask, disparity, 0)
    points_3d = cv2.reprojectImageTo3D(disparity_masked, Q)
    points_3d[~valid_mask] = np.nan
    depth_map = np.abs(points_3d[:, :, 2])

    disp_vis = np.clip(disparity_masked, 0, 128)
    disp_vis = cv2.medianBlur((disp_vis / 128.0 * 255).astype(np.uint8), 5)
    disp_vis[~valid_mask] = 0

    combined_img = rectL.copy()
    combined_img[~roi_mask] = 0

    rects, mask_vis = find_rectangles(grayL)

    for rect in rects:
        cv2.polylines(rectL, [rect], True, (0, 255, 0), 2)
        cv2.polylines(rectR, [rect], True, (0, 255, 0), 2)
        cv2.polylines(disp_vis, [rect], True, 200, 2)
        cv2.polylines(combined_img, [rect], True, (0, 255, 0), 2)

        corner_texts = []
        for (cx, cy) in rect:
            cx_i, cy_i = int(cx), int(cy)
            if 0 <= cx_i < IMG_SIZE[0] and 0 <= cy_i < IMG_SIZE[1] and valid_mask[cy_i, cx_i]:
                z = depth_map[cy_i, cx_i]
                corner_texts.append((cx_i, cy_i, z))
                cv2.putText(combined_img, f"{z:.2f}m", (cx_i + 4, cy_i - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            else:
                cv2.putText(combined_img, "n/a", (cx_i + 4, cy_i - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    if last_depth is not None and last_point is not None:
        cv2.circle(combined_img, last_point, 5, (0, 255, 255), 2)
        cv2.putText(combined_img, f"{last_depth:.2f}m",
                    (last_point[0] + 8, last_point[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.circle(disp_vis, last_point, 5, 255, 2)
        cv2.putText(disp_vis, f"{last_depth:.2f}m",
                    (last_point[0] + 8, last_point[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2)

    side_by_side = np.hstack((rectL, rectR))

    cv2.imshow("left_right", side_by_side)
    cv2.imshow("depth", disp_vis)
    cv2.imshow("combined", combined_img)
    cv2.imshow("rect_mask_debug", mask_vis)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camL.release()
camR.release()
cv2.destroyAllWindows()
