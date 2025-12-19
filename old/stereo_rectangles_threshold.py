import cv2
import numpy as np

# Camera configuration
CAM_L = 3
CAM_R = 0
IMG_SIZE = (640, 480)
FPS=10
CALIB_PATH = "calibration/stereo_calib.npz"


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


def init_cameras(size):
    camL = cv2.VideoCapture(CAM_L, cv2.CAP_V4L2)
    camR = cv2.VideoCapture(CAM_R, cv2.CAP_V4L2)
    for cam in (camL, camR):
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        cam.set(cv2.CAP_PROP_FPS, FPS)
        cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camL, camR


img_size, mtxL, distL, mtxR, distR, R, T = load_calibration()
camL, camR = init_cameras(img_size)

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


def nothing(_):
    pass


WINDOW = "rect_threshold"
cv2.namedWindow(WINDOW)
cv2.createTrackbar("blur_kernel", WINDOW, 5, 15, nothing)  # odd enforced
cv2.createTrackbar("block_size", WINDOW, 15, 51, nothing)  # odd enforced
cv2.createTrackbar("c_offset", WINDOW, 5, 30, nothing)  # maps to -15..15
cv2.createTrackbar("min_area_pct", WINDOW, 1, 20, nothing)
cv2.createTrackbar("close_iter", WINDOW, 1, 5, nothing)
print("Adaptive threshold rectangle detector running. Press q to quit.")

while True:
    okL, frameL = camL.read()
    okR, frameR = camR.read()
    if not okL or not okR:
        print("No frames from camera")
        continue

    rectL = cv2.remap(frameL, mapLx, mapLy, cv2.INTER_LINEAR)
    rectR = cv2.remap(frameR, mapRx, mapRy, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)

    k_blur = max(3, cv2.getTrackbarPos("blur_kernel", WINDOW))
    if k_blur % 2 == 0:
        k_blur += 1
    block = max(3, cv2.getTrackbarPos("block_size", WINDOW))
    if block % 2 == 0:
        block += 1
    c_offset = cv2.getTrackbarPos("c_offset", WINDOW) - 15
    min_area_pct = max(1, cv2.getTrackbarPos("min_area_pct", WINDOW))
    close_iter = max(0, cv2.getTrackbarPos("close_iter", WINDOW))

    blurred = cv2.medianBlur(gray, k_blur)
    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        c_offset,
    )
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    thresh = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlayL = rectL.copy()
    overlayR = rectR.copy()
    min_area = (min_area_pct / 100.0) * gray.shape[0] * gray.shape[1]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        pts = approx.reshape(-1, 2)
        cv2.polylines(overlayL, [pts], True, (255, 0, 0), 2)
        cv2.polylines(overlayR, [pts], True, (255, 0, 0), 2)
        for (cx, cy) in pts:
            cv2.circle(overlayL, (int(cx), int(cy)), 4, (0, 255, 255), -1)
            cv2.circle(overlayR, (int(cx), int(cy)), 4, (0, 255, 255), -1)

    combined = np.hstack((overlayL, overlayR))
    cv2.putText(
        combined,
        "Adaptive threshold; tweak sliders | q to quit",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
    cv2.imshow(WINDOW, combined)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camL.release()
camR.release()
cv2.destroyAllWindows()
