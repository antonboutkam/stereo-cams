import cv2
import numpy as np

# Camera indexes
CAM_L = 3
CAM_R = 0

# Load stereo calibration
data = np.load("calibration/stereo_calib.npz")
mtxL = data["mtxL"]
distL = data["distL"]
mtxR = data["mtxR"]
distR = data["distR"]
R = data["R"]
T = data["T"]

print("Calibratie geladen")

# Open cameras
camL = cv2.VideoCapture(CAM_L, cv2.CAP_V4L2)
camR = cv2.VideoCapture(CAM_R, cv2.CAP_V4L2)
for cam in (camL, camR):
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cam.set(cv2.CAP_PROP_FPS, 30)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Stereo rectify
img_size = (640, 480)
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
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

print("Rectificatie klaar")

# Decide GPU usage
use_cuda = cv2.cuda.getCudaEnabledDeviceCount() > 0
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
        blockSize=7,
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

depth_map = None
valid_mask = None
last_depth = None
last_point = None


def on_mouse(event, x, y, flags, param):
    global last_depth, last_point
    if event == cv2.EVENT_LBUTTONDOWN:
        if depth_map is None or valid_mask is None:
            print("Depth map nog niet klaar")
            return
        if not valid_mask[y, x]:
            print(f"Afstand op ({x},{y}) onbekend (ongeldige disparity)")
            return
        d = float(depth_map[y, x])
        if not np.isfinite(d) or d <= 0:
            print(f"Afstand op ({x},{y}) onbekend (ongeldige waarde)")
            return
        print(f"Afstand op ({x},{y}): {d:.2f} meter")
        last_depth = d
        last_point = (x, y)


cv2.namedWindow("depth")
cv2.namedWindow("image")
cv2.setMouseCallback("depth", on_mouse)
cv2.setMouseCallback("image", on_mouse)
print("Klik in depth of image venster om afstand te meten")

while True:
    retL, frameL = camL.read()
    retR = False
    if retL:
        retR, frameR = camR.read()

    if not retL or not retR:
        print("Geen frames")
        continue

    rectL = cv2.remap(frameL, mapLx, mapLy, cv2.INTER_LINEAR)
    rectR = cv2.remap(frameR, mapRx, mapRy, cv2.INTER_LINEAR)

    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

    if use_cuda:
        gL = cv2.cuda_GpuMat()
        gR = cv2.cuda_GpuMat()
        gL.upload(grayL)
        gR.upload(grayR)
        disparity_gpu = stereo_gpu.compute(gL, gR)
        disparity = disparity_gpu.download().astype(np.float32) / 16.0
    else:
        disparity = stereo_cpu.compute(grayL, grayR).astype(np.float32) / 16.0

    valid_mask = (disparity > 0.5) & np.isfinite(disparity)
    depth_map = cv2.reprojectImageTo3D(disparity, Q)[:, :, 2]
    depth_map = np.where(valid_mask, np.abs(depth_map), np.nan)

    disp_vis = np.clip(disparity, 0, 128)
    disp_vis = (disp_vis / 128.0 * 255).astype(np.uint8)
    disp_vis[~valid_mask] = 0

    rectL_vis = rectL.copy()
    if last_depth is not None:
        label = f"{last_depth:.2f} m"
        target = last_point if last_point is not None else (10, 30)
        cv2.putText(disp_vis, label, (target[0] + 10, target[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
        cv2.putText(rectL_vis, label, (target[0] + 10, target[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    if last_point is not None:
        cv2.circle(disp_vis, last_point, 5, 255, 2)
        cv2.circle(rectL_vis, last_point, 5, (0, 255, 255), 2)

    cv2.imshow("depth", disp_vis)
    cv2.imshow("image", rectL_vis)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camL.release()
camR.release()
cv2.destroyAllWindows()
