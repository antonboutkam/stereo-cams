import cv2
import numpy as np
import glob

# Checkerboard instellingen
CHECKERBOARD = (7, 9)
SQUARE_SIZE = 0.020  # meters
IMG_SIZE = (640, 480)  # width, height enforced

# 3D referentiepunten
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []
imgpointsL = []
imgpointsR = []

left_imgs = sorted(glob.glob("calib/left/*.jpg"))
right_imgs = sorted(glob.glob("calib/right/*.jpg"))

if not left_imgs or not right_imgs:
    raise SystemExit("Geen kalibratiebeelden gevonden in calib/left of calib/right")

criteria = (cv2.TermCriteria_EPS + cv2.TermCriteria_MAX_ITER, 30, 0.001)

for left_img, right_img in zip(left_imgs, right_imgs):
    imgL = cv2.imread(left_img)
    imgR = cv2.imread(right_img)

    if imgL is None or imgR is None:
        continue

    if (imgL.shape[1], imgL.shape[0]) != IMG_SIZE:
        imgL = cv2.resize(imgL, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
    if (imgR.shape[1], imgR.shape[0]) != IMG_SIZE:
        imgR = cv2.resize(imgR, IMG_SIZE, interpolation=cv2.INTER_LINEAR)

    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    retL, cornersL = cv2.findChessboardCorners(grayL, CHECKERBOARD)
    retR, cornersR = cv2.findChessboardCorners(grayR, CHECKERBOARD)

    if retL and retR:
        cornersL = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria)
        cornersR = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria)
        objpoints.append(objp)
        imgpointsL.append(cornersL)
        imgpointsR.append(cornersR)

if not objpoints:
    raise SystemExit("Geen geldige chessboard detecties gevonden; controleer beelden of checkerboard formaat.")

img_size = IMG_SIZE  # enforce 640x480

# Individuele camera calibratie
_, mtxL, distL, _, _ = cv2.calibrateCamera(objpoints, imgpointsL, img_size, None, None)
_, mtxR, distR, _, _ = cv2.calibrateCamera(objpoints, imgpointsR, img_size, None, None)

# Stereo calibratie
flags = cv2.CALIB_FIX_INTRINSIC

ret, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpointsL, imgpointsR,
    mtxL, distL, mtxR, distR,
    img_size, flags=flags
)

np.savez("stereo_calib.npz",
         mtxL=mtxL, distL=distL,
         mtxR=mtxR, distR=distR,
         R=R, T=T,
         img_size=np.array(img_size))

print("Stereo calibratie opgeslagen in stereo_calib.npz (640x480 enforced)")
