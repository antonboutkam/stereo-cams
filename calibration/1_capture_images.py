import cv2
import os
import time
import numpy as np

# Settings
CAM_L = 3
CAM_R = 0
IMG_SIZE = (640, 480)
CHECKERBOARD = (7, 9)
SQUARE_SIZE = 0.020  # meters
CAPTURE_INTERVAL = 3.0  # seconds
MIN_SHARPNESS = 80.0    # Laplacian variance threshold to discard blurry frames
MAX_SETS = 40           # cap to avoid huge datasets; ~20–30 good sets is usually enough

os.makedirs("calib/left", exist_ok=True)
os.makedirs("calib/right", exist_ok=True)

camL = cv2.VideoCapture(CAM_L, cv2.CAP_V4L2)
camR = cv2.VideoCapture(CAM_R, cv2.CAP_V4L2)

for cam in (camL, camR):
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, IMG_SIZE[0])
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, IMG_SIZE[1])
    cam.set(cv2.CAP_PROP_FPS, 30)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

count = 0
last_capture = 0.0
print("Auto capture elke 3s; druk op [s] voor directe capture, [q] om te stoppen")


def is_sharp(img_gray):
    return cv2.Laplacian(img_gray, cv2.CV_64F).var() >= MIN_SHARPNESS


def try_capture(frameL, frameR):
    global count
    grayL = cv2.cvtColor(frameL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(frameR, cv2.COLOR_BGR2GRAY)

    retL, cornersL = cv2.findChessboardCorners(grayL, CHECKERBOARD)
    retR, cornersR = cv2.findChessboardCorners(grayR, CHECKERBOARD)

    sharp_ok = is_sharp(grayL) and is_sharp(grayR)
    if not retL or not retR:
        print("Overgeslagen: checkerboard niet gevonden in beide beelden")
        return False
    if not sharp_ok:
        print("Overgeslagen: beeld is te wazig")
        return False

    # Sub-pixel refinement for better calibration quality
    criteria = (cv2.TermCriteria_EPS + cv2.TermCriteria_MAX_ITER, 30, 0.001)
    cornersL = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria)
    cornersR = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria)

    visL = frameL.copy()
    visR = frameR.copy()
    cv2.drawChessboardCorners(visL, CHECKERBOARD, cornersL, retL)
    cv2.drawChessboardCorners(visR, CHECKERBOARD, cornersR, retR)
    cv2.imshow("Left", visL)
    cv2.imshow("Right", visR)

    cv2.imwrite(f"calib/left/left_{count:02d}.jpg", frameL)
    cv2.imwrite(f"calib/right/right_{count:02d}.jpg", frameR)
    print(f"Opgeslagen set {count}")
    count += 1
    return True


while True:
    if count >= MAX_SETS:
        print(f"Limiet bereikt ({MAX_SETS} sets). Stop de capture of verhoog MAX_SETS.")
        break
    retL, frameL = camL.read()
    retR, frameR = camR.read()

    if not retL or not retR:
        print("Geen frame!")
        continue

    displayL = frameL.copy()
    displayR = frameR.copy()
    cv2.putText(displayL, f"count {count}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(displayR, f"count {count}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Left", displayL)
    cv2.imshow("Right", displayR)

    now = time.time()
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    if key == ord("s"):
        try_capture(frameL, frameR)
        last_capture = now
        continue

    if now - last_capture >= CAPTURE_INTERVAL:
        captured = try_capture(frameL, frameR)
        if captured:
            last_capture = now

camL.release()
camR.release()
cv2.destroyAllWindows()
