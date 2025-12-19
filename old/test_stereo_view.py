import cv2
import numpy as np
import time

import cv2
import numpy as np
import time

WORKING_CAMERAS = []

print("🔍 Scanning video indexes 0 to 6 ...")

for i in range(7):
    cap = cv2.VideoCapture(i, cv2.CAP_V4L2)

    if cap.isOpened():
        print(f"✅ Found working camera index: {i}")
        WORKING_CAMERAS.append(i)
        cap.release()
    else:
        print(f"❌ Not available: {i}")

if len(WORKING_CAMERAS) < 2:
    print("🚨 Less than 2 working cameras found. Exiting.")
    exit()

cam1_index = WORKING_CAMERAS[0]
cam2_index = WORKING_CAMERAS[1]

print(f"🎥 Using cameras: {cam1_index} and {cam2_index}")

# ✅ OPEN MET INDEX (DIT WAS DE BUG)
cam1 = cv2.VideoCapture(cam1_index, cv2.CAP_V4L2)
cam2 = cv2.VideoCapture(cam2_index, cv2.CAP_V4L2)

# ✅ FORCE exact jouw v4l2 instellingen
for cam in (cam1, cam2):
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cam.set(cv2.CAP_PROP_FPS, 30)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# ✅ WARMP-UP (superbelangrijk bij dubbele USB cams)
print("⏳ Warming up cameras...")
for _ in range(20):
    cam1.read()
    cam2.read()
    time.sleep(0.05)

print("✅ Beide camera's gestart (druk op Q om af te sluiten)")


while True:
    ret1, frame1 = cam1.read()
    ret2, frame2 = cam2.read()

    if not ret1:
        print("⚠️ Geen frame van cam1")
        continue

    if not ret2:
        print("⚠️ Geen frame van cam2")
        continue

    # Zorg voor exact gelijke hoogte
    height = min(frame1.shape[0], frame2.shape[0])
    frame1 = cv2.resize(frame1, (frame1.shape[1], height))
    frame2 = cv2.resize(frame2, (frame2.shape[1], height))

    combined = np.hstack((frame1, frame2))

    cv2.imshow("Stereo View (Auto-Detect)", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam1.release()
cam2.release()
cv2.destroyAllWindows()

