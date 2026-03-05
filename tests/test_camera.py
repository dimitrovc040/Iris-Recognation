import cv2
from config import CAMERA_DEVICE_INDEX

cap = cv2.VideoCapture(CAMERA_DEVICE_INDEX)
print("Opened:", cap.isOpened())

if cap.isOpened():
    ok, frame = cap.read()
    print("Frame OK:", ok)
    if ok and frame is not None:
        print("Shape:", frame.shape)
        cv2.imshow("frame", frame)
        cv2.waitKey(2000)
        cv2.destroyAllWindows()

cap.release()