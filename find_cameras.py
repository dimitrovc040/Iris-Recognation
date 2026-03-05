import cv2

for i in range(0, 6):
    cap = cv2.VideoCapture(i)
    ok = cap.isOpened()
    print(f"Index {i}: opened={ok}")
    if ok:
        ret, frame = cap.read()
        print("   frame:", ret, None if frame is None else frame.shape)
    cap.release()