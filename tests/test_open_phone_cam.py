import cv2

def try_open(idx, api):
    cap = cv2.VideoCapture(idx, api)
    ok = cap.isOpened()
    print(f"idx={idx} api={api} opened={ok}")
    if ok:
        ret, frame = cap.read()
        print("  read:", ret, None if frame is None else frame.shape)
        cap.release()

for idx in [0,1,2]:
    for api in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
        try_open(idx, api)