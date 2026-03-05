import cv2
from iris.pipeline_tasks import IrisPipelineTasks
from iris.segmentation import segment_iris_from_roi

CAMERA_INDEX = 1 # смени на този, който е телефона

p = IrisPipelineTasks(camera_index=CAMERA_INDEX, model_path="face_landmarker.task")

roi = p.capture_eye_roi()
if roi is None:
    raise SystemExit("Не успях да взема Eye ROI (ESC прекъсна?).")

while True:
    pupil, iris, vis = segment_iris_from_roi(roi)

    cv2.imshow("Segmentation (SPACE=freeze, ESC=exit)", vis)
    key = cv2.waitKey(0) & 0xFF  # чака клавиш

    if key == 27:
        break
    if key == 32:
        print("PUPIL:", pupil)
        print("IRIS :", iris)
        print("OK - next step: normalization/encoding")
        break

cv2.destroyAllWindows()