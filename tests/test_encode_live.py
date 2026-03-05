import cv2
import numpy as np

from iris.pipeline_tasks import IrisPipelineTasks
from iris.segmentation import segment_iris_from_roi
from iris.normalize import normalize_iris
from iris.encode import encode_iris


def main():
    # смени ако телефона ти е на 0 или 1
    p = IrisPipelineTasks(camera_index=1, model_path="face_landmarker.task")

    roi = p.capture_eye_roi()
    if roi is None:
        raise SystemExit("No ROI captured")

    pupil, iris, vis = segment_iris_from_roi(roi)
    if pupil is None or iris is None:
        raise SystemExit("Segmentation failed")

    norm, mask = normalize_iris(roi, pupil, iris, radial_res=64, ang_res=360)
    code, code_mask = encode_iris(norm, mask)

    print("norm:", norm.shape, "mask:", mask.shape)
    print("code:", code.shape, "code_mask:", code_mask.shape)
    print("valid bits:", int(code_mask.sum()), "/", int(code_mask.size))

    cv2.imshow("ROI", roi)
    cv2.imshow("Normalized", norm)
    cv2.imshow("Mask", (mask * 255).astype(np.uint8))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()