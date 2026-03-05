import cv2
import numpy as np

from iris.pipeline_tasks import IrisPipelineTasks
from iris.segmentation import segment_iris_from_roi
from iris.normalize import normalize_iris


def draw_debug_on_roi(roi, pupil, iris):
    vis = roi.copy()
    if pupil is not None:
        x, y, r = pupil
        cv2.circle(vis, (int(x), int(y)), int(r), (0, 255, 0), 2)
        cv2.circle(vis, (int(x), int(y)), 2, (0, 255, 0), -1)
    if iris is not None:
        x, y, r = iris
        cv2.circle(vis, (int(x), int(y)), int(r), (255, 0, 0), 2)
        cv2.circle(vis, (int(x), int(y)), 2, (255, 0, 0), -1)
    return vis


def main():
    # ⚠️ сложи тук индекса на телефона (0 или 1)
    p = IrisPipelineTasks(camera_index=0, model_path="face_landmarker.task")

    print("LIVE normalize:")
    print("SPACE = capture snapshot + normalize")
    print("ESC = exit")

    while True:
        roi = p.capture_eye_roi()
        if roi is None:
            print("No ROI (ESC).")
            break

        pupil, iris, vis_seg = segment_iris_from_roi(roi)
        if pupil is None or iris is None:
            print("Segmentation failed. Try again.")
            continue

        norm, mask = normalize_iris(roi, pupil, iris, radial_res=64, ang_res=360)

        # visualize
        vis_roi = draw_debug_on_roi(roi, pupil, iris)
        mask_vis = (mask * 255).astype(np.uint8)

        cv2.imshow("ROI + circles", vis_roi)
        cv2.imshow("Normalized (64x360)", norm)
        cv2.imshow("Mask", mask_vis)

        key = cv2.waitKey(0) & 0xFF
        if key == 27:
            break
        if key == 32:
            cv2.imwrite("debug_norm.png", norm)
            cv2.imwrite("debug_mask.png", mask_vis)
            cv2.imwrite("debug_roi_circles.png", vis_roi)
            print("Saved: debug_norm.png, debug_mask.png, debug_roi_circles.png")
            # continue to next capture

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()