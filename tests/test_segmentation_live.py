import cv2
from iris.pipeline_tasks import IrisPipelineTasks
from iris.segmentation import segment_iris_from_roi


CAMERA_INDEX = 1  # <- сложи индекса на телефона


def _ema(prev, cur, alpha=0.35):
    if prev is None:
        return cur
    return (
        int(prev[0] * (1 - alpha) + cur[0] * alpha),
        int(prev[1] * (1 - alpha) + cur[1] * alpha),
        int(prev[2] * (1 - alpha) + cur[2] * alpha),
    )


def focus_score(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main():
    p = IrisPipelineTasks(camera_index=CAMERA_INDEX, model_path="face_landmarker.task")
    p.start_camera()

    pupil_s = None
    iris_s = None

    print("LIVE segmentation:")
    print("  SPACE = capture snapshot")
    print("  R = reset smoothing")
    print("  ESC = exit")

    while True:
        ret, frame = p.cap.read()
        if not ret or frame is None:
            continue

        roi = p.get_eye_roi_from_frame(frame)

        if roi is None:
            cv2.imshow("Segmentation LIVE", frame)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break
            continue

        pupil, iris, vis = segment_iris_from_roi(roi)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        fs = focus_score(gray)

        if pupil is not None:
            pupil_s = _ema(pupil_s, pupil, alpha=0.40)
        if iris is not None:
            iris_s = _ema(iris_s, iris, alpha=0.25)

        vis2 = vis.copy()
        if pupil_s is not None:
            x, y, r = pupil_s
            cv2.circle(vis2, (x, y), r, (0, 255, 0), 2)
            cv2.circle(vis2, (x, y), 2, (0, 255, 0), 3)
        if iris_s is not None:
            x, y, r = iris_s
            cv2.circle(vis2, (x, y), r, (255, 0, 0), 2)
            cv2.circle(vis2, (x, y), 2, (255, 0, 0), 3)

        cv2.putText(vis2, f"ROI {roi.shape[1]}x{roi.shape[0]}  focus={fs:.1f}",
                    (10, vis2.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        cv2.imshow("Segmentation LIVE", vis2)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key in (ord('r'), ord('R')):
            pupil_s = None
            iris_s = None
            print("Reset smoothing.")
        if key == 32:
            print("=== CAPTURE ===")
            print("ROI shape:", roi.shape)
            print("PUPIL (smoothed):", pupil_s)
            print("IRIS  (smoothed):", iris_s)
            cv2.imwrite("debug_segmentation_capture.png", vis2)
            print("Saved debug_segmentation_capture.png")
            print("===============")

    p.stop_camera()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()