import logging
import numpy as np
import cv2

from iris.pipeline_tasks import IrisPipelineTasks
from iris.segmentation import segment_iris_from_roi
from iris.normalize import normalize_iris
from iris.encode import encode_iris

from database.db import SessionLocal
from database.models import User, IrisTemplate


# Спира spam-а от SQLAlchemy (INFO logs)
logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

N_SAMPLES = 10
RADIAL_RES = 64
ANG_RES = 360


def to_packed_bits(arr: np.ndarray) -> bytes:
    """
    Pack-ва масив 0/1 (или bool) в битове => 8x по-малко място.
    """
    a = np.ascontiguousarray(arr.astype(np.uint8))
    return np.packbits(a, axis=None).tobytes()


def main():
    username = input("Username: ").strip()
    if not username:
        print("Моля въведи username.")
        return

    db = SessionLocal()
    try:
        user = db.query(User).filter(User.name == username).first()
        if not user:
            print("Няма такъв user. Първо го добави с add_user.py")
            return

        p = IrisPipelineTasks(camera_index=1, model_path="face_landmarker.task")

        collected = 0
        print("\nENROLL MODE")
        print("SPACE = capture sample")
        print("ESC   = exit\n")

        p.start_camera()
        cv2.namedWindow("ENROLL", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Eye ROI", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("ENROLL", 960, 540)
        cv2.resizeWindow("Eye ROI", 420, 420)
        cv2.moveWindow("ENROLL", 20, 40)
        cv2.moveWindow("Eye ROI", 1000, 40)

        try:
            while collected < N_SAMPLES:
                ret, frame = p.cap.read()
                if not ret or frame is None:
                    print("Не мога да прочета кадър от камера.")
                    continue

                eye_roi = p.get_eye_roi_from_frame(frame)

                cv2.imshow("ENROLL", frame)
                if eye_roi is not None:
                    cv2.imshow("Eye ROI", eye_roi)

                key = cv2.waitKey(1) & 0xFF

                if key == 27:  # ESC
                    print("Exit.")
                    break

                if key != 32:  # не е SPACE
                    continue

                # SPACE: capture
                if eye_roi is None:
                    print("Няма ROI (не виждам око) — доближи/освети.")
                    continue

                pupil, iris, _vis = segment_iris_from_roi(eye_roi)
                if pupil is None or iris is None:
                    print("Segmentation failed — пробвай пак (по-ясно око/фокус).")
                    continue

                norm, mask = normalize_iris(
                    eye_roi,
                    pupil,
                    iris,
                    radial_res=RADIAL_RES,
                    ang_res=ANG_RES
                )

                code, code_mask = encode_iris(norm, mask)
                if code is None or code_mask is None:
                    print("Encode failed — пробвай пак.")
                    continue

                tpl = IrisTemplate(
                    user_id=user.id,
                    code=to_packed_bits(code),
                    code_mask=to_packed_bits(code_mask),
                    radial_res=RADIAL_RES,
                    ang_res=ANG_RES,
                )

                db.add(tpl)
                try:
                    db.commit()
                except Exception as e:
                    db.rollback()
                    print(f"DB commit failed: {e}")
                    continue

                collected += 1
                print(f"Captured sample {collected}/{N_SAMPLES}")

        finally:
            p.stop_camera()
            cv2.destroyAllWindows()

    finally:
        db.close()


if __name__ == "__main__":
    main()