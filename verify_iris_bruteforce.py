import logging
import numpy as np
import cv2

from iris.pipeline_tasks import IrisPipelineTasks
from iris.segmentation import segment_iris_from_roi
from iris.normalize import normalize_iris
from iris.encode import encode_iris, best_shift_hamming 

from database.db import SessionLocal
from database.models import User, IrisTemplate

#Stop SQLAlchemy spam
logging.getLogger("sqlalchemy").setLevel(logging.WARNING)
logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
logging.getLogger("sqlalchemy.engine.Engine").setLevel(logging.WARNING)
logging.getLogger("sqlalchemy.pool").setLevel(logging.WARNING)
logging.getLogger("sqlalchemy").propagate = False


RADIAL_RES = 64
ANG_RES = 360
CHANNELS = 8

THRESHOLD_ACCEPT = 0.35
THRESHOLD_MAYBE = 0.38


def unpack_bits(blob: bytes, n_bits: int) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(blob, dtype=np.uint8))
    return bits[:n_bits].astype(np.uint8)


def extract_probe_from_eye_roi(eye_roi: np.ndarray) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    pupil, iris, _vis = segment_iris_from_roi(eye_roi)
    if pupil is None or iris is None:
        print("Segmentation failed — пробвай пак (по-ясно око/фокус).")
        return None, None

    norm, mask = normalize_iris(
        eye_roi, pupil, iris,
        radial_res=RADIAL_RES, ang_res=ANG_RES
    )

    code, code_mask = encode_iris(norm, mask)
    if code is None or code_mask is None:
        print("Encode failed — пробвай пак.")
        return None, None

    code = (code.astype(np.uint8) & 1)
    code_mask = (code_mask.astype(np.uint8) & 1)

    
    if code.shape != (RADIAL_RES, ANG_RES, CHANNELS) or code_mask.shape != (RADIAL_RES, ANG_RES, CHANNELS):
        print(f"BAD SHAPE: code={code.shape}, mask={code_mask.shape} (expected {(RADIAL_RES, ANG_RES, CHANNELS)})")
        return None, None

    return code, code_mask


def main():
    db = SessionLocal()
    try:
        templates = db.query(IrisTemplate).all()
        if not templates:
            print("Няма записани iris_templates. Първо пусни enroll_iris.py")
            return

        p = IrisPipelineTasks(camera_index=1, model_path="face_landmarker.task")

        print("\nVERIFY MODE")
        print("SPACE = capture probe & match")
        print("ESC   = exit\n")

        candidate_user_id = None
        candidate_user_name = None
        accept_hits = 0
        reject_hits = 0

        p.start_camera()
        cv2.namedWindow("VERIFY", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Eye ROI", cv2.WINDOW_NORMAL)

        bool = True
        try:
            while bool:
                ret, frame = p.cap.read()
                if not ret or frame is None:
                    continue

                eye_roi = p.get_eye_roi_from_frame(frame)

                cv2.imshow("VERIFY", frame)
                if eye_roi is not None:
                    cv2.imshow("Eye ROI", eye_roi)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    print("Exit.")
                    break

                if key != 32:
                    continue

                if eye_roi is None:
                    print("Няма ROI (не виждам око) — доближи/освети.")
                    continue

                probe_code, probe_mask = extract_probe_from_eye_roi(eye_roi)
                if probe_code is None:
                    continue

                n_bits = RADIAL_RES * ANG_RES * CHANNELS

                best = None
                scores = []

                for tpl in templates:
                    if tpl.radial_res != RADIAL_RES or tpl.ang_res != ANG_RES:
                        continue

                    db_code_1d = unpack_bits(tpl.code, n_bits)
                    db_mask_1d = unpack_bits(tpl.code_mask, n_bits)

                    db_code = db_code_1d.reshape((RADIAL_RES, ANG_RES, CHANNELS))
                    db_mask = db_mask_1d.reshape((RADIAL_RES, ANG_RES, CHANNELS))

                    # rotation brute-force
                    dist, shift = best_shift_hamming(
                        probe_code, probe_mask,
                        db_code, db_mask,
                        shifts=range(-32, 33, 1)
                    )

                    scores.append((dist, shift, tpl))
                    if best is None or dist < best[0]:
                        best = (dist, shift, tpl)

                if best is None:
                    print("Няма templates със същата резолюция за сравнение.")
                    continue

                best_dist, best_shift, best_tpl = best
                user = db.query(User).filter(User.id == best_tpl.user_id).first()
                user_name = user.name if user else f"user_id={best_tpl.user_id}"

                scores.sort(key=lambda x: x[0])
                top5 = scores[:5]

                print("\n=== MATCH RESULTS ===")
                print(f"Best match: {user_name} | HD={best_dist:.4f} | shift={best_shift}")

              
                if candidate_user_id is None:
                    candidate_user_id = best_tpl.user_id
                    candidate_user_name = user_name
                    accept_hits = 0
                    reject_hits = 0
                    print(f"Lock-on candidate: {candidate_user_name}")

                same_user = (best_tpl.user_id == candidate_user_id)

                if same_user and best_dist <= THRESHOLD_ACCEPT:
                    current_decision = "ACCEPT"
                    accept_hits += 1
                elif same_user and best_dist <= THRESHOLD_MAYBE:
                    current_decision = "MAYBE"
                else:
                    current_decision = "REJECT"
                    reject_hits += 1

                print(f"Single: {current_decision} | candidate={candidate_user_name} | hits(A/R)={accept_hits}/{reject_hits}")

                if accept_hits >= 2:
                    print("FINAL ACCEPT:", candidate_user_name)
                    candidate_user_id = None
                    candidate_user_name = None
                    accept_hits = 0
                    reject_hits = 0
                    bool = False

                elif reject_hits >= 2:
                    print("FINAL REJECT")
                    candidate_user_id = None
                    candidate_user_name = None
                    accept_hits = 0
                    reject_hits = 0
                    bool = False

                else:
                    print("COLLECTING... (need 2 ACCEPT or 2 REJECT)")

                print("Top-5:")
                for i, (d, s, t) in enumerate(top5, 1):
                    u = db.query(User).filter(User.id == t.user_id).first()
                    uname = u.name if u else f"user_id={t.user_id}"
                    print(f"  {i}) {uname:20s} HD={d:.4f} shift={s}")
                print("=====================\n")

        finally:
            p.stop_camera()
            cv2.destroyAllWindows()

    finally:
        db.close()


if __name__ == "__main__":
    main()