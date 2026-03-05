import cv2
import numpy as np
import mediapipe as mp


class IrisPipeline:

    RIGHT_EYE = [33, 133, 160, 159, 158, 157, 173, 153, 144, 145]
    LEFT_EYE = [362, 263, 387, 386, 385, 384, 398, 373, 374, 380]

    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.cap = None
        self.mp_face_mesh = mp.solutions.face_mesh

    def _landmarks_to_bbox(self, landmarks, w, h, pad=0.35):
        xs = [lm.x * w for lm in landmarks]
        ys = [lm.y * h for lm in landmarks]

        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)

        bw = x2 - x1
        bh = y2 - y1

        x1 -= bw * pad
        x2 += bw * pad
        y1 -= bh * pad
        y2 += bh * pad

        x1 = int(max(0, x1))
        y1 = int(max(0, y1))
        x2 = int(min(w - 1, x2))
        y2 = int(min(h - 1, y2))

        return x1, y1, x2, y2

    def start_camera(self):
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            raise RuntimeError("Не мога да отворя камерата.")

    def stop_camera(self):
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()

    def capture_eye_roi(self):
        self.start_camera()

        with self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as face_mesh:

            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break

                h, w = frame.shape[:2]
                cv2.putText(frame, f"{w}x{h}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(rgb)

                eye_roi = None

                if result.multi_face_landmarks:
                    face_landmarks = result.multi_face_landmarks[0].landmark

                    right_eye_lms = [face_landmarks[i] for i in self.RIGHT_EYE]
                    left_eye_lms = [face_landmarks[i] for i in self.LEFT_EYE]

                    rbox = self._landmarks_to_bbox(right_eye_lms, w, h)
                    lbox = self._landmarks_to_bbox(left_eye_lms, w, h)

                    rx1, ry1, rx2, ry2 = rbox
                    lx1, ly1, lx2, ly2 = lbox

                    r_area = (rx2 - rx1) * (ry2 - ry1)
                    l_area = (lx2 - lx1) * (ly2 - ly1)

                    if r_area >= l_area:
                        x1, y1, x2, y2 = rbox
                    else:
                        x1, y1, x2, y2 = lbox

                    cv2.rectangle(frame, (x1, y1), (x2, y2),
                                  (0, 255, 255), 2)

                    eye_roi = frame[y1:y2, x1:x2]

                cv2.imshow("Camera", frame)

                if eye_roi is not None and eye_roi.size > 0:
                    cv2.imshow("Eye ROI", eye_roi)

                key = cv2.waitKey(1) & 0xFF

                if key == 27:  # ESC
                    break

                if key == 32 and eye_roi is not None:
                    print("Eye ROI captured.")
                    self.stop_camera()
                    return eye_roi

        self.stop_camera()
        return None