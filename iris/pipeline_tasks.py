import cv2
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
import mediapipe as mp


class IrisPipelineTasks:
    # FaceMesh topology indices for eye contours
    RIGHT_EYE = [33, 133, 160, 159, 158, 157, 173, 153, 144, 145]
    LEFT_EYE  = [362, 263, 387, 386, 385, 384, 398, 373, 374, 380]

    def __init__(self, camera_index=1, model_path="face_landmarker.task"):
        self.camera_index = camera_index
        self.model_path = model_path
        self.cap = None

        base_options = BaseOptions(model_asset_path=self.model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)


    def start_camera(self):
        # ПЪРВО пробваме CAP_ANY (защото при теб само той работи)
        backends = [cv2.CAP_ANY, cv2.CAP_DSHOW, cv2.CAP_MSMF]

        for backend in backends:
            cap = cv2.VideoCapture(self.camera_index, backend)
            if cap.isOpened():
                self.cap = cap
                print(f"[OK] Camera opened: idx={self.camera_index}, backend={backend}")
                return
            cap.release()

        raise RuntimeError(
            "Не мога да отворя камерата. Смени camera_index или провери permissions/драйвер."
        )

    def stop_camera(self):
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()

    @staticmethod
    def _bbox_from_points(points_xy, w, h, pad=1.2):
        xs = [p[0] for p in points_xy]
        ys = [p[1] for p in points_xy]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)

        bw = x2 - x1
        bh = y2 - y1

        x1 -= bw * pad
        x2 += bw * pad
        y1 -= bh * pad
        y2 += bh * pad

        x1 = int(max(0, x1)); y1 = int(max(0, y1))
        x2 = int(min(w - 1, x2)); y2 = int(min(h - 1, y2))
        return x1, y1, x2, y2
    
    def get_eye_roi_from_frame(self, frame):
        """
        Връща eye ROI (BGR) от подаден кадър, или None ако няма лице/око.
        """
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # За VIDEO mode трябва monotonically increasing timestamp
        # (ползваме вътрешен брояч, ако го има; иначе го създаваме)
        if not hasattr(self, "_ts_ms"):
            self._ts_ms = 0
        self._ts_ms += 33

        result = self.detector.detect_for_video(mp_image, self._ts_ms)

        if not result.face_landmarks:
            return None

        lms = result.face_landmarks[0]

        def lm_xy(i):
            return (lms[i].x * w, lms[i].y * h)

        r_pts = [lm_xy(i) for i in self.RIGHT_EYE]
        l_pts = [lm_xy(i) for i in self.LEFT_EYE]

        rbox = self._bbox_from_points(r_pts, w, h)
        lbox = self._bbox_from_points(l_pts, w, h)

        rx1, ry1, rx2, ry2 = rbox
        lx1, ly1, lx2, ly2 = lbox
        r_area = max(0, rx2 - rx1) * max(0, ry2 - ry1)
        l_area = max(0, lx2 - lx1) * max(0, ly2 - ly1)

        x1, y1, x2, y2 = rbox if r_area >= l_area else lbox

        roi = frame[y1:y2, x1:x2].copy()
        if roi.size == 0:
            return None
        return roi    

    def capture_eye_roi(self):
        self.start_camera()          # <-- това ти липсва
        self._ts_ms = 0              # <-- ресет на timestamp за VIDEO mode (по желание, но е добре)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            eye_roi = self.get_eye_roi_from_frame(frame)

            cv2.imshow("Camera", frame)
            if eye_roi is not None:
                cv2.imshow("Eye ROI", eye_roi)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            if key == 32 and eye_roi is not None:  # SPACE
                print("Eye ROI captured:", eye_roi.shape)
                self.stop_camera()
                return eye_roi

        self.stop_camera()
        return None
                

        self.stop_camera()
        return None