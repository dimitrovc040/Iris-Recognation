import cv2
import numpy as np


def _preprocess(gray: np.ndarray) -> np.ndarray:
    # леко изглаждане за Hough
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    # подсилваме контраста (помага при различни осветления)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return gray


def find_pupil(gray: np.ndarray):
    """
    Търси pupil circle в ROI.
    Връща (x, y, r) или None.
    """
    h, w = gray.shape[:2]
    g = _preprocess(gray)

    # pupil е по-малък: радиус примерно 8..60 според ROI
    min_r = max(6, int(min(h, w) * 0.06))
    max_r = max(min_r + 2, int(min(h, w) * 0.22))

    circles = cv2.HoughCircles(
        g,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=int(min(h, w) * 0.25),
        param1=120,
        param2=22,
        minRadius=min_r,
        maxRadius=max_r,
    )

    if circles is None:
        return None

    circles = np.round(circles[0]).astype(int)

    # избираме най-тъмния кръг (pupil трябва да е тъмен)
    best = None
    best_score = 1e18
    for x, y, r in circles:
        if x - r < 0 or y - r < 0 or x + r >= w or y + r >= h:
            continue
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (x, y), r, 255, -1)
        mean_val = cv2.mean(gray, mask=mask)[0]
        if mean_val < best_score:
            best_score = mean_val
            best = (x, y, r)

    return best


def find_iris_outer(gray: np.ndarray, pupil):
    """
    Търси външния iris circle около pupil.
    Връща (x, y, r) или None.
    """
    h, w = gray.shape[:2]
    g = _preprocess(gray)

    px, py, pr = pupil

    # iris radius е ~2.0..4.5 пъти pupil радиуса (грубо)
    min_r = int(pr * 2.0)
    max_r = int(pr * 4.5)
    min_r = max(min_r, int(min(h, w) * 0.20))
    max_r = min(max_r, int(min(h, w) * 0.90))

    circles = cv2.HoughCircles(
        g,
        cv2.HOUGH_GRADIENT,
        dp=1.3,
        minDist=int(min(h, w) * 0.3),
        param1=140,
        param2=28,
        minRadius=min_r,
        maxRadius=max_r,
    )

    if circles is None:
        return None

    circles = np.round(circles[0]).astype(int)

    # избираме кръга, който е най-близо до pupil центъра
    best = None
    best_dist = 1e18
    for x, y, r in circles:
        dist = (x - px) ** 2 + (y - py) ** 2
        if dist < best_dist:
            best_dist = dist
            best = (x, y, r)

    return best


def segment_iris_from_roi(roi_bgr: np.ndarray):
    """
    Връща:
      pupil: (x,y,r) или None
      iris:  (x,y,r) или None
      debug_vis: BGR image за показване
    """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    pupil = find_pupil(gray)
    iris = None
    if pupil is not None:
        iris = find_iris_outer(gray, pupil)

    vis = roi_bgr.copy()
    if pupil is not None:
        x, y, r = pupil
        cv2.circle(vis, (x, y), r, (0, 255, 0), 2)
        cv2.circle(vis, (x, y), 2, (0, 255, 0), 3)
        cv2.putText(vis, f"pupil r={r}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    if iris is not None:
        x, y, r = iris
        cv2.circle(vis, (x, y), r, (255, 0, 0), 2)
        cv2.circle(vis, (x, y), 2, (255, 0, 0), 3)
        cv2.putText(vis, f"iris r={r}", (10, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    return pupil, iris, vis