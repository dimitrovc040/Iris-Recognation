import numpy as np
import cv2

def sharpness_laplacian(gray: np.ndarray) -> float:
    # по-високо = по-рязко
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def valid_ratio(mask_bits: np.ndarray) -> float:
    # mask_bits може да е (H,W) или (H,W,C) с 0/1
    m = (mask_bits > 0).astype(np.uint8)
    return float(m.mean())

def quality_score(sharpness: float, vratio: float) -> float:
    # прост скоринг (работещ): sharpness доминира, но маската също има значение
    # vratio е 0..1 -> вдигаме го до подобен мащаб
    return 0.7 * sharpness + 0.3 * (vratio * 1000.0)