# iris/encode.py
import numpy as np
import cv2


def _gabor_kernel(ksize=31, sigma=4.0, theta=0.0, lambd=8.0, gamma=0.5, psi=0.0):
    """
    Complex Gabor kernel (real + imag) using OpenCV's getGaborKernel for real part
    and a phase-shifted one for imag part.
    """
    real = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, psi, ktype=cv2.CV_32F)
    imag = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, psi + np.pi / 2, ktype=cv2.CV_32F)
    return real, imag


def encode_iris(normalized: np.ndarray,
                mask: np.ndarray | None = None,
                ksize: int = 31,
                sigma: float = 4.0,
                lambd: float = 8.0,
                gamma: float = 0.5,
                thetas: tuple[float, ...] = (0.0, np.pi/4, np.pi/2, 3*np.pi/4),
                blur: bool = True):
    """
    Input:
      - normalized: (H,W) or (H,W,3) normalized iris (e.g. 64x360)
      - mask: (H,W) binary mask where 1=valid, 0=invalid (optional)

    Output:
      - code: uint8 array shape (H, W, 2*len(thetas)) bits (0/1)
      - code_mask: uint8 array same shape (1=valid bit, 0=invalid bit)
    """
    if normalized.ndim == 3:
        gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    else:
        gray = normalized.copy()

    gray = gray.astype(np.float32)
    # normalize to [0,1]
    if gray.max() > 1.0:
        gray /= 255.0

    if blur:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

    H, W = gray.shape
    if mask is None:
        mask2d = np.ones((H, W), dtype=np.uint8)
    else:
        mask2d = (mask > 0).astype(np.uint8)
        if mask2d.shape != (H, W):
            raise ValueError(f"mask shape {mask2d.shape} != normalized shape {(H,W)}")

    # We'll produce 2 bits per filter orientation: sign(real), sign(imag)
    n_orient = len(thetas)
    code = np.zeros((H, W, 2 * n_orient), dtype=np.uint8)
    code_mask = np.repeat(mask2d[:, :, None], 2 * n_orient, axis=2).astype(np.uint8)

    for j, theta in enumerate(thetas):
        real_k, imag_k = _gabor_kernel(ksize=ksize, sigma=sigma, theta=theta, lambd=lambd, gamma=gamma, psi=0.0)

        real_resp = cv2.filter2D(gray, cv2.CV_32F, real_k)
        imag_resp = cv2.filter2D(gray, cv2.CV_32F, imag_k)

        # quantize phase: two bits by sign
        # bit0 = real >= 0 ; bit1 = imag >= 0
        b0 = (real_resp >= 0).astype(np.uint8)
        b1 = (imag_resp >= 0).astype(np.uint8)

        code[:, :, 2*j] = b0
        code[:, :, 2*j + 1] = b1

    return code, code_mask


def hamming_distance(code_a: np.ndarray, mask_a: np.ndarray,
                     code_b: np.ndarray, mask_b: np.ndarray) -> float:
    """
    Compute masked Hamming distance between two iris codes.
    Lower = more similar.
    """
    if code_a.shape != code_b.shape:
        raise ValueError(f"Code shapes differ: {code_a.shape} vs {code_b.shape}")
    if mask_a.shape != mask_b.shape or mask_a.shape != code_a.shape:
        raise ValueError("Mask shapes must match code shapes")

    valid = (mask_a.astype(bool) & mask_b.astype(bool))
    valid_count = int(valid.sum())
    if valid_count == 0:
        return 1.0  # no overlap -> max distance

    xor = np.logical_xor(code_a.astype(bool), code_b.astype(bool))
    diff = (xor & valid).sum()
    return float(diff) / float(valid_count)


def circular_shift_code(code: np.ndarray, mask: np.ndarray, shift: int):
    """
    Circular shift along the angular axis (width). This helps handle head rotation.
    Shift is in pixels along W axis.
    """
    # code shape: (H, W, C)
    shifted_code = np.roll(code, shift=shift, axis=1)
    shifted_mask = np.roll(mask, shift=shift, axis=1)
    return shifted_code, shifted_mask


def best_shift_hamming(code_a, mask_a, code_b, mask_b, shifts=range(-12, 13, 2)):
    """
    Try multiple circular shifts and return the best (minimum) distance.
    """
    best = 1.0
    best_s = 0
    for s in shifts:
        cb, mb = circular_shift_code(code_b, mask_b, s)
        d = hamming_distance(code_a, mask_a, cb, mb)
        if d < best:
            best = d
            best_s = s
    return best, best_s