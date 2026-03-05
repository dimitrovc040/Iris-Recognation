import numpy as np
import cv2


def normalize_iris(
    roi_bgr: np.ndarray,
    pupil: tuple[int, int, int],
    iris: tuple[int, int, int],
    radial_res: int = 64,
    ang_res: int = 360,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rubber-sheet normalization.
    Input:
      roi_bgr: eye ROI in BGR
      pupil: (cx, cy, r) in ROI coordinates
      iris:  (cx, cy, r) in ROI coordinates
    Output:
      norm:  (radial_res, ang_res) uint8 normalized strip (grayscale)
      mask:  (radial_res, ang_res) uint8 mask (1 = valid, 0 = invalid)
    """

    # grayscale
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    px, py, pr = pupil
    ix, iy, ir = iris

    # angles (theta)
    thetas = np.linspace(0, 2 * np.pi, ang_res, endpoint=False).astype(np.float32)

    # radii fraction from pupil boundary -> iris boundary
    rs = np.linspace(0.0, 1.0, radial_res).astype(np.float32)

    # Precompute cos/sin
    ct = np.cos(thetas)
    st = np.sin(thetas)

    # For each theta, define points on pupil boundary and iris boundary
    # pupil boundary
    xp = px + pr * ct
    yp = py + pr * st
    # iris boundary
    xi = ix + ir * ct
    yi = iy + ir * st

    # Interpolate along the radial direction:
    # x(r, theta) = (1-r)*xp(theta) + r*xi(theta)
    # y(r, theta) = (1-r)*yp(theta) + r*yi(theta)
    # We want a grid [radial_res x ang_res]
    r_mat = rs[:, None]  # (R,1)
    x = (1.0 - r_mat) * xp[None, :] + r_mat * xi[None, :]
    y = (1.0 - r_mat) * yp[None, :] + r_mat * yi[None, :]

    # Build validity mask (inside ROI bounds)
    valid = (x >= 0) & (x <= (w - 1)) & (y >= 0) & (y <= (h - 1))
    mask = valid.astype(np.uint8)
    # remove upper and lower iris regions (eyelids area)
    top_cut = int(radial_res * 0.1)
    bottom_cut = int(radial_res * 0.05)

    mask[:top_cut, :] = 0
    mask[-bottom_cut:, :] = 0

    # Sample with bilinear interpolation via cv2.remap
    x_map = x.astype(np.float32)
    y_map = y.astype(np.float32)

    norm = cv2.remap(
        gray,
        x_map,
        y_map,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Optional contrast normalization helps later encoding
    norm = cv2.equalizeHist(norm)

    return norm, mask