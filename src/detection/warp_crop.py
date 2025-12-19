#warp_crop.py
import numpy as np
import cv2

def order_points(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)

def warp_quad(rgb_img: np.ndarray, quad: np.ndarray, pad: int = 2):
    """
    rgb_img: HxWx3 RGB
    quad: (4,2) points from CRAFT (unordered possibly)
    returns warped RGB crop
    """
    pts = order_points(quad)
    (tl, tr, br, bl) = pts

    wA = np.linalg.norm(br - bl)
    wB = np.linalg.norm(tr - tl)
    maxW = int(max(wA, wB)) + 2*pad

    hA = np.linalg.norm(tr - br)
    hB = np.linalg.norm(tl - bl)
    maxH = int(max(hA, hB)) + 2*pad

    dst = np.array([
        [pad, pad],
        [maxW - pad - 1, pad],
        [maxW - pad - 1, maxH - pad - 1],
        [pad, maxH - pad - 1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(pts, dst)
    warp = cv2.warpPerspective(rgb_img, M, (maxW, maxH), flags=cv2.INTER_CUBIC)
    return warp
