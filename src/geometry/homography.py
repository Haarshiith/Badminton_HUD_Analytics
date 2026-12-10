from typing import Iterable, List, Tuple
import cv2
import numpy as np


def compute_homography(
    src_points: Iterable[Tuple[float, float]],
    dst_points: Iterable[Tuple[float, float]],
) -> np.ndarray:
    src = np.asarray(list(src_points), dtype=np.float64)
    dst = np.asarray(list(dst_points), dtype=np.float64)
    if src.shape[0] < 4 or dst.shape[0] < 4 or src.shape != dst.shape:
        raise ValueError("At least 4 matching (x, y) point pairs are required.")
    matrix, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if matrix is None:
        raise RuntimeError("Failed to compute homography matrix.")
    return matrix


def invert_homography(matrix: Iterable[Iterable[float]]) -> np.ndarray:
    mat = np.asarray(list(matrix), dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError("Homography matrix must have shape (3, 3).")
    return np.linalg.inv(mat)


def project_points(
    points_xy: Iterable[Tuple[float, float]],
    matrix: Iterable[Iterable[float]],
) -> List[Tuple[float, float]]:
    pts = list(points_xy)
    if not pts:
        return []
    mat = np.asarray(list(matrix), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(arr, mat).reshape(-1, 2)
    return [(float(x), float(y)) for x, y in projected]