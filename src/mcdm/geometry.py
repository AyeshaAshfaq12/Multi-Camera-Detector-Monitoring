"""Ground-plane geometry: homographies, projection, visibility and the annotated ROI.

World coordinates are in cm with the ground plane at z = 0.
"""

from __future__ import annotations

import cv2
import numpy as np

from .data import IMG_H, IMG_W, ROI_CM, Camera


def ground_homography(cam: Camera) -> np.ndarray:
    """H = K [r1 r2 t]: ground (x, y, 1) -> undistorted image (u, v, 1)."""
    R = cam.R
    return cam.K @ np.column_stack([R[:, 0], R[:, 1], cam.tvec])


def foot_points(boxes: np.ndarray) -> np.ndarray:
    """Bottom-centre of (N, 4) x1, y1, x2, y2 boxes."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])


def image_to_ground(cam: Camera, uv: np.ndarray) -> np.ndarray:
    """Image points (N, 2) -> ground points (N, 2) in cm."""
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    if len(uv) == 0:
        return np.empty((0, 2))
    if np.any(cam.dist):
        uv = cv2.undistortPoints(uv[:, None], cam.K, cam.dist, P=cam.K)[:, 0]
    g = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(ground_homography(cam)).T
    return g[:, :2] / g[:, 2:3]


def ground_to_image(cam: Camera, xy: np.ndarray, z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Ground points (N, 2) at height z -> image points (N, 2) and an in-front-of-camera mask."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy) == 0:
        return np.empty((0, 2)), np.empty(0, dtype=bool)
    X = np.column_stack([xy, np.full(len(xy), z)])
    depth = (X @ cam.R.T + cam.tvec)[:, 2]
    uv = cv2.projectPoints(X, cam.rvec, cam.tvec, cam.K, cam.dist)[0][:, 0]
    return uv, depth > 0


def visible(cam: Camera, xy: np.ndarray) -> np.ndarray:
    """True where the ground point lies in front of the camera and inside its image."""
    uv, front = ground_to_image(cam, xy)
    if len(uv) == 0:
        return front
    return front & (uv[:, 0] >= 0) & (uv[:, 0] < IMG_W) & (uv[:, 1] >= 0) & (uv[:, 1] < IMG_H)


def in_roi(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    x0, x1, y0, y1 = ROI_CM
    return (xy[:, 0] >= x0) & (xy[:, 0] < x1) & (xy[:, 1] >= y0) & (xy[:, 1] < y1)
