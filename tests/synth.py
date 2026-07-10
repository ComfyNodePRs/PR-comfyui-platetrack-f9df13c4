"""Synthetic ground-truth clips for tracker tests.

Renders a textured base plane under known per-frame homographies.
M[i] maps base-texture coordinates -> frame-i pixel coordinates, so the
ground-truth frame-i -> reference mapping is  H_gt[i] = M[ref] @ inv(M[i]).
"""

from __future__ import annotations

import cv2
import numpy as np


def _texture(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tex = rng.integers(0, 256, (size // 4, size // 4), dtype=np.uint8)
    tex = cv2.resize(tex, (size, size), interpolation=cv2.INTER_CUBIC)
    xx, yy = np.meshgrid(np.arange(size), np.arange(size))
    checker = (((xx // 40) + (yy // 40)) % 2).astype(np.uint8) * 60
    return cv2.addWeighted(tex, 0.7, checker, 0.3, 0)


def _motion_matrix(motion: str, t: float, size: tuple[int, int]) -> np.ndarray:
    """Frame-space motion F(t) applied on top of the centering transform.

    t runs 0..1 over the clip; all motions are sinusoidal loops so t=0 and
    t=1 give the identity (useful for drift/closure tests).
    """
    w, h = size
    cx, cy = w / 2.0, h / 2.0
    s = np.sin(2 * np.pi * t)
    c1 = 0.5 * (1 - np.cos(2 * np.pi * t))  # 0 -> 1 -> 0, smooth

    center = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    uncenter = np.linalg.inv(center)

    F = np.eye(3)
    if motion in ("pan", "combined"):
        F = np.array([[1, 0, 60 * s], [0, 1, 35 * np.sin(4 * np.pi * t)], [0, 0, 1]]) @ F
    if motion in ("zoom", "combined"):
        k = 1.0 + 0.18 * c1
        F = uncenter @ np.diag([k, k, 1.0]) @ center @ F
    if motion in ("rotate", "combined"):
        a = np.deg2rad(9.0 * s)
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        F = uncenter @ R @ center @ F
    if motion in ("perspective", "combined"):
        P = np.eye(3)
        P[2, 0] = 1.2e-4 * s
        P[2, 1] = 0.8e-4 * np.sin(4 * np.pi * t)
        F = uncenter @ P @ center @ F
    return F


def make_clip(
    motion: str = "combined",
    n_frames: int = 60,
    size: tuple[int, int] = (640, 360),
    noise: float = 0.0,
    seed: int = 0,
    reference_frame: int = 0,
):
    """Returns (frames, H_gt_to_ref, roi_quad).

    frames: list of (H,W) uint8 grayscale
    H_gt_to_ref: (N,3,3) ground truth, frame-i -> reference coords
    roi_quad: (4,2) float64 ROI corners in the reference frame
    """
    w, h = size
    tex_size = max(w, h) * 2
    tex = _texture(tex_size, seed)
    rng = np.random.default_rng(seed + 1)

    # Base placement: center the texture in the frame.
    M0 = np.array(
        [[1, 0, w / 2.0 - tex_size / 2.0], [0, 1, h / 2.0 - tex_size / 2.0], [0, 0, 1]],
        dtype=np.float64,
    )

    M = []
    frames = []
    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)
        Mi = _motion_matrix(motion, t, size) @ M0
        M.append(Mi)
        frame = cv2.warpPerspective(tex, Mi, (w, h), flags=cv2.INTER_LINEAR)
        if noise > 0:
            frame = frame.astype(np.float32) + rng.normal(0, noise, frame.shape)
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        frames.append(frame)

    Mr = M[reference_frame]
    H_gt = np.stack([Mr @ np.linalg.inv(Mi) for Mi in M])

    # ROI: centered rectangle in the reference frame, comfortably inside.
    roi = np.array(
        [
            [w * 0.30, h * 0.28],
            [w * 0.70, h * 0.28],
            [w * 0.70, h * 0.72],
            [w * 0.30, h * 0.72],
        ],
        dtype=np.float64,
    )
    return frames, H_gt, roi


def track_from_gt(H_gt: np.ndarray, roi: np.ndarray, size: tuple[int, int], reference_frame: int = 0):
    """Build a TrackData directly from ground-truth homographies."""
    from platetrack.types import TrackData

    n = len(H_gt)
    return TrackData(
        plate_size=size,
        reference_frame=reference_frame,
        frame_count=n,
        model="homography",
        corners_ref=roi,
        H_to_ref=H_gt.copy(),
        confidence=np.ones(n),
    )


def corner_rms(H_est: np.ndarray, H_gt: np.ndarray, roi: np.ndarray) -> float:
    """RMS error (px) between estimated and ground-truth ROI corners across all frames."""
    errs = []
    pts = roi.reshape(-1, 1, 2)
    for He, Hg in zip(H_est, H_gt):
        ce = cv2.perspectiveTransform(pts, np.linalg.inv(He)).reshape(-1, 2)
        cg = cv2.perspectiveTransform(pts, np.linalg.inv(Hg)).reshape(-1, 2)
        errs.append(np.linalg.norm(ce - cg, axis=1))
    return float(np.sqrt(np.mean(np.concatenate(errs) ** 2)))
