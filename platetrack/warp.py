"""Corner-pin compositing: warp an insert onto the tracked plane per frame."""

from __future__ import annotations

import cv2
import numpy as np

from .types import TrackData


def cornerpin_composite(
    bg_frames,
    insert,
    track: TrackData,
    insert_mask=None,
    feather: float = 0.0,
    supersample: bool = True,
):
    """Composite `insert` onto the tracked plane of each background frame.

    bg_frames: list of (H,W,3) uint8/float frames at plate size.
    insert: single (h,w,3) image or list of per-frame images.
    insert_mask: optional (h,w) float 0-1 alpha for the insert.
    Returns list of composited frames (same dtype as bg).
    """
    w, h = track.plate_size
    per_frame_insert = isinstance(insert, (list, tuple))
    ss = 2 if supersample else 1
    S2 = np.diag([ss, ss, 1.0])

    out = []
    for i, bg in enumerate(bg_frames):
        ins = insert[i] if per_frame_insert else insert
        ih, iw = ins.shape[:2]
        src_rect = np.array([[0, 0], [iw, 0], [iw, ih], [0, ih]], dtype=np.float32)

        corners_i = track.corners_at(i).astype(np.float32)
        Hi = cv2.getPerspectiveTransform(src_rect, corners_i)

        M = (S2 @ Hi).astype(np.float64)
        big = (w * ss, h * ss)
        warped = cv2.warpPerspective(ins, M, big, flags=cv2.INTER_LINEAR)
        alpha_src = insert_mask if insert_mask is not None else np.ones((ih, iw), np.float32)
        alpha = cv2.warpPerspective(alpha_src.astype(np.float32), M, big, flags=cv2.INTER_LINEAR)

        if ss > 1:
            warped = cv2.resize(warped, (w, h), interpolation=cv2.INTER_AREA)
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
        if feather > 0:
            alpha = cv2.GaussianBlur(alpha, (0, 0), feather)
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]

        comp = warped.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)
        out.append(comp.astype(bg.dtype) if np.issubdtype(bg.dtype, np.integer) else comp)
    return out
