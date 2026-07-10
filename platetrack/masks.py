"""Mask propagation from the reference frame using track data."""

from __future__ import annotations

import cv2
import numpy as np

from .types import TrackData


def propagate_mask_planar(mask_ref: np.ndarray, track: TrackData):
    """Warp a reference-frame mask to every frame. Returns list of (H,W) float32 0-1."""
    w, h = track.plate_size
    m = mask_ref.astype(np.float32)
    out = []
    for i in range(track.frame_count):
        if i == track.reference_frame:
            out.append(m.copy())
            continue
        M = np.linalg.inv(track.H_to_ref[i])
        out.append(cv2.warpPerspective(m, M, (w, h), flags=cv2.INTER_LINEAR))
    return out
