"""M3 mask-propagation nodes: classical (planar/grid) and optional Cutie VOS."""

from __future__ import annotations

import cv2
import numpy as np

from ..platetrack.masks import propagate_mask_grid, propagate_mask_planar
from .convert import (
    masks_to_tensor,
    pick_downscale,
    tensor_to_gray_frames,
    tensor_to_rgb_frames,
)

try:
    from comfy.utils import ProgressBar
except ImportError:  # running outside ComfyUI (tests)
    ProgressBar = None


def _progress(total):
    if ProgressBar is None:
        return None
    pbar = ProgressBar(total)
    return lambda: pbar.update(1)


def _ref_mask(mask, reference_frame):
    """Pick the reference-frame entry from a MASK batch (or the single mask)."""
    idx = reference_frame if mask.shape[0] > reference_frame else 0
    return mask[idx].cpu().numpy().astype(np.float32)


class PlateTrackMaskPropagate:
    """Propagate a reference-frame mask along a track.

    planar: warp by the per-frame homography (exact for rigid planes).
    grid:   LK-driven per-cell similarity field (bends with a non-flat subject);
            needs the source ``images``, falls back to planar without them.
    """

    CATEGORY = "PlateTrack"
    FUNCTION = "apply"
    RETURN_TYPES = ("MASK", "FLOAT")
    RETURN_NAMES = ("masks", "confidence")
    OUTPUT_IS_LIST = (False, True)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "track_data": ("PLATETRACK_DATA",),
                "mask": ("MASK",),
                "mode": (["planar", "grid"], {"default": "planar"}),
            },
            "optional": {
                "images": ("IMAGE",),
                "downscale": (["auto", "1", "2", "4"], {"default": "auto"}),
                "grid_size": ("INT", {"default": 6, "min": 2, "max": 16}),
            },
        }

    def apply(self, track_data, mask, mode, images=None, downscale="auto", grid_size=6):
        m_ref = _ref_mask(mask, track_data.reference_frame)

        if mode == "grid" and images is None:
            print("[comfyui-platetrack] grid mode needs `images`; falling back to planar.")
            mode = "planar"

        if mode == "planar":
            masks = propagate_mask_planar(m_ref, track_data)
            confs = [round(float(c), 3) for c in track_data.confidence]
            return (masks_to_tensor(masks), confs)

        # grid: run LK at a track downscale, keep the mask crisp by remapping the
        # full-res field back up to plate resolution.
        b, h, w, _ = images.shape
        d = pick_downscale(w, downscale)
        gray = tensor_to_gray_frames(images, d)
        gh, gw = gray[0].shape[:2]
        m_small = cv2.resize(m_ref, (gw, gh), interpolation=cv2.INTER_LINEAR)

        small, confs = propagate_mask_grid(m_small, gray, track_data, grid=grid_size)
        masks = [cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) for m in small]
        return (masks_to_tensor(masks), [round(float(c), 3) for c in confs])


class PlateTrackMaskPropagateCutie:
    """Deep VOS mask propagation via Cutie (optional dependency, CPU-tolerable).

    Appearance-based, so it needs no track - just a first-frame mask and the
    frames. Install with ``pip install -r requirements-optional.txt``.
    """

    CATEGORY = "PlateTrack"
    FUNCTION = "apply"
    RETURN_TYPES = ("MASK", "FLOAT")
    RETURN_NAMES = ("masks", "confidence")
    OUTPUT_IS_LIST = (False, True)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "mask": ("MASK",),
                "reference_frame": ("INT", {"default": 0, "min": 0, "max": 99999}),
            },
        }

    def apply(self, images, mask, reference_frame):
        from ..platetrack.masks_cutie import propagate_mask_cutie

        b = images.shape[0]
        reference_frame = min(max(reference_frame, 0), b - 1)
        frames_rgb = tensor_to_rgb_frames(images)
        m_ref = _ref_mask(mask, reference_frame)

        masks, confs = propagate_mask_cutie(
            m_ref, frames_rgb, reference_frame=reference_frame, progress=_progress(b)
        )
        return (masks_to_tensor(masks), [round(float(c), 3) for c in confs])
