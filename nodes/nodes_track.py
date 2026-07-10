"""Tracker nodes: PlateTrackPlanar, PlateTrackPoints."""

from __future__ import annotations

import json

import numpy as np

from ..platetrack.masks import propagate_mask_planar
from ..platetrack.tracker import track_planar, track_points
from ..platetrack.types import MOTION_MODELS
from .convert import (
    draw_preview,
    masks_to_tensor,
    pick_downscale,
    rescale_track_to_plate,
    tensor_to_gray_frames,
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


def _parse_track_ui(track_ui: str):
    """Widget JSON: {"roi": [[x,y]x4], "reference_frame": n, "keyframes": {"143": [[x,y]x4]}}"""
    try:
        ui = json.loads(track_ui) if track_ui and track_ui.strip() else {}
    except json.JSONDecodeError:
        ui = {}
    roi = np.asarray(ui["roi"], dtype=np.float64) if "roi" in ui else None
    reference_frame = ui.get("reference_frame")
    keyframes = {int(k): np.asarray(v, dtype=np.float64) for k, v in ui.get("keyframes", {}).items()}
    return roi, reference_frame, keyframes


class PlateTrackPlanar:
    CATEGORY = "PlateTrack"
    FUNCTION = "track"
    RETURN_TYPES = ("PLATETRACK_DATA", "IMAGE", "MASK")
    RETURN_NAMES = ("track_data", "preview", "roi_mask")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "roi_x": ("INT", {"default": 0, "min": 0, "max": 16384}),
                "roi_y": ("INT", {"default": 0, "min": 0, "max": 16384}),
                "roi_width": ("INT", {"default": 256, "min": 8, "max": 16384}),
                "roi_height": ("INT", {"default": 256, "min": 8, "max": 16384}),
                "reference_frame": ("INT", {"default": 0, "min": 0, "max": 99999}),
                "motion_model": (list(MOTION_MODELS), {"default": "homography"}),
                "downscale": (["auto", "1", "2", "4"], {"default": "auto"}),
                "ecc_refine": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "track_ui": ("STRING", {"default": "{}", "multiline": True}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def track(
        self,
        images,
        roi_x,
        roi_y,
        roi_width,
        roi_height,
        reference_frame,
        motion_model,
        downscale,
        ecc_refine,
        track_ui="{}",
        unique_id=None,
    ):
        b, h, w, _ = images.shape
        roi_ui, ref_ui, keyframes = _parse_track_ui(track_ui)
        if roi_ui is not None:
            roi = roi_ui
        else:
            roi = np.array(
                [
                    [roi_x, roi_y],
                    [roi_x + roi_width, roi_y],
                    [roi_x + roi_width, roi_y + roi_height],
                    [roi_x, roi_y + roi_height],
                ],
                dtype=np.float64,
            )
        if ref_ui is not None:
            reference_frame = ref_ui
        reference_frame = min(max(reference_frame, 0), b - 1)

        d = pick_downscale(w, downscale)
        frames = tensor_to_gray_frames(images, d)
        track = track_planar(
            frames,
            roi / d,
            reference_frame=reference_frame,
            model=motion_model,
            ecc_refine=ecc_refine,
            keyframes={k: v / d for k, v in keyframes.items()},
            progress=_progress(b),
        )
        rescale_track_to_plate(track, d, (w, h))

        preview = draw_preview(images, track)

        import cv2

        roi_mask_ref = np.zeros((h, w), np.float32)
        cv2.fillPoly(roi_mask_ref, [roi.astype(np.int32)], 1.0)
        roi_masks = masks_to_tensor(propagate_mask_planar(roi_mask_ref, track))

        return (track, preview, roi_masks)


class PlateTrackPoints:
    CATEGORY = "PlateTrack"
    FUNCTION = "track"
    RETURN_TYPES = ("PLATETRACK_DATA", "IMAGE")
    RETURN_NAMES = ("track_data", "preview")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "points": ("STRING", {"default": "[[320, 180]]", "multiline": True}),
                "reference_frame": ("INT", {"default": 0, "min": 0, "max": 99999}),
                "downscale": (["auto", "1", "2", "4"], {"default": "auto"}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def track(self, images, points, reference_frame, downscale, unique_id=None):
        b, h, w, _ = images.shape
        pts = np.asarray(json.loads(points), dtype=np.float64).reshape(-1, 2)
        reference_frame = min(max(reference_frame, 0), b - 1)

        d = pick_downscale(w, downscale)
        frames = tensor_to_gray_frames(images, d)
        track = track_points(frames, pts / d, reference_frame=reference_frame, progress=_progress(b))
        rescale_track_to_plate(track, d, (w, h))
        if "positions" in track.meta:
            track.meta["positions"] = (np.asarray(track.meta["positions"]) * d).tolist()
            track.meta["points_ref"] = (np.asarray(track.meta["points_ref"]) * d).tolist()

        return (track, draw_preview(images, track))
