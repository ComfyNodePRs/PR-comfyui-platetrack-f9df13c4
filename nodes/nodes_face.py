"""M3 face-assist node: detect -> similarity track + face mask."""

from __future__ import annotations

import numpy as np

from ..platetrack import face as facelib
from .convert import (
    draw_preview,
    masks_to_tensor,
    platetrack_models_dir,
    tensor_to_bgr_frames,
    tensor_to_rgb_frames,
)


class PlateTrackFace:
    """Track a face into a similarity ``TRACK_DATA`` plus a per-frame face mask.

    Feeds the face-replacement round-trip: Face -> Stabilize(crop_roi) ->
    generate -> Destabilize(mask, feather). YuNet (core cv2) is the default and
    needs no extra install; mediapipe is used if present and selected.
    """

    CATEGORY = "PlateTrack"
    FUNCTION = "track"
    RETURN_TYPES = ("PLATETRACK_DATA", "IMAGE", "MASK")
    RETURN_NAMES = ("track_data", "preview", "face_mask")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "backend": (["auto", "yunet", "mediapipe"], {"default": "auto"}),
                "reference_frame": ("INT", {"default": 0, "min": 0, "max": 99999}),
                "expand": ("FLOAT", {"default": 1.8, "min": 1.0, "max": 4.0, "step": 0.1}),
                "feather": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "score_threshold": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 0.99, "step": 0.05}),
            },
            "optional": {
                # Non-zero width/height selects the face nearest this box's centre
                # (for shots with more than one face); leave width 0 to auto-pick.
                "hint_x": ("INT", {"default": 0, "min": 0, "max": 16384}),
                "hint_y": ("INT", {"default": 0, "min": 0, "max": 16384}),
                "hint_width": ("INT", {"default": 0, "min": 0, "max": 16384}),
                "hint_height": ("INT", {"default": 0, "min": 0, "max": 16384}),
            },
        }

    def track(
        self, images, backend, reference_frame, expand, feather, score_threshold,
        hint_x=0, hint_y=0, hint_width=0, hint_height=0,
    ):
        b, h, w, _ = images.shape
        reference_frame = min(max(reference_frame, 0), b - 1)
        roi_hint = (hint_x + hint_width / 2.0, hint_y + hint_height / 2.0) if hint_width > 0 else None

        use_mediapipe = backend == "mediapipe" or (backend == "auto" and _has_mediapipe())
        if use_mediapipe:
            dets = facelib.detect_landmarks_mediapipe(tensor_to_rgb_frames(images), roi_hint=roi_hint)
        else:
            model = facelib.ensure_yunet(platetrack_models_dir())
            dets = facelib.detect_landmarks_yunet(
                tensor_to_bgr_frames(images), model, roi_hint=roi_hint, score_thresh=score_threshold
            )

        track = facelib.fit_face_track(dets, plate_size=(w, h), reference_frame=reference_frame, expand=expand)
        masks = facelib.face_masks(track, feather=feather)

        n_found = sum(d is not None for d in dets)
        track.meta["faces_detected"] = n_found
        if n_found < b:
            print(f"[comfyui-platetrack] face detected in {n_found}/{b} frames; gaps held from neighbours.")

        preview = draw_preview(images, track)
        return (track, preview, masks_to_tensor(masks))


def _has_mediapipe() -> bool:
    try:
        import mediapipe  # noqa: F401
    except Exception:
        return False
    return True
