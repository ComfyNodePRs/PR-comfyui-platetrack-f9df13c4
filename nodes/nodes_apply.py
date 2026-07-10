"""Consumer nodes: Stabilize, Destabilize, CornerPin, ToMask, ToTransform."""

from __future__ import annotations

import json

import numpy as np

from ..platetrack.masks import propagate_mask_planar
from ..platetrack.models import decompose_similarity
from ..platetrack.stabilize import destabilize, stabilize
from ..platetrack.warp import cornerpin_composite
from .convert import frames_to_tensor, masks_to_tensor, tensor_frame_np


def _frames_list(images):
    return [tensor_frame_np(images, i) for i in range(images.shape[0])]


class PlateTrackStabilize:
    CATEGORY = "PlateTrack"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "PLATETRACK_DATA")
    RETURN_NAMES = ("images", "track_data")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "track_data": ("PLATETRACK_DATA",),
                "mode": (["lock_full_frame", "crop_roi"], {"default": "crop_roi"}),
                "padding": ("INT", {"default": 32, "min": 0, "max": 4096}),
            }
        }

    def apply(self, images, track_data, mode, padding):
        out, tr = stabilize(_frames_list(images), track_data, mode=mode, padding=padding)
        return (frames_to_tensor(out), tr)


class PlateTrackDestabilize:
    CATEGORY = "PlateTrack"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "track_data": ("PLATETRACK_DATA",),
                "feather": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.5}),
            },
            "optional": {
                "original_images": ("IMAGE",),
                "mask": ("MASK",),
            },
        }

    def apply(self, images, track_data, feather, original_images=None, mask=None):
        originals = _frames_list(original_images) if original_images is not None else None
        m = mask.cpu().numpy() if mask is not None else None
        out = destabilize(_frames_list(images), track_data, originals=originals, mask=m, feather=feather)
        return (frames_to_tensor(out),)


class PlateTrackCornerPin:
    CATEGORY = "PlateTrack"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "insert": ("IMAGE",),
                "track_data": ("PLATETRACK_DATA",),
                "feather": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "supersample": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "insert_mask": ("MASK",),
            },
        }

    def apply(self, images, insert, track_data, feather, supersample, insert_mask=None):
        bg = _frames_list(images)
        if insert.shape[0] == 1:
            ins = tensor_frame_np(insert, 0)
        else:
            ins = _frames_list(insert)
        im = insert_mask[0].cpu().numpy() if insert_mask is not None else None
        out = cornerpin_composite(bg, ins, track_data, insert_mask=im, feather=feather, supersample=supersample)
        return (frames_to_tensor(out),)


class PlateTrackToMask:
    CATEGORY = "PlateTrack"
    FUNCTION = "apply"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("masks",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "track_data": ("PLATETRACK_DATA",),
                "mask": ("MASK",),
            }
        }

    def apply(self, track_data, mask):
        # `mask` is the region at the reference frame: a single mask, or a
        # batch from which the reference frame's entry is taken.
        idx = track_data.reference_frame if mask.shape[0] > track_data.reference_frame else 0
        m_ref = mask[idx].cpu().numpy()
        return (masks_to_tensor(propagate_mask_planar(m_ref, track_data)),)


class PlateTrackToTransform:
    CATEGORY = "PlateTrack"
    FUNCTION = "apply"
    RETURN_TYPES = ("FLOAT", "FLOAT", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("x", "y", "rotation", "scale", "json")
    OUTPUT_IS_LIST = (True, True, True, True, False)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"track_data": ("PLATETRACK_DATA",)}}

    def apply(self, track_data):
        xs, ys, rots, scales = [], [], [], []
        for i in range(track_data.frame_count):
            cx, cy = track_data.corners_at(i).mean(axis=0)
            _, _, rot, scale = decompose_similarity(np.linalg.inv(track_data.H_to_ref[i]))
            xs.append(float(cx))
            ys.append(float(cy))
            rots.append(rot)
            scales.append(scale)
        payload = json.dumps(
            {"x": xs, "y": ys, "rotation": rots, "scale": scales, "reference_frame": track_data.reference_frame}
        )
        return (xs, ys, rots, scales, payload)
