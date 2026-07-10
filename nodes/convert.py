"""torch <-> numpy conversion helpers.

Everything converts per frame — never a second full-batch float copy; a
1080p 300-frame batch is already ~7GB as float32.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

TRACK_MAX_WIDTH = 960


def platetrack_models_dir(subdir: str = "") -> Path:
    """Resolve a writable models directory (ComfyUI's ``models/platetrack`` when
    available, else a package-local fallback). Optional ``subdir`` is appended."""
    try:
        import folder_paths  # ComfyUI

        base = Path(folder_paths.models_dir) / "platetrack"
    except Exception:
        base = Path(__file__).resolve().parent.parent / "models" / "platetrack"
    d = base / subdir if subdir else base
    d.mkdir(parents=True, exist_ok=True)
    return d


def pick_downscale(width: int, downscale: str) -> int:
    if downscale == "auto":
        return max(1, int(np.ceil(width / TRACK_MAX_WIDTH)))
    return int(downscale)


def tensor_to_gray_frames(images: torch.Tensor, d: int) -> list[np.ndarray]:
    """IMAGE batch (B,H,W,C) float 0-1 -> list of (h,w) uint8 gray at track scale."""
    b, h, w, _ = images.shape
    frames = []
    for i in range(b):
        f = (images[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        if d > 1:
            g = cv2.resize(g, (w // d, h // d), interpolation=cv2.INTER_AREA)
        frames.append(g)
    return frames


def tensor_frame_np(images: torch.Tensor, i: int) -> np.ndarray:
    """Single frame as (H,W,C) float32 numpy, full precision (no 8-bit quantize)."""
    return np.ascontiguousarray(images[i].cpu().numpy(), dtype=np.float32)


def tensor_to_rgb_frames(images: torch.Tensor) -> list[np.ndarray]:
    """IMAGE batch -> list of (H,W,3) uint8 RGB, per frame (for mediapipe/Cutie)."""
    b = images.shape[0]
    return [(images[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(b)]


def tensor_to_bgr_frames(images: torch.Tensor) -> list[np.ndarray]:
    """IMAGE batch -> list of (H,W,3) uint8 BGR, per frame (for cv2 detectors)."""
    return [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in tensor_to_rgb_frames(images)]


def frames_to_tensor(frames: list[np.ndarray]) -> torch.Tensor:
    """List of (H,W,C) float 0-1 or uint8 -> IMAGE batch tensor."""
    arrs = []
    for f in frames:
        if f.dtype == np.uint8:
            f = f.astype(np.float32) / 255.0
        arrs.append(np.clip(f, 0.0, 1.0).astype(np.float32))
    return torch.from_numpy(np.stack(arrs))


def masks_to_tensor(masks: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.stack([np.clip(m, 0.0, 1.0).astype(np.float32) for m in masks]))


def rescale_track_to_plate(track, d: int, plate_size: tuple[int, int]):
    """Fold the tracking downscale into the stored matrices (in place)."""
    if d != 1:
        S = np.diag([float(d), float(d), 1.0])
        Si = np.linalg.inv(S)
        track.H_to_ref = np.stack([S @ Hm @ Si for Hm in track.H_to_ref])
        track.corners_ref = track.corners_ref * d
        track.keyframes = {k: v * d for k, v in track.keyframes.items()}
    track.plate_size = plate_size
    track.meta["track_downscale"] = d
    return track


def encode_preview_jpegs(
    images: torch.Tensor, max_width: int = 640, quality: int = 82
) -> tuple[list[bytes], tuple[int, int]]:
    """Clean (un-annotated) <=max_width JPEGs for the scrub cache.

    Returns (list of JPEG bytes, (pw, ph)). No overlay is drawn — the editor
    widget renders its own draggable quad on top of these.
    """
    b, h, w, _ = images.shape
    s = min(1.0, max_width / w)
    pw, ph = max(1, int(round(w * s))), max(1, int(round(h * s)))
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]

    out = []
    for i in range(b):
        f = (images[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        if s < 1.0:
            f = cv2.resize(f, (pw, ph), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, params)
        out.append(buf.tobytes() if ok else b"")
    return out, (pw, ph)


def draw_preview(images: torch.Tensor, track, max_width: int = 640) -> torch.Tensor:
    """Annotated overlay: ROI quad colored by confidence + confidence bar."""
    b, h, w, _ = images.shape
    s = min(1.0, max_width / w)
    pw, ph = int(w * s), int(h * s)

    out = []
    for i in range(b):
        f = (images[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        if s < 1.0:
            f = cv2.resize(f, (pw, ph), interpolation=cv2.INTER_AREA)
        f = np.ascontiguousarray(f)

        conf = float(track.confidence[i])
        color = (80, 220, 80) if conf >= 0.6 else (255, 210, 60) if conf >= 0.3 else (255, 70, 70)

        quad = (track.corners_at(i) * s).astype(np.int32)
        cv2.polylines(f, [quad], True, color, 2, cv2.LINE_AA)
        for x, y in quad:
            cv2.circle(f, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)
        if i in track.keyframes:
            cv2.polylines(f, [quad], True, (255, 255, 255), 1, cv2.LINE_AA)

        bar_w = int((pw - 20) * conf)
        cv2.rectangle(f, (10, ph - 12), (10 + bar_w, ph - 6), color, -1)
        cv2.putText(
            f, f"{i} conf {conf:.2f}", (10, ph - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
        )
        out.append(f)
    return frames_to_tensor(out)
