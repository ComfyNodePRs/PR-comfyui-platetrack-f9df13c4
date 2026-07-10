"""Face detection -> similarity track + face mask (the M3 face-assist path).

Detection backend is OpenCV's YuNet (``cv2.FaceDetectorYN``), which ships in
core cv2 - no extra wheels, so it works on Python 3.14 where mediapipe wheels
are not yet available. An optional mediapipe path is provided behind a lazy
import for users who have it.

YuNet emits 5 landmarks per face: right-eye, left-eye, nose-tip, right-mouth,
left-mouth. We fit a per-frame *similarity* (translation + rotation + uniform
scale) from the three stable landmarks (eyes + nose) mapping each frame back to
the reference frame, which is exactly the transform a face-replacement or
stabilize-generate-destabilize round-trip wants. The tracked region is the
expanded convex hull of the landmarks, propagated by that similarity so it is
defined on frames where detection momentarily drops out.

The maths (``fit_face_track`` / ``face_region_polygon`` / ``face_masks``) is
pure numpy+cv2 and unit-tested against synthetic landmark motion; only the
detection step needs a model file and real pixels.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .types import TrackData

# YuNet 2023mar from the OpenCV Zoo. The plain raw.githubusercontent URL serves
# a Git-LFS pointer, not the model - the media endpoint serves the real bytes.
YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"

# YuNet landmark order; the first three are the most stable across expression.
LM_RIGHT_EYE, LM_LEFT_EYE, LM_NOSE, LM_RIGHT_MOUTH, LM_LEFT_MOUTH = range(5)
STABLE = [LM_RIGHT_EYE, LM_LEFT_EYE, LM_NOSE]


def ensure_yunet(models_dir, url: str = YUNET_URL) -> str:
    """Return a path to the YuNet ONNX, downloading it once if missing."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / YUNET_FILENAME
    if path.exists() and path.stat().st_size > 50_000:
        return str(path)
    tmp = path.with_suffix(".onnx.part")
    urllib.request.urlretrieve(url, tmp)
    if tmp.stat().st_size < 50_000:  # an LFS pointer or truncated download
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"YuNet download from {url} returned only {tmp.stat().st_size} bytes; "
            "place face_detection_yunet_2023mar.onnx in the models dir manually."
        )
    os.replace(tmp, path)
    return str(path)


def _pick_face(faces, roi_hint):
    """Choose one detection: highest score, or nearest the ROI-hint centre."""
    if faces is None or len(faces) == 0:
        return None
    if roi_hint is None:
        return faces[int(np.argmax(faces[:, -1]))]
    cx, cy = roi_hint
    centers = faces[:, 0:2] + faces[:, 2:4] / 2.0
    d = np.hypot(centers[:, 0] - cx, centers[:, 1] - cy)
    return faces[int(np.argmin(d))]


def detect_landmarks_yunet(frames_bgr, model_path, roi_hint=None, score_thresh: float = 0.5):
    """Detect per frame. Returns list of dicts {landmarks(5,2), bbox(4,), score} or None."""
    h, w = frames_bgr[0].shape[:2]
    det = cv2.FaceDetectorYN.create(model_path, "", (w, h), score_thresh)
    det.setInputSize((w, h))
    out = []
    for f in frames_bgr:
        _, faces = det.detect(f)
        face = _pick_face(faces, roi_hint)
        if face is None:
            out.append(None)
            continue
        out.append(
            {
                "landmarks": face[4:14].reshape(5, 2).astype(np.float64),
                "bbox": face[0:4].astype(np.float64),
                "score": float(face[-1]),
            }
        )
    return out


def detect_landmarks_mediapipe(frames_rgb, roi_hint=None):
    """Optional mediapipe FaceMesh path (lazy import; unverified on Py 3.14)."""
    import mediapipe as mp  # noqa: F401  - raises ImportError if absent

    # FaceMesh indices matching YuNet's 5-point convention.
    idx = [33, 263, 1, 61, 291]
    mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)
    out = []
    try:
        for f in frames_rgb:
            h, w = f.shape[:2]
            res = mesh.process(f)
            if not res.multi_face_landmarks:
                out.append(None)
                continue
            lm = res.multi_face_landmarks[0].landmark
            pts = np.array([[lm[i].x * w, lm[i].y * h] for i in idx], dtype=np.float64)
            bbox = np.array(
                [pts[:, 0].min(), pts[:, 1].min(),
                 pts[:, 0].ptp(), pts[:, 1].ptp()], dtype=np.float64
            )
            out.append({"landmarks": pts, "bbox": bbox, "score": 1.0})
    finally:
        mesh.close()
    return out


def _similarity(src: np.ndarray, dst: np.ndarray):
    """3x3 similarity mapping src -> dst, or None if degenerate."""
    A, _ = cv2.estimateAffinePartial2D(
        src.astype(np.float32), dst.astype(np.float32), method=cv2.LMEDS
    )
    if A is None:
        return None
    H = np.eye(3, dtype=np.float64)
    H[:2, :] = A
    return H


def face_region_polygon(landmarks: np.ndarray, expand: float = 1.8) -> np.ndarray:
    """Convex hull of the landmarks, scaled about its centroid to cover the face."""
    hull = cv2.convexHull(landmarks.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    c = hull.mean(axis=0)
    return c + (hull - c) * expand


def fit_face_track(landmarks_per_frame, plate_size, reference_frame: int = 0, expand: float = 1.8):
    """Fit a similarity TrackData from per-frame landmarks (gap-filled).

    landmarks_per_frame: list where each item is a detection dict (see
    ``detect_landmarks_yunet``) or None. Frames without a detection hold the
    nearest known transform and carry zero confidence.
    """
    n = len(landmarks_per_frame)
    detected = [i for i, d in enumerate(landmarks_per_frame) if d is not None]
    if not detected:
        raise ValueError("no face detected in any frame; check the ROI hint or the footage")
    if landmarks_per_frame[reference_frame] is None:
        reference_frame = detected[0]

    ref_lm = landmarks_per_frame[reference_frame]["landmarks"]
    ref_stable = ref_lm[STABLE]

    H = np.tile(np.eye(3, dtype=np.float64), (n, 1, 1))
    conf = np.zeros(n, dtype=np.float64)
    for i, d in enumerate(landmarks_per_frame):
        if d is None:
            continue
        Hi = _similarity(d["landmarks"][STABLE], ref_stable)
        if Hi is None:
            continue
        H[i] = Hi
        conf[i] = min(1.0, d["score"]) if i != reference_frame else 1.0

    # Hold undetected / degenerate frames at the nearest solved transform.
    solved = [i for i in range(n) if conf[i] > 0 or i == reference_frame]
    for i in range(n):
        if i in solved:
            continue
        nearest = min(solved, key=lambda j: abs(j - i))
        H[i] = H[nearest]

    hull_ref = face_region_polygon(ref_lm, expand=expand)
    x0, y0 = hull_ref.min(axis=0)
    x1, y1 = hull_ref.max(axis=0)
    corners_ref = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)

    return TrackData(
        plate_size=tuple(plate_size),
        reference_frame=reference_frame,
        frame_count=n,
        model="similarity",
        corners_ref=corners_ref,
        H_to_ref=H,
        confidence=conf,
        meta={
            "tracker": "face",
            "landmarks_ref": ref_lm.tolist(),
            "hull_ref": hull_ref.tolist(),
            "expand": expand,
        },
    )


def face_masks(track: TrackData, expand: float | None = None, feather: float = 2.0):
    """Per-frame face masks: the reference hull propagated by the similarity track."""
    w, h = track.plate_size
    hull_ref = np.asarray(track.meta["hull_ref"], dtype=np.float32)
    ref = track.reference_frame

    ref_mask = np.zeros((h, w), np.float32)
    cv2.fillConvexPoly(ref_mask, hull_ref.astype(np.int32), 1.0)

    masks = []
    for i in range(track.frame_count):
        if i == ref:
            m = ref_mask.copy()
        else:
            M = np.linalg.inv(track.H_to_ref[i])
            m = cv2.warpPerspective(ref_mask, M, (w, h), flags=cv2.INTER_LINEAR)
        if feather > 0:
            k = int(feather) * 2 + 1
            m = cv2.GaussianBlur(m, (k, k), feather)
        masks.append(np.clip(m, 0.0, 1.0))
    return masks
