import urllib.error

import cv2
import numpy as np
import pytest

from platetrack.face import (
    ensure_yunet,
    face_masks,
    face_region_polygon,
    fit_face_track,
)

# A plausible 5-landmark face at the reference frame (right eye, left eye, nose,
# right mouth, left mouth), in a 640x360 plate.
REF_LM = np.array(
    [[290, 150], [350, 150], [320, 185], [300, 220], [340, 220]], dtype=np.float64
)


def _similarity_matrix(angle_deg, scale, tx, ty, center):
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a) * scale, np.sin(a) * scale
    cx, cy = center
    R = np.array([[c, -s], [s, c]])
    t = np.array([tx, ty]) + np.array([cx, cy]) - R @ np.array([cx, cy])
    H = np.eye(3)
    H[:2, :2] = R
    H[:2, 2] = t
    return H


def _apply(H, pts):
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)


def _synthetic_detections(n=20, ref=0):
    """Move the reference landmarks by a known per-frame similarity."""
    dets = []
    mats = []
    for i in range(n):
        t = i / (n - 1)
        S = _similarity_matrix(
            angle_deg=12 * np.sin(2 * np.pi * t),
            scale=1.0 + 0.15 * np.sin(np.pi * t),
            tx=40 * np.sin(2 * np.pi * t),
            ty=15 * np.cos(2 * np.pi * t),
            center=(320, 180),
        )
        mats.append(S)
        lm = _apply(S, REF_LM)
        dets.append({"landmarks": lm, "bbox": np.array([0, 0, 1, 1.0]), "score": 1.0})
    return dets, mats


def test_face_track_recovers_similarity():
    dets, mats = _synthetic_detections(n=24)
    track = fit_face_track(dets, plate_size=(640, 360), reference_frame=0)

    assert track.model == "similarity"
    assert track.frame_count == 24
    # H_to_ref[i] maps frame-i landmarks onto the *reference frame's* landmarks
    # (frame 0's detection, not the pristine template).
    ref_stable = dets[0]["landmarks"][:3]
    for i in (5, 12, 23):
        back = _apply(track.H_to_ref[i], dets[i]["landmarks"][:3])
        assert np.allclose(back, ref_stable, atol=0.5), f"frame {i}: {back} vs {ref_stable}"


def test_face_track_gap_fill():
    dets, _ = _synthetic_detections(n=10)
    dets[4] = None  # dropped detection
    dets[5] = None
    track = fit_face_track(dets, plate_size=(640, 360), reference_frame=0)
    # Undetected frames hold a neighbour transform and read zero confidence.
    assert track.confidence[4] == 0.0 and track.confidence[5] == 0.0
    assert np.isfinite(track.H_to_ref[4]).all()
    assert track.confidence[0] == 1.0


def test_face_masks_track_the_face():
    dets, _ = _synthetic_detections(n=16)
    track = fit_face_track(dets, plate_size=(640, 360), reference_frame=0)
    masks = face_masks(track, feather=0.0)
    assert len(masks) == 16
    # The mask centroid should follow the nose landmark it was built around.
    for i in (0, 8, 15):
        ys, xs = np.where(masks[i] > 0.5)
        assert xs.size > 0, f"empty mask at frame {i}"
        cx = xs.mean()
        nose_x = dets[i]["landmarks"][2, 0]
        assert abs(cx - nose_x) < 30, f"frame {i}: mask cx {cx:.1f} vs nose {nose_x:.1f}"


def test_face_region_polygon_expands():
    poly = face_region_polygon(REF_LM, expand=2.0)
    hull = cv2.convexHull(REF_LM.astype(np.float32)).reshape(-1, 2)
    assert _poly_area(poly) > _poly_area(hull) * 3.5  # ~expand^2


def _poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def test_yunet_detector_wiring(tmp_path):
    """Network-guarded: model downloads and the detector runs end to end."""
    try:
        model = ensure_yunet(tmp_path)
    except (urllib.error.URLError, OSError, RuntimeError) as e:
        pytest.skip(f"YuNet model unavailable (offline?): {e}")
    from platetrack.face import detect_landmarks_yunet

    blank = [np.zeros((360, 640, 3), np.uint8) for _ in range(2)]
    dets = detect_landmarks_yunet(blank, model)
    assert len(dets) == 2
    assert all(d is None for d in dets)  # no face in a blank frame
