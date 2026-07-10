import cv2
import numpy as np

from platetrack.stabilize import destabilize, stabilize

from synth import make_clip, track_from_gt


def _psnr(a, b, mask):
    diff = (a.astype(np.float64) - b.astype(np.float64))[mask > 0.5]
    mse = np.mean(diff**2)
    return 10 * np.log10(255.0**2 / mse) if mse > 0 else np.inf


def test_roundtrip_psnr():
    frames, H_gt, roi = make_clip(motion="combined", n_frames=20, size=(640, 360))
    track = track_from_gt(H_gt, roi, (640, 360))

    stab_frames, tr = stabilize(frames, track, mode="lock_full_frame", padding=32)
    restored = destabilize(stab_frames, tr)

    # Valid region: pixels that survive the round trip, eroded to avoid edges.
    for i in (0, 10, 19):
        ones = np.ones(frames[i].shape[:2], np.float32)
        M = np.asarray(tr.stab["S"]) @ tr.H_to_ref[i]
        cov = cv2.warpPerspective(ones, M, tuple(tr.stab["canvas_size"]))
        cov = cv2.warpPerspective(cov, M, (640, 360), flags=cv2.WARP_INVERSE_MAP)
        cov = cv2.erode(cov, np.ones((9, 9), np.float32))
        psnr = _psnr(frames[i], restored[i], cov)
        assert psnr > 40, f"frame {i}: round-trip PSNR {psnr:.1f}dB"


def test_reference_frame_is_identity_in_stab_space():
    frames, H_gt, roi = make_clip(motion="combined", n_frames=10)
    track = track_from_gt(H_gt, roi, (640, 360))
    stab_frames, _ = stabilize(frames, track, mode="lock_full_frame")
    # Reference frame has H = I, so stabilizing must not move it.
    assert np.array_equal(stab_frames[0], frames[0])
    # Other frames lock onto the reference appearance inside the ROI.
    x0, y0 = roi.min(axis=0).astype(int) + 5
    x1, y1 = roi.max(axis=0).astype(int) - 5
    ref_roi = frames[0][y0:y1, x0:x1].astype(np.float64)
    for i in (3, 7):
        diff = np.abs(stab_frames[i][y0:y1, x0:x1].astype(np.float64) - ref_roi).mean()
        assert diff < 6.0, f"frame {i} not locked: mean abs diff {diff:.2f}"


def test_crop_roi_mode_shapes():
    frames, H_gt, roi = make_clip(n_frames=6)
    track = track_from_gt(H_gt, roi, (640, 360))
    stab_frames, tr = stabilize(frames, track, mode="crop_roi", padding=16)
    cw, ch = tr.stab["canvas_size"]
    assert stab_frames[0].shape[:2] == (ch, cw)
    assert cw < 640 and ch < 360
    restored = destabilize(stab_frames, tr, originals=frames, feather=3.0)
    assert restored[0].shape[:2] == (360, 640)


def test_destabilize_composites_processed_region():
    """Paint the stabilized ROI, destabilize over originals, verify the paint
    lands inside the tracked quad and originals survive outside it."""
    frames, H_gt, roi = make_clip(n_frames=8)
    track = track_from_gt(H_gt, roi, (640, 360))
    stab_frames, tr = stabilize(frames, track, mode="crop_roi", padding=8)

    painted = [np.full_like(f, 255) for f in stab_frames]
    out = destabilize(painted, tr, originals=frames, feather=0.0)

    for i in (2, 6):
        corners = track.corners_at(i)
        cx, cy = corners.mean(axis=0).astype(int)
        assert out[i][cy, cx] == 255, "processed content missing inside quad"
        assert out[i][5, 5] == frames[i][5, 5], "original content lost outside quad"
