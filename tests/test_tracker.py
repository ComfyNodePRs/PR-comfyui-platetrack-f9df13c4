import numpy as np
import pytest

from platetrack.tracker import track_planar, track_points
from platetrack.types import TrackData

from synth import corner_rms, make_clip


@pytest.mark.parametrize("motion", ["pan", "zoom", "rotate", "perspective", "combined"])
def test_clean_clip_subpixel(motion):
    frames, H_gt, roi = make_clip(motion=motion, n_frames=60)
    track = track_planar(frames, roi, model="homography")
    rms = corner_rms(track.H_to_ref, H_gt, roi)
    assert rms < 0.5, f"{motion}: corner RMS {rms:.3f}px"


def test_noisy_clip():
    frames, H_gt, roi = make_clip(motion="combined", n_frames=60, noise=8.0)
    track = track_planar(frames, roi, model="homography")
    rms = corner_rms(track.H_to_ref, H_gt, roi)
    assert rms < 2.0, f"noisy: corner RMS {rms:.3f}px"


def test_closure_drift_regression():
    """240-frame loop returning to identity: the drift test.

    Must pass with ECC refine and FAIL without it — proving the
    refine-to-reference step is what kills drift.
    """
    frames, H_gt, roi = make_clip(motion="combined", n_frames=240)

    track = track_planar(frames, roi, model="homography", ecc_refine=True)
    final_err = corner_rms(track.H_to_ref[-1:], H_gt[-1:], roi)
    assert final_err < 1.0, f"closure error with ECC: {final_err:.3f}px"

    track_raw = track_planar(frames, roi, model="homography", ecc_refine=False)
    raw_err = corner_rms(track_raw.H_to_ref[-1:], H_gt[-1:], roi)
    assert raw_err > final_err, (
        f"ECC refine made no difference (raw {raw_err:.3f}px vs refined {final_err:.3f}px); "
        "the drift-kill step is broken or the test clip is too easy"
    )


def test_mid_shot_reference_bidirectional():
    frames, H_gt, roi = make_clip(motion="combined", n_frames=60, reference_frame=30)
    track = track_planar(frames, roi, reference_frame=30, model="homography")
    rms = corner_rms(track.H_to_ref, H_gt, roi)
    assert rms < 0.5
    assert np.allclose(track.H_to_ref[30], np.eye(3))


def test_lower_order_models():
    frames, H_gt, roi = make_clip(motion="pan", n_frames=40)
    for model in ("translation", "similarity", "affine"):
        track = track_planar(frames, roi, model=model)
        rms = corner_rms(track.H_to_ref, H_gt, roi)
        assert rms < 0.5, f"{model}: {rms:.3f}px"


def test_keyframe_pin_is_exact_and_smooth():
    frames, H_gt, roi = make_clip(motion="combined", n_frames=60)
    # Deliberately wrong pin at frame 40: shifted 5px right of ground truth.
    import cv2

    gt_corners = cv2.perspectiveTransform(
        roi.reshape(-1, 1, 2), np.linalg.inv(H_gt[40])
    ).reshape(-1, 2)
    pinned = gt_corners + [5.0, 0.0]

    track = track_planar(frames, roi, model="homography", keyframes={40: pinned})

    got = track.corners_at(40)
    assert np.abs(got - pinned).max() < 1e-3, "pin must be honored exactly"
    assert track.confidence[40] == 1.0

    # No pops: the pin may only add residual/blend-window (~0.5px) of extra
    # per-frame corner velocity compared to the unpinned track.
    baseline = track_planar(frames, roi, model="homography")
    extra = []
    for i in range(28, 45):
        step_pinned = np.abs(track.corners_at(i + 1) - track.corners_at(i)).max()
        step_base = np.abs(baseline.corners_at(i + 1) - baseline.corners_at(i)).max()
        extra.append(abs(step_pinned - step_base))
    assert max(extra) < 2.0, f"pop near pin: {max(extra):.2f}px extra corner step"

    # The correction persists after the pin (Mocha semantics): frames beyond
    # the pin stay offset from the unpinned track by the pinned residual.
    persist = np.abs(track.corners_at(50) - baseline.corners_at(50)).max()
    assert 4.0 < persist < 6.0, f"pin correction did not persist: {persist:.2f}px at frame 50"


def test_confidence_shape_and_range():
    frames, _, roi = make_clip(n_frames=30)
    track = track_planar(frames, roi)
    assert track.confidence.shape == (30,)
    assert (track.confidence >= 0).all() and (track.confidence <= 1).all()
    assert track.confidence[track.reference_frame] == 1.0
    # A clean synthetic clip should track with high confidence throughout.
    assert track.confidence.min() > 0.5


def test_track_points_similarity():
    frames, H_gt, roi = make_clip(motion="pan", n_frames=40)
    pts = np.array([[260.0, 130.0], [380.0, 230.0]])
    track = track_points(frames, pts)
    assert track.model == "similarity"
    rms = corner_rms(track.H_to_ref, H_gt, roi)
    assert rms < 1.0, f"points: {rms:.3f}px"


def test_json_roundtrip():
    frames, _, roi = make_clip(n_frames=10)
    track = track_planar(frames, roi)
    clone = TrackData.from_json(track.to_json())
    assert np.allclose(clone.H_to_ref, track.H_to_ref)
    assert np.allclose(clone.corners_ref, track.corners_ref)
    assert np.allclose(clone.confidence, track.confidence)
    assert clone.plate_size == track.plate_size
    assert clone.model == track.model
