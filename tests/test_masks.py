import cv2
import numpy as np

from platetrack.masks import propagate_mask_planar
from platetrack.tracker import track_planar

from synth import make_clip, track_from_gt


def _iou(a, b):
    a, b = a > 0.5, b > 0.5
    inter = (a & b).sum()
    union = (a | b).sum()
    return inter / union if union else 1.0


def test_planar_propagation_iou_vs_ground_truth():
    frames, H_gt, roi = make_clip(motion="combined", n_frames=40)
    mask = np.zeros((360, 640), np.float32)
    cv2.fillPoly(mask, [roi.astype(np.int32)], 1.0)

    track = track_planar(frames, roi, model="homography")
    est = propagate_mask_planar(mask, track)
    gt = propagate_mask_planar(mask, track_from_gt(H_gt, roi, (640, 360)))

    for i in (10, 25, 39):
        iou = _iou(est[i], gt[i])
        assert iou > 0.95, f"frame {i}: IoU {iou:.4f}"


def test_reference_frame_mask_unchanged():
    frames, H_gt, roi = make_clip(n_frames=5)
    mask = np.zeros((360, 640), np.float32)
    cv2.fillPoly(mask, [roi.astype(np.int32)], 1.0)
    out = propagate_mask_planar(mask, track_from_gt(H_gt, roi, (640, 360)))
    assert np.array_equal(out[0], mask)
