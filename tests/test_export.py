import re

import numpy as np

from platetrack.export.ae import to_ae_cornerpin
from platetrack.export.json_io import load_track, save_track
from platetrack.export.nuke import to_nuke_cornerpin
from platetrack.tracker import track_planar

from synth import make_clip, track_from_gt

# Deliberately asymmetric quad (TL,TR,BR,BL): any corner-order mixup or
# missed Y-flip in an exporter breaks the round-trip comparison loudly.
ASYM_QUAD = np.array(
    [[150.0, 90.0], [470.0, 120.0], [500.0, 300.0], [180.0, 260.0]], dtype=np.float64
)


def _gt_track(n_frames=10):
    _, H_gt, _ = make_clip(n_frames=n_frames, size=(640, 360))
    return track_from_gt(H_gt, ASYM_QUAD, (640, 360))


def test_file_roundtrip(tmp_path):
    frames, _, roi = make_clip(n_frames=8)
    track = track_planar(frames, roi, keyframes={4: track_planar(frames, roi).corners_at(4)})

    path = save_track(track, tmp_path / "shot010")
    assert path.name == "shot010.platetrack.json"

    clone = load_track(path)
    assert np.allclose(clone.H_to_ref, track.H_to_ref)
    assert np.allclose(clone.corners_ref, track.corners_ref)
    assert clone.keyframes.keys() == track.keyframes.keys()
    assert np.allclose(clone.keyframes[4], track.keyframes[4])
    assert clone.plate_size == track.plate_size


# ---- Nuke CornerPin2D -------------------------------------------------------

NUKE_PIN_ORDER = (3, 2, 1, 0)  # TrackData index (TL,TR,BR,BL) for to1..to4 (BL,BR,TR,TL)


def _parse_nuke(text):
    to, frm = {}, {}
    for pin in range(1, 5):
        m = re.search(r"to%d \{\{curve x(\d+) ([^}]+)\} \{curve x\d+ ([^}]+)\}\}" % pin, text)
        assert m, f"to{pin} curve missing"
        to[pin] = (
            int(m.group(1)),
            [float(v) for v in m.group(2).split()],
            [float(v) for v in m.group(3).split()],
        )
        m = re.search(r"from%d \{([-\d.]+) ([-\d.]+)\}" % pin, text)
        assert m, f"from{pin} missing"
        frm[pin] = (float(m.group(1)), float(m.group(2)))
    return to, frm


def test_nuke_cornerpin_roundtrip():
    track = _gt_track()
    text = to_nuke_cornerpin(track, start_frame=1)
    to, frm = _parse_nuke(text)
    h = track.plate_size[1]

    for pin in range(1, 5):
        ci = NUKE_PIN_ORDER[pin - 1]
        start, xs, ys = to[pin]
        assert start == 1
        assert len(xs) == len(ys) == track.frame_count
        for i in range(track.frame_count):
            cx, cy = track.corners_at(i)[ci]
            assert abs(xs[i] - cx) < 1e-3
            assert abs((h - ys[i]) - cy) < 1e-3  # un-flip: Nuke is Y-up
        fx, fy = frm[pin]
        assert abs(fx - track.corners_ref[ci, 0]) < 1e-3
        assert abs((h - fy) - track.corners_ref[ci, 1]) < 1e-3


def test_nuke_reference_frame_identity():
    # At the reference frame the animated pins must sit exactly on the froms.
    track = _gt_track()
    to, frm = _parse_nuke(to_nuke_cornerpin(track))
    ref = track.reference_frame
    for pin in range(1, 5):
        _, xs, ys = to[pin]
        assert abs(xs[ref] - frm[pin][0]) < 1e-3
        assert abs(ys[ref] - frm[pin][1]) < 1e-3


def test_nuke_is_complete_node():
    text = to_nuke_cornerpin(_gt_track())
    assert text.startswith("CornerPin2D {")
    assert text.rstrip().endswith("}")
    assert " name PlateTrack_CornerPin" in text


# ---- After Effects Keyframe Data --------------------------------------------

AE_BLOCK_ORDER = {"Upper Left #2": 0, "Upper Right #3": 1, "Lower Left #4": 3, "Lower Right #5": 2}


def _parse_ae(text):
    blocks, cur = {}, None
    for line in text.splitlines():
        if line.startswith("Effects\t"):
            cur = line.split("\t")[2]
            blocks[cur] = []
        elif cur is not None and re.match(r"\t\d+\t", line):
            _, f, x, y, _ = line.split("\t")
            blocks[cur].append((int(f), float(x), float(y)))
    return blocks


def test_ae_cornerpin_roundtrip():
    track = _gt_track()
    text = to_ae_cornerpin(track, fps=25.0)
    assert text.startswith("Adobe After Effects 8.0 Keyframe Data")
    assert "\tUnits Per Second\t25" in text
    assert f"\tSource Width\t{track.plate_size[0]}" in text
    assert f"\tSource Height\t{track.plate_size[1]}" in text
    assert text.rstrip().endswith("End of Keyframe Data")

    blocks = _parse_ae(text)
    assert set(blocks) == set(AE_BLOCK_ORDER)
    for name, ci in AE_BLOCK_ORDER.items():
        rows = blocks[name]
        assert [r[0] for r in rows] == list(range(track.frame_count))  # 0-based frames
        for i, x, y in rows:  # AE is Y-down like us: no flip
            cx, cy = track.corners_at(i)[ci]
            assert abs(x - cx) < 1e-3
            assert abs(y - cy) < 1e-3
