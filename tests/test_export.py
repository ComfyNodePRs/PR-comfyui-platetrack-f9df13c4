import numpy as np

from platetrack.export.json_io import load_track, save_track
from platetrack.tracker import track_planar

from synth import make_clip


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
