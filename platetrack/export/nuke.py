"""Nuke CornerPin2D `.nk` text export.

Coordinate conventions:
  - Nuke is Y-up: nuke_y = plate_h - y.
  - CornerPin2D corners run counter-clockwise from the lower-left:
    to1/from1 = BL, to2/from2 = BR, to3/from3 = TR, to4/from4 = TL.
    TrackData stores TL,TR,BR,BL, so the remap is index [3,2,1,0].

The emitted text is a complete node definition — paste it straight into the
Nuke DAG (or save as .nk and File > Insert Comp Nodes).
"""

from __future__ import annotations

import numpy as np

from ..types import TrackData

# TrackData corner index (TL,TR,BR,BL) for each Nuke pin 1..4 (BL,BR,TR,TL).
_NUKE_PIN_ORDER = (3, 2, 1, 0)


def _fmt(v: float) -> str:
    """Compact float: enough digits for sub-0.001px fidelity, no noise."""
    return f"{v:.4f}".rstrip("0").rstrip(".")


def to_nuke_cornerpin(track: TrackData, start_frame: int = 1) -> str:
    """Render `track` as an animated Nuke CornerPin2D node.

    to1..to4 carry one key per frame starting at `start_frame`;
    from1..from4 are the static reference-frame corners.
    """
    h = float(track.plate_size[1])
    corners = np.stack([track.corners_at(i) for i in range(track.frame_count)])  # (N,4,2)

    lines = ["CornerPin2D {"]
    for pin, ci in enumerate(_NUKE_PIN_ORDER, start=1):
        xs = " ".join(_fmt(corners[i, ci, 0]) for i in range(track.frame_count))
        ys = " ".join(_fmt(h - corners[i, ci, 1]) for i in range(track.frame_count))
        lines.append(f" to{pin} {{{{curve x{start_frame} {xs}}} {{curve x{start_frame} {ys}}}}}")
    for pin, ci in enumerate(_NUKE_PIN_ORDER, start=1):
        x, y = track.corners_ref[ci]
        lines.append(f" from{pin} {{{_fmt(x)} {_fmt(h - y)}}}")
    lines += [" name PlateTrack_CornerPin", "}", ""]
    return "\n".join(lines)
