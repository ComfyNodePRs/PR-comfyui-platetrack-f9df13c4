"""After Effects "8.0 Keyframe Data" clipboard export for Corner Pin.

Workflow: apply the Corner Pin effect to the insert layer, copy this whole
text to the clipboard, select the layer, Edit > Paste. AE is Y-down like
TrackData, so no flip; frames are 0-based (AE convention).

Corner Pin property blocks paste by name+index, mocha-style:
  Upper Left #2 = TL, Upper Right #3 = TR, Lower Left #4 = BL, Lower Right #5 = BR.
"""

from __future__ import annotations

import numpy as np

from ..types import TrackData

# (block header, TrackData corner index in TL,TR,BR,BL order)
_AE_BLOCKS = (
    ("Upper Left #2", 0),
    ("Upper Right #3", 1),
    ("Lower Left #4", 3),
    ("Lower Right #5", 2),
)


def _fmt(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".")


def to_ae_cornerpin(track: TrackData, fps: float = 24.0) -> str:
    w, h = track.plate_size
    corners = np.stack([track.corners_at(i) for i in range(track.frame_count)])  # (N,4,2)

    lines = [
        "Adobe After Effects 8.0 Keyframe Data",
        "",
        f"\tUnits Per Second\t{_fmt(fps)}",
        f"\tSource Width\t{w}",
        f"\tSource Height\t{h}",
        "\tSource Pixel Aspect Ratio\t1",
        "\tComp Pixel Aspect Ratio\t1",
        "",
    ]
    for header, ci in _AE_BLOCKS:
        lines.append(f"Effects\tCorner Pin #1\t{header}")
        lines.append("\tFrame\tX pixels\tY pixels\t")
        for i in range(track.frame_count):
            lines.append(f"\t{i}\t{_fmt(corners[i, ci, 0])}\t{_fmt(corners[i, ci, 1])}\t")
        lines.append("")
    lines += ["End of Keyframe Data", ""]
    return "\n".join(lines)
