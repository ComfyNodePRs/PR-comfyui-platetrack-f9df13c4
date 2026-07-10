"""In-process cache of scrub preview frames, keyed by node id.

The tracker node encodes clean (un-annotated) <=640px JPEGs and stores them
here; the `/platetrack/frame` route serves them back to the editor widget so it
can scrub without re-running anything. Pure stdlib on purpose — no cv2, aiohttp
or torch — so it imports cleanly in tests and outside ComfyUI.

LRU over whole shots (one entry per node id). A 300-frame 640px shot is a few
MB of JPEG, so a couple of shots is cheap; older nodes evict first.
"""

from __future__ import annotations

import threading
from collections import OrderedDict


class FrameCache:
    def __init__(self, max_shots: int = 2):
        self._shots: "OrderedDict[str, list[bytes]]" = OrderedDict()
        self._max = max_shots
        self._lock = threading.Lock()

    def put(self, node_id, frames: list[bytes]) -> None:
        key = str(node_id)
        with self._lock:
            self._shots[key] = frames
            self._shots.move_to_end(key)
            while len(self._shots) > self._max:
                self._shots.popitem(last=False)

    def get(self, node_id, i: int) -> bytes | None:
        key = str(node_id)
        with self._lock:
            frames = self._shots.get(key)
            if frames is None or not (0 <= i < len(frames)):
                return None
            self._shots.move_to_end(key)
            return frames[i]

    def count(self, node_id) -> int:
        with self._lock:
            frames = self._shots.get(str(node_id))
            return len(frames) if frames is not None else 0

    def clear(self) -> None:
        with self._lock:
            self._shots.clear()


# Process-wide singleton shared between the tracker node (writer) and the
# aiohttp route (reader); ComfyUI runs both in one process.
FRAME_CACHE = FrameCache()
