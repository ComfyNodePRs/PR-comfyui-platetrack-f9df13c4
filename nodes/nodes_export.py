"""Export / import track data as files."""

from __future__ import annotations

from pathlib import Path

from ..platetrack.export.ae import to_ae_cornerpin
from ..platetrack.export.json_io import load_track, save_track
from ..platetrack.export.nuke import to_nuke_cornerpin

try:
    import folder_paths

    _OUTPUT_DIR = Path(folder_paths.get_output_directory())
except ImportError:  # outside ComfyUI
    _OUTPUT_DIR = Path("output")

FORMATS = ["platetrack_json", "nuke_cornerpin", "ae_cornerpin"]


class PlateTrackExport:
    CATEGORY = "PlateTrack"
    FUNCTION = "export"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("path", "snippet")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "track_data": ("PLATETRACK_DATA",),
                "format": (FORMATS, {"default": "platetrack_json"}),
                "filename_prefix": ("STRING", {"default": "track"}),
            },
            # Optional so pre-M4 workflows/API prompts stay valid.
            "optional": {
                # Nuke curves start at this frame (Nuke scripts are 1-based).
                "start_frame": ("INT", {"default": 1, "min": 0, "max": 1_000_000}),
                # AE keyframe-data header only; keyframes themselves are per frame.
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001}),
            },
        }

    def export(self, track_data, format, filename_prefix, start_frame=1, fps=24.0):
        if format == "nuke_cornerpin":
            snippet = to_nuke_cornerpin(track_data, start_frame=start_frame)
            path = _OUTPUT_DIR / f"{filename_prefix}_cornerpin.nk"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(snippet)
        elif format == "ae_cornerpin":
            snippet = to_ae_cornerpin(track_data, fps=fps)
            path = _OUTPUT_DIR / f"{filename_prefix}_ae_keyframes.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(snippet)
        else:
            path = save_track(track_data, _OUTPUT_DIR / filename_prefix)
            snippet = track_data.to_json()
        # Surface the full snippet so it can be copied straight off the node
        # (AE import is literally clipboard-paste onto the layer).
        return {"ui": {"text": [str(path), snippet]}, "result": (str(path), snippet)}


class PlateTrackImport:
    CATEGORY = "PlateTrack"
    FUNCTION = "load"
    RETURN_TYPES = ("PLATETRACK_DATA",)
    RETURN_NAMES = ("track_data",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"path": ("STRING", {"default": ""})}}

    @classmethod
    def IS_CHANGED(cls, path):
        p = Path(path)
        return p.stat().st_mtime if p.exists() else float("nan")

    def load(self, path):
        return (load_track(path),)
