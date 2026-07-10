"""Export / import track data as files."""

from __future__ import annotations

from pathlib import Path

from ..platetrack.export.json_io import load_track, save_track

try:
    import folder_paths

    _OUTPUT_DIR = Path(folder_paths.get_output_directory())
except ImportError:  # outside ComfyUI
    _OUTPUT_DIR = Path("output")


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
                "format": (["platetrack_json"], {"default": "platetrack_json"}),
                "filename_prefix": ("STRING", {"default": "track"}),
            }
        }

    def export(self, track_data, format, filename_prefix):
        path = save_track(track_data, _OUTPUT_DIR / filename_prefix)
        snippet = track_data.to_json()
        return {"ui": {"text": [str(path)]}, "result": (str(path), snippet)}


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
