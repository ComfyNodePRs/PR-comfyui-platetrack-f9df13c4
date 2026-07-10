"""comfyui-platetrack: VFX-grade 2D tracking nodes for ComfyUI.

Classical OpenCV core (CPU-friendly): planar/point tracking, stabilize/
destabilize round-trips, corner-pin compositing, mask propagation, and
track data export.
"""

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}
WEB_DIRECTORY = "./web"

# Node registration requires package context (relative imports). When this
# file is imported bare — e.g. pytest collecting the repo root — skip it.
if __package__:
    try:
        import cv2  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "comfyui-platetrack needs OpenCV. Install with:\n"
            "  pip install -r custom_nodes/comfyui-platetrack/requirements.txt\n"
            "(skip if you already have opencv-python installed — do not install "
            "both opencv-python and opencv-python-headless)"
        ) from e

    from .nodes.nodes_apply import (
        PlateTrackCornerPin,
        PlateTrackDestabilize,
        PlateTrackStabilize,
        PlateTrackToMask,
        PlateTrackToTransform,
    )
    from .nodes.nodes_export import PlateTrackExport, PlateTrackImport
    from .nodes.nodes_track import PlateTrackPlanar, PlateTrackPoints

    NODE_CLASS_MAPPINGS.update(
        {
            "PlateTrackPlanar": PlateTrackPlanar,
            "PlateTrackPoints": PlateTrackPoints,
            "PlateTrackStabilize": PlateTrackStabilize,
            "PlateTrackDestabilize": PlateTrackDestabilize,
            "PlateTrackCornerPin": PlateTrackCornerPin,
            "PlateTrackToMask": PlateTrackToMask,
            "PlateTrackToTransform": PlateTrackToTransform,
            "PlateTrackExport": PlateTrackExport,
            "PlateTrackImport": PlateTrackImport,
        }
    )
    NODE_DISPLAY_NAME_MAPPINGS.update(
        {
            "PlateTrackPlanar": "Planar Track",
            "PlateTrackPoints": "Point Track (1-4)",
            "PlateTrackStabilize": "Track Stabilize",
            "PlateTrackDestabilize": "Track Destabilize",
            "PlateTrackCornerPin": "Corner Pin Composite",
            "PlateTrackToMask": "Track to Mask",
            "PlateTrackToTransform": "Track to Transform",
            "PlateTrackExport": "Export Track",
            "PlateTrackImport": "Import Track",
        }
    )

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
