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
    from .nodes.nodes_face import PlateTrackFace
    from .nodes.nodes_mask import PlateTrackMaskPropagate, PlateTrackMaskPropagateCutie
    from .nodes.nodes_track import PlateTrackPlanar, PlateTrackPoints

    # Register the editor's scrub route on ComfyUI's aiohttp app. Guarded so a
    # missing PromptServer (unusual embeddings) degrades to nodes-without-widget
    # rather than failing the whole pack import.
    try:
        from .server import routes  # noqa: F401
    except Exception as e:  # pragma: no cover - depends on host server
        print(f"[comfyui-platetrack] editor route not registered: {e}")

    NODE_CLASS_MAPPINGS.update(
        {
            "PlateTrackPlanar": PlateTrackPlanar,
            "PlateTrackPoints": PlateTrackPoints,
            "PlateTrackStabilize": PlateTrackStabilize,
            "PlateTrackDestabilize": PlateTrackDestabilize,
            "PlateTrackCornerPin": PlateTrackCornerPin,
            "PlateTrackToMask": PlateTrackToMask,
            "PlateTrackToTransform": PlateTrackToTransform,
            "PlateTrackMaskPropagate": PlateTrackMaskPropagate,
            "PlateTrackMaskPropagateCutie": PlateTrackMaskPropagateCutie,
            "PlateTrackFace": PlateTrackFace,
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
            "PlateTrackMaskPropagate": "Mask Propagate",
            "PlateTrackMaskPropagateCutie": "Mask Propagate (Cutie)",
            "PlateTrackFace": "Face Track",
            "PlateTrackExport": "Export Track",
            "PlateTrackImport": "Import Track",
        }
    )

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
