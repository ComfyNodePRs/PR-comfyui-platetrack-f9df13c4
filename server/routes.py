"""HTTP routes backing the editor widget.

`GET /platetrack/frame?node=<unique_id>&i=<frame>` serves the cached clean JPEG
for that node/frame so the widget can scrub. Importing this module registers the
route on ComfyUI's shared aiohttp app; it is imported once from the package
__init__ while running inside ComfyUI.
"""

from __future__ import annotations

from aiohttp import web
from server import PromptServer  # ComfyUI's top-level server module

from .frame_cache import FRAME_CACHE


@PromptServer.instance.routes.get("/platetrack/frame")
async def platetrack_frame(request: web.Request) -> web.Response:
    node = request.query.get("node")
    if node is None:
        return web.Response(status=400, text="missing 'node'")
    try:
        i = int(request.query.get("i", "0"))
    except (TypeError, ValueError):
        return web.Response(status=400, text="bad frame index")

    data = FRAME_CACHE.get(node, i)
    if data is None:
        return web.Response(status=404, text="frame not cached; queue the tracker first")
    # Clean frames are stable per source, but a re-track may change the source;
    # the widget cache-busts with a &v=<token> so no-store is enough here.
    return web.Response(
        body=data,
        content_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )
