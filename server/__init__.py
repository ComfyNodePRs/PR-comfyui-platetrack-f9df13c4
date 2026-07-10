"""Server-side glue for the correctable editor widget (M2).

Kept import-light: `frame_cache` is pure stdlib (safe to import in tests and
outside ComfyUI); `routes` pulls in aiohttp + ComfyUI's PromptServer and is
imported only from the package __init__ when running inside ComfyUI.
"""
