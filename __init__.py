"""
ComfyUI Asset Inspector — Frontend-only hover metadata popover with a lightweight
server-side metadata route (zero custom nodes registered).
"""

import os
from pathlib import Path

from .metadata_extractor import extract_file_metadata

WEB_DIRECTORY = "./web"
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["WEB_DIRECTORY", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

ALLOWED_TYPES = {"output", "input", "temp"}


def _register_routes() -> None:
    try:
        from aiohttp import web
        import folder_paths
        from server import PromptServer
    except ImportError:
        # Running outside ComfyUI (e.g. unit tests)
        return

    routes = PromptServer.instance.routes

    @routes.get("/asset-inspector/metadata")
    async def get_asset_metadata(request: web.Request) -> web.Response:
        filename = request.rel_url.query.get("filename", "").strip()
        subfolder = request.rel_url.query.get("subfolder", "").strip()
        file_type = request.rel_url.query.get("type", "output").strip().lower()

        if not filename or file_type not in ALLOWED_TYPES:
            return web.json_response({"has_metadata": False, "error": "invalid_params"}, status=400)

        base_dir = folder_paths.get_directory_by_type(file_type)
        if not base_dir:
            return web.json_response({"has_metadata": False, "error": "invalid_type"}, status=400)

        base_real = os.path.realpath(base_dir)
        target_real = os.path.realpath(os.path.join(base_real, subfolder, filename))

        # Prevent directory traversal outside ComfyUI's output/input/temp folder
        if target_real != base_real and not target_real.startswith(base_real + os.sep):
            return web.json_response({"has_metadata": False, "error": "forbidden"}, status=403)

        if not Path(target_real).is_file():
            return web.json_response({"has_metadata": False, "error": "not_found"}, status=404)

        try:
            summary = extract_file_metadata(target_real)
            return web.json_response(summary)
        except Exception as exc:
            return web.json_response({"has_metadata": False, "error": str(exc)}, status=500)


_register_routes()
