"""FastAPI entry point.

Run from the backend/ folder:
    uvicorn app.main:app --reload --port 8000
Then open http://127.0.0.1:8000 (serves the prebuilt frontend from frontend/dist).
"""

import json
import math

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import config
from app.api.routes import router


def _clean(o):
    """Replace NaN/inf with None so responses are valid JSON."""
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):          # numpy scalar
        return _clean(o.item())
    return o


class SafeJSONResponse(JSONResponse):
    def render(self, content):
        return json.dumps(_clean(content), ensure_ascii=False, allow_nan=False).encode("utf-8")


app = FastAPI(title="Post-Stroke Multimodal Movement Analysis",
              default_response_class=SafeJSONResponse)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(router)


@app.middleware("http")
async def no_stale_pages(request, call_next):
    """Make the browser re-check the website files on every visit, so a new version
    shows up straight away instead of an old cached copy."""
    response = await call_next(request)
    if not request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response

# real task videos (optional): put T1.mp4 ... T6.mp4 in the project's videos/ folder
VIDEOS = config.PROJECT_DIR / "videos"
VIDEOS.mkdir(exist_ok=True)
app.mount("/videos", StaticFiles(directory=VIDEOS), name="videos")

if (config.FRONTEND_DIST / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=config.FRONTEND_DIST / "assets"), name="assets")

    @app.get("/")
    def index():
        return FileResponse(config.FRONTEND_DIST / "index.html")
