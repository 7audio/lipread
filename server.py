"""Local recognition server for the lip-reading PoC.

The GitHub Pages UI (or a locally served copy of web/) sends camera frames here.
Nothing leaves this machine except the browser ↔ localhost API traffic.
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from vsr.paths import SAMPLE_CLIP, SAMPLE_TRANSCRIPT, WEB_DIR, missing_assets
from vsr.pipeline import LipReader
from vsr.video import decode_image_bytes

READER: LipReader | None = None
LOAD_ERROR: str | None = None

# Pages origin plus local preview / file opens.
CORS_ORIGINS = [
    "https://7audio.github.io",
    "http://127.0.0.1:8765",
    "http://localhost:8765",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "null",
]


class PrivateNetworkMiddleware(BaseHTTPMiddleware):
    """Allow Chrome Private Network Access / local-network preflights from Pages."""

    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS" and request.headers.get(
            "access-control-request-private-network"
        ):
            origin = request.headers.get("origin", "")
            if origin in CORS_ORIGINS or origin.endswith("://7audio.github.io"):
                return Response(
                    status_code=204,
                    headers={
                        "Access-Control-Allow-Origin": origin,
                        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                        "Access-Control-Allow-Headers": request.headers.get(
                            "access-control-request-headers",
                            "*",
                        ),
                        "Access-Control-Allow-Private-Network": "true",
                        "Access-Control-Allow-Credentials": "true",
                        "Vary": "Origin",
                    },
                )
        response = await call_next(request)
        if request.headers.get("access-control-request-private-network") or request.headers.get(
            "access-control-request-private-network".title()
        ):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        # Also set on actual responses when Origin is the Pages site.
        origin = request.headers.get("origin")
        if origin in CORS_ORIGINS:
            response.headers.setdefault("Access-Control-Allow-Private-Network", "true")
        return response


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global READER, LOAD_ERROR
    missing = missing_assets()
    if missing:
        LOAD_ERROR = (
            "Model files are missing. Run `python scripts/download_assets.py` "
            "and restart the server."
        )
    else:
        try:
            READER = LipReader()
            LOAD_ERROR = None
        except Exception as exc:  # pragma: no cover - startup diagnostics
            LOAD_ERROR = str(exc)
            READER = None
    yield
    if READER is not None:
        READER.close()


app = FastAPI(title="Lip-reading PoC", lifespan=lifespan)
# CORS first, then Private Network wrapper last so it is the outermost layer and
# can answer Chrome's Access-Control-Request-Private-Network preflights.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(PrivateNetworkMiddleware)
# /static/... keeps the original local layout; root-level files match the
# relative ./ paths used by the GitHub Pages copy of web/index.html.
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def require_reader() -> LipReader:
    if READER is None:
        raise HTTPException(status_code=503, detail=LOAD_ERROR or "Model is not loaded.")
    return READER


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/app.js")
def app_js():
    return FileResponse(WEB_DIR / "app.js", media_type="text/javascript")


@app.get("/styles.css")
def styles_css():
    return FileResponse(WEB_DIR / "styles.css", media_type="text/css")


@app.get("/favicon.svg")
def favicon():
    return FileResponse(WEB_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/api/status")
def status():
    return {
        "model_loaded": READER is not None,
        "error": LOAD_ERROR,
        "model": "Auto-AVSR LRS3 visual-only, int8 ONNX CTC",
        "language": "en",
        "uses_audio": False,
        "sample_available": SAMPLE_CLIP.exists(),
        "sample_transcript": SAMPLE_TRANSCRIPT if SAMPLE_CLIP.exists() else None,
    }


@app.post("/api/detect")
async def detect(frame: UploadFile = File(...)):
    reader = require_reader()
    payload = await frame.read()
    try:
        image = decode_image_bytes(payload)
        return reader.detect_face(image)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/recognize")
async def recognize(frames: list[UploadFile] = File(...)):
    reader = require_reader()
    if not frames:
        raise HTTPException(status_code=400, detail="No frames were uploaded.")
    decoded = []
    try:
        for item in frames:
            decoded.append(decode_image_bytes(await item.read()))
        result = reader.recognize_frames(decoded, fps=25.0)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _result_payload(result)


@app.post("/api/recognize-sample")
def recognize_sample():
    reader = require_reader()
    if not SAMPLE_CLIP.exists():
        raise HTTPException(status_code=404, detail="Sample clip is not available.")
    try:
        result = reader.recognize_video(SAMPLE_CLIP)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = _result_payload(result)
    payload["known_transcript"] = SAMPLE_TRANSCRIPT
    payload["source"] = (
        "LRS3 test clip SSzRfSJTNW4/00001, audio removed. "
        "Public demo video from the LipVoicer project page."
    )
    return payload


def _result_payload(result) -> dict:
    payload = result.to_dict()
    if result.mouth_preview_png:
        payload["mouth_preview"] = (
            "data:image/png;base64," + base64.b64encode(result.mouth_preview_png).decode("ascii")
        )
    return payload


@app.exception_handler(HTTPException)
async def http_error(_request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8765, reload=False)
