"""Fase 7 – web-API (FastAPI).

    chseed-serve --config configs/default.yaml [--host 0.0.0.0] [--port 8000]

GET  /                                    → static/index.html (engelsk UI)
GET  /api/health                          → {"status", "model" (router-hash), "specialists", "device"}
GET  /api/items                           → [{"id", "name", "kind", "views", "available"}] – alle skins;
                                            available = der findes en trænet specialist
POST /api/predict                         → multipart: file (påkrævet .jpg/.jpeg/.png), crop (valgfri JSON
                                            {x,y,w,h}), item (valgfrit skin-id: brug den specialist direkte
                                            i stedet for routeren)
GET  /api/reference/{item}/{view}/{seed}  → WebP fra artifacts/refs/<item>/ (transparent baggrund)
Router og specialister loades ved startup; inferens kører i threadpool med én lock (i Predictor).
Fejlbeskeder er på engelsk og vises direkte i UI'et.
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from chseed.config import Config, load_config
from chseed.web.validation import UploadError, check_extension, check_size, decode_image

STATIC = Path(__file__).parent / "static"
VIEWS = ("front", "back", "top")
MULTIPART_OVERHEAD = 64 * 1024


def err(status: int, msg: str) -> JSONResponse:
    return JSONResponse({"error": msg}, status_code=status)


class BodyLimit:
    """ASGI-middleware: afvis uploads til /api/predict, der er for store, allerede under streaming."""

    class _TooLarge(Exception):
        pass

    def __init__(self, app, max_bytes: int, path: str = "/api/predict"):
        self.app, self.max_bytes, self.path = app, max_bytes, path

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != self.path:
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers") or [])
        cl = headers.get(b"content-length")
        mb = (self.max_bytes - MULTIPART_OVERHEAD) / 2**20
        msg = f"The file is too large. The maximum size is {mb:g} MB."
        if cl is not None and cl.isdigit() and int(cl) > self.max_bytes:
            return await err(413, msg)(scope, receive, send)
        total, started = 0, False

        async def limited_receive():
            nonlocal total
            m = await receive()
            if m["type"] == "http.request":
                total += len(m.get("body", b""))
                if total > self.max_bytes:
                    raise BodyLimit._TooLarge()
            return m

        async def tracking_send(m):
            nonlocal started
            if m["type"] == "http.response.start":
                started = True
            await send(m)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except BodyLimit._TooLarge:
            if not started:
                await err(413, msg)(scope, receive, send)


class RateLimiter:
    def __init__(self, per_min: int):
        self.per_min = per_min
        self.hits: dict[str, deque] = defaultdict(deque)

    def allow(self, ip: str) -> bool:
        if self.per_min <= 0:
            return True
        now = time.monotonic()
        q = self.hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_min:
            return False
        q.append(now)
        return True


def parse_crop(crop: str | None) -> tuple[int, int, int, int] | None:
    if not crop:
        return None
    try:
        d = json.loads(crop)
        box = tuple(int(round(float(d[k]))) for k in ("x", "y", "w", "h"))
    except Exception:
        raise UploadError(400, 'Invalid crop. Expected JSON like {"x":0,"y":0,"w":100,"h":100}.')
    if box[2] < 2 or box[3] < 2:
        raise UploadError(400, "The crop is too small.")
    return box


def create_app(cfg: Config, predictor_factory=None) -> FastAPI:
    """predictor_factory: callable → objekt med .predict(rgb, crop, item), .items, .ckpt_hash, .device,
    .n_specialists (dummy i tests)."""
    web = cfg.web
    state: dict = {}

    def default_factory():
        from chseed.retrieval.predict import Predictor
        return Predictor(cfg)

    @asynccontextmanager
    async def lifespan(app):
        p = (predictor_factory or default_factory)()
        if hasattr(p, "warmup"):
            await run_in_threadpool(p.warmup)
        state["predictor"] = p
        yield
        state.clear()

    app = FastAPI(title="CS2 Case Hardened Pattern Finder", lifespan=lifespan)
    if web.cors_origins:
        from fastapi.middleware.cors import CORSMiddleware
        app.add_middleware(CORSMiddleware, allow_origins=web.cors_origins, allow_methods=["GET", "POST"])
    app.add_middleware(BodyLimit, max_bytes=int(web.max_upload_mb * 2**20) + MULTIPART_OVERHEAD)
    limiter = RateLimiter(web.rate_limit_per_min)
    refs = cfg.artifacts / "refs"

    @app.exception_handler(UploadError)
    async def _upload_error(request, exc: UploadError):
        return err(exc.status, exc.message)

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    async def health():
        p = state["predictor"]
        return {"status": "ok", "model": p.ckpt_hash, "specialists": p.n_specialists,
                "device": "cuda" if str(p.device).startswith("cuda") else "cpu"}

    @app.get("/api/items")
    async def items():
        return state["predictor"].items

    @app.post("/api/predict")
    async def predict(request: Request, file: UploadFile | None = File(None), crop: str | None = Form(None),
                      item: str | None = Form(None)):
        if file is None:
            raise UploadError(400, "No file was sent. Choose an image and try again.")
        ip = request.client.host if request.client else "?"
        if not limiter.allow(ip):
            return err(429, "Too many requests. Please wait a moment and try again.")
        item = item or None
        if item is not None:
            known = {i["id"]: i for i in state["predictor"].items}
            if item not in known:
                raise UploadError(400, "Unknown skin. Choose one from the list.")
            if not known[item].get("available", True):
                raise UploadError(400, f"There is no specialist model for {known[item]['name']} yet. "
                                       "Choose another one or use Auto.")
        check_extension(file.filename)
        data = await file.read()
        check_size(len(data), web)
        box = parse_crop(crop)
        rgb = decode_image(data, web)
        if box is not None:
            x, y, w, h = box
            if x >= rgb.shape[1] or y >= rgb.shape[0] or x + w <= 0 or y + h <= 0:
                raise UploadError(400, "The crop lies outside the image.")
        if web.save_uploads:
            up = cfg.artifacts / "uploads"
            up.mkdir(parents=True, exist_ok=True)
            ext = Path(file.filename or "").suffix.lower()
            (up / f"{uuid.uuid4().hex}{ext}").write_bytes(data)
        return await run_in_threadpool(state["predictor"].predict, rgb, box, item)

    @app.get("/api/reference/{item}/{view}/{seed}")
    async def reference(item: str, view: str, seed: int):
        if item not in {i["id"] for i in state["predictor"].items}:
            return err(404, "Unknown skin.")
        if view not in VIEWS:
            return err(404, "Unknown view. Use front, back or top.")
        p = refs / item / view / f"seed_{seed}.webp"
        if not p.is_file():
            return err(404, "The reference image does not exist.")
        return FileResponse(p, media_type="image/webp", headers={"Cache-Control": "public, max-age=86400"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Start web-serveren")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    import uvicorn
    uvicorn.run(create_app(load_config(args.config)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
