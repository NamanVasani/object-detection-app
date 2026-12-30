"""The public photo check website: one page and one endpoint. Photos are never written to disk or kept.

    python -m photo.server          # http://127.0.0.1:8198
"""
import asyncio
import os
from pathlib import Path

MAX_PIXELS = 40_000_000
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(MAX_PIXELS)  # the decoder's own limit; must be set before cv2 loads

import cv2  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
import numpy as np  # noqa: E402

from . import names  # noqa: E402
from .engine import PhotoCheck  # noqa: E402

WEB = Path(__file__).resolve().parent / "web"
MAX_BYTES = 4 * 1024 * 1024  # the free host refuses more than 4.5 MB; the page shrinks photos before sending
MAX_SIDE = 1920
CSP = ("default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; frame-ancestors 'none'; "
       "base-uri 'none'; form-action 'self'")

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
checker = PhotoCheck()
one_at_a_time = asyncio.Semaphore(1)
waiting = 0


@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.update({"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff",
                             "Referrer-Policy": "no-referrer", "Permissions-Policy": "microphone=(), geolocation=()"})
    if request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache"
    return response


def picture_size(body):
    """Width and height from the JPEG header, read before decoding so a tiny file cannot unpack into a huge one."""
    at = 2
    while at + 9 < len(body):
        if body[at] != 0xFF:
            return None
        marker = body[at + 1]
        if marker == 0xFF:
            at += 1
            continue
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(body[at + 7:at + 9], "big"), int.from_bytes(body[at + 5:at + 7], "big")
        length = int.from_bytes(body[at + 2:at + 4], "big")
        if marker < 0xC0 or 0xD0 <= marker <= 0xDA or length < 2:
            return None  # anything a normal photo does not have before its size is refused, never guessed at
        at += 2 + length
    return None


def read_photo(body):
    size = picture_size(body) if body.startswith(b"\xff\xd8") else None
    if not size or min(size) < 32 or size[0] * size[1] > MAX_PIXELS:
        return None
    try:
        image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    if image is None:
        return None
    scale = MAX_SIDE / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/options")
def options():
    return {"groups": list(names.GROUPS), "chosen": list(names.CCTV_DEFAULT)}


@app.post("/api/check")
async def check(request: Request, place: str = "everything", find: str = ""):
    global waiting
    if place not in {"traffic", "cctv", "everything"}:
        raise HTTPException(400, "Choose Traffic, Other CCTV or Everything.")
    groups = [group for group in find.split(",") if group in names.GROUPS]
    if place == "cctv" and not groups:
        raise HTTPException(400, "Choose at least one thing to find.")
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(413, "This photo is too large. Try a smaller one.")
    if waiting >= 8:
        raise HTTPException(503, "Many people are checking photos now. Try again in a minute.")
    waiting += 1
    try:
        async with one_at_a_time:
            image = await asyncio.to_thread(read_photo, bytes(body))
            if image is None:
                raise HTTPException(400, "This file could not be opened as a photo. Try a JPG or PNG.")
            found = await asyncio.to_thread(checker.check, image, place, groups)
    finally:
        waiting -= 1
    return {"width": image.shape[1], "height": image.shape[0], "found": found}


@app.exception_handler(HTTPException)
async def problem(_, exc):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


@app.get("/")
def page():
    return FileResponse(WEB / "index.html")


app.mount("/", StaticFiles(directory=WEB), name="web")


if __name__ == "__main__":
    import uvicorn
    checker.load()
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8198")))
