"""TinyASR HTTP server, C API v10. Use one worker behind an authenticated proxy."""
import ctypes as c
import json
import gzip
import re
import shutil
import tempfile
from pathlib import Path

import asyncio
import mimetypes
import os
import subprocess
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool


ptr, string, size, uint = c.c_void_p, c.c_char_p, c.c_size_t, c.c_uint32


class Engine:
    def __init__(self, root="/opt/asr"):
        base = Path(root)
        self.lib = lib = c.CDLL(str(base / "libtinyasr.so"))
        self.base = base
        self.active = None
        self.handle = None
        self.languages = {}
        html = (base / "web/index.html").read_text(encoding="utf-8")
        for model, codes in re.findall(r'file:\s*"([a-z-]+\.tzf)"[^}]*?langs:\s*(\[[^\]]+\])', html):
            if not (base / "models" / (model + ".gz")).is_file():
                raise RuntimeError(f"Missing model: {model}")
            for code in json.loads(codes):
                self.languages.setdefault(code, model)
        if not {"en", "hi", "te"}.issubset(self.languages):
            raise RuntimeError("Cannot read TinyASR language list")
        signatures = {
            "version": (uint,),
            "load_file": (ptr, string, string, string, size),
            "free": (None, ptr),
            "file_new": (ptr, ptr, string, uint, string, size),
            "file_push": (None, ptr, ptr, size),
            "file_finish": (None, ptr),
            "file_next": (string, ptr),
            "file_free": (None, ptr),
        }
        for name, (result, *args) in signatures.items():
            fn = getattr(lib, "tinyasr_" + name)
            fn.restype, fn.argtypes = result, args
        if lib.tinyasr_version() != 10:
            raise RuntimeError("Unexpected TinyASR API version")
        self.select("en")

    def select(self, lang):
        model = self.languages[lang]
        if self.active == model:
            return
        self.close()
        with tempfile.TemporaryDirectory() as tmp:
            for filename in (model, "silero_vad.onnx"):
                src = self.base / "models" / (filename + ".gz")
                with gzip.open(src, "rb") as f, (Path(tmp) / filename).open("wb") as out:
                    shutil.copyfileobj(f, out)
            error = c.create_string_buffer(1024)
            handle = self.lib.tinyasr_load_file(
                bytes(Path(tmp) / model), bytes(Path(tmp) / "silero_vad.onnx"), error, len(error))
            if not handle:
                raise RuntimeError(f"Model {lang}: {error.value!r}")
            self.handle, self.active = handle, model
        self.lib.tinyasr_file_free(self._open(lang))

    def _open(self, lang):
        error = c.create_string_buffer(1024)
        stream = self.lib.tinyasr_file_new(self.handle, lang.encode(), 0, error, len(error))
        if not stream:
            raise RuntimeError(f"Cannot start recognizer: {error.value!r}")
        return stream

    def close(self):
        if self.handle:
            self.lib.tinyasr_free(self.handle)
            self.handle = self.active = None

    def recognize(self, pcm, lang):
        if not pcm or len(pcm) % 4:
            raise ValueError("Invalid float32 audio")
        self.select(lang)
        lib, stream = self.lib, self._open(lang)
        words = []

        def drain():
            while True:
                piece = lib.tinyasr_file_next(stream)
                if piece is None:
                    return
                words.extend(json.loads(piece))

        try:
            for offset in range(0, len(pcm), 64000):
                chunk = pcm[offset:offset + 64000]
                samples = (c.c_float * (len(chunk) // 4)).from_buffer_copy(chunk)
                lib.tinyasr_file_push(stream, samples, len(samples))
                drain()
            lib.tinyasr_file_finish(stream)
            drain()
        finally:
            lib.tinyasr_file_free(stream)
        parts = []
        for word in words:
            if parts and not word.get("join", False):
                parts.append(" ")
            parts.append(word["text"])
        return {"language": lang, "text": "".join(parts), "words": words}


ROOT = Path(os.environ.get("ASR_ROOT", "/opt/asr"))
MAX_BODY = 20 * 1024 * 1024
MAX_SECONDS = 300


def decode(data):
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
        "-protocol_whitelist", "pipe", "-format_whitelist",
        "wav,mp3,flac,ogg,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2",
        "-i", "pipe:0", "-map", "0:a:0", "-t", str(MAX_SECONDS + 1),
        "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1",
    ]
    try:
        result = subprocess.run(cmd, input=data, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, timeout=30)
    except subprocess.TimeoutExpired:
        raise HTTPException(422, "Decoding timed out")
    if result.returncode or not result.stdout:
        raise HTTPException(422, "Could not read audio. Try a PCM WAV file.")
    if len(result.stdout) > MAX_SECONDS * 64000:
        raise HTTPException(413, "Recording exceeds five minutes")
    return result.stdout


@asynccontextmanager
async def lifespan(app):
    app.state.slot = asyncio.Lock()
    app.state.engine = Engine(ROOT)
    try:
        yield
    finally:
        app.state.engine.close()


app = FastAPI(title="TinyASR speech to text", version="1.0.0", lifespan=lifespan,
              docs_url=None, redoc_url=None)


@app.middleware("http")
async def access(request: Request, call_next):
    # Traefik BasicAuth protects public access. Keep this service internal.
    if request.method == "GET" and request.url.path in ("/livez", "/readyz"):
        return await call_next(request)
    if request.method == "POST":
        if request.headers.get("x-tinyasr-request") != "1":
            return JSONResponse({"detail": "Send X-TinyASR-Request: 1"}, 403)
        length = request.headers.get("content-length", "")
        if "transfer-encoding" in request.headers or not length.isascii() or not length.isdigit() or len(length) > 12:
            return JSONResponse({"detail": "Content-Length required"}, 411)
        if int(length) > MAX_BODY:
            return JSONResponse({"detail": "Request exceeds 20 MiB"}, 413)
        if app.state.slot.locked():
            return JSONResponse({"detail": "Busy, retry shortly"}, 429, {"Retry-After": "3"})
        async with app.state.slot:
            response = await call_next(request)
    else:
        response = await call_next(request)
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.get("/livez", include_in_schema=False)
@app.get("/readyz", include_in_schema=False)
async def health():
    return {"status": "ok"}


@app.get("/docs", include_in_schema=False)
async def docs():
    return get_swagger_ui_html(openapi_url="/openapi.json", title="TinyASR API",
        swagger_js_url="/assets/swagger-ui-bundle.js", swagger_css_url="/assets/swagger-ui.css",
        swagger_favicon_url="data:,", swagger_ui_parameters={"validatorUrl": None})


@app.get("/assets/{name}", include_in_schema=False)
async def assets(name: Literal["swagger-ui-bundle.js", "swagger-ui.css"]):
    from swagger_ui_bundle import swagger_ui_path
    return FileResponse(Path(swagger_ui_path) / name)


@app.post("/transcribe")
async def transcribe(file: UploadFile, language: str = "en",
                     x_tinyasr_request: str = Header("1", alias="X-TinyASR-Request")):
    """Upload one recording. Keep X-TinyASR-Request set to 1. Maximum 5 minutes and 20 MiB per request."""
    if language not in app.state.engine.languages:
        raise HTTPException(422, "Choose a single code listed at /languages")
    raw = await file.read()
    pcm = await run_in_threadpool(decode, raw)
    return await run_in_threadpool(app.state.engine.recognize, pcm, language)


@app.get("/languages")
async def languages():
    return sorted(app.state.engine.languages)


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse("/web/")


@app.get("/benchmark.html", include_in_schema=False)
async def benchmark():
    return FileResponse(ROOT / "benchmark.html")


@app.get("/benchmark.svg", include_in_schema=False)
async def chart():
    return FileResponse(ROOT / "benchmark.svg")


mimetypes.add_type("application/wasm", ".wasm")
app.mount("/web", StaticFiles(directory=ROOT / "web", html=True, check_dir=False))
app.mount("/models", StaticFiles(directory=ROOT / "models", check_dir=False))


if __name__ == "__main__":
    from swagger_ui_bundle import swagger_ui_path

    for name in ("swagger-ui-bundle.js", "swagger-ui.css"):
        assert (Path(swagger_ui_path) / name).is_file()
    for suffix in ("", "-mt", "-relaxed", "-mt-relaxed"):
        assert (Path("/opt/asr/web") / ("tinyasr" + suffix + ".wasm")).read_bytes()[:4] == b"\0asm"
    engine = Engine()
    try:
        assert len(engine.languages) >= 75
        for lang in sorted(engine.languages, key=engine.languages.get):
            engine.select(lang)
            engine.lib.tinyasr_file_free(engine._open(lang))
        for lang in ("en", "hi", "te"):
            assert isinstance(engine.recognize(bytes(64000), lang)["text"], str)
        print("Languages checked:", len(engine.languages))
    finally:
        engine.close()
