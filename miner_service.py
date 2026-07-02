from __future__ import annotations

import io
import json
import threading
import zipfile
from dataclasses import dataclass
from enum import StrEnum

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from generator import build_module

SERVICE_NAME = "gen404-model-v4"
MODEL_FAMILY = "relief-grid"


class PromptItem(BaseModel):
    stem: str
    image_url: str


class GenerateRequest(BaseModel):
    prompts: list[PromptItem]
    seed: int


class JobStatus(StrEnum):
    READY = "ready"
    RUNNING = "generating"
    DONE = "complete"


@dataclass
class JobState:
    status: JobStatus = JobStatus.READY
    signature: tuple[str, ...] = ()
    progress: int = 0
    total: int = 0
    results: dict[str, str] | None = None
    failures: dict[str, str] | None = None


app = FastAPI(title=SERVICE_NAME)
state = JobState()
lock = threading.Lock()


def _request_signature(req: GenerateRequest) -> tuple[str, ...]:
    return tuple(sorted(item.stem for item in req.prompts))


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"ok": True})


@app.get("/status")
def status(replacements_remaining: int = 0) -> JSONResponse:
    with lock:
        return JSONResponse(
            {
                "status": state.status,
                "progress": state.progress if state.status == JobStatus.RUNNING else None,
                "total": state.total if state.status == JobStatus.RUNNING else None,
                "payload": {
                    "model": MODEL_FAMILY,
                    "replacements_remaining": replacements_remaining,
                },
            }
        )


@app.post("/generate")
def generate(req: GenerateRequest) -> JSONResponse:
    signature = _request_signature(req)
    with lock:
        if state.status == JobStatus.RUNNING:
            if signature == state.signature:
                return JSONResponse({"accepted": state.total})
            raise HTTPException(status_code=409, detail={"detail": "Cannot accept batch", "current_status": state.status})
        state.status = JobStatus.RUNNING
        state.signature = signature
        state.progress = 0
        state.total = len(req.prompts)
        state.results = {}
        state.failures = {}

    for item in req.prompts:
        try:
            module = build_module(stem=item.stem, image_url=item.image_url, seed=req.seed)
            with lock:
                assert state.results is not None
                state.results[f"{item.stem}.js"] = module
        except Exception as exc:
            with lock:
                assert state.failures is not None
                state.failures[item.stem] = str(exc)
        finally:
            with lock:
                state.progress += 1

    with lock:
        state.status = JobStatus.DONE
    return JSONResponse({"accepted": len(req.prompts)})


@app.get("/results")
def results() -> StreamingResponse:
    with lock:
        if state.status != JobStatus.DONE:
            raise HTTPException(status_code=409, detail={"detail": "Results not ready", "current_status": state.status})
        payload = dict(state.results or {})
        failures = dict(state.failures or {})

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in payload.items():
            zf.writestr(name, content)
        if failures:
            zf.writestr("_failed.json", json.dumps(failures, indent=2))
    archive.seek(0)
    return StreamingResponse(iter([archive.getvalue()]), media_type="application/zip")
