"""FastAPI production backend for Panini Studio (Panini-1) — HarVa Literary & Linguistic Systems Lab (HLLS)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.engine import TranslationEngine
from app.languages import SUPPORTED_LANGUAGES, get_language
from app.middleware import RateLimitAndTraceMiddleware
from app.prompts import TranslationMode, build_translation_prompt
from app.storage import TranslationStore

logger = logging.getLogger("panini")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from transrubric_prompts import build_translation_evaluation_messages  # noqa: E402

app = FastAPI(
    title="Panini API",
    description="Production Indian-language translation studio powered by Panini-1 — HarVa Literary & Linguistic Systems Lab (HLLS)",
    version="1.0.0",
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:8000").split(",")
    if origin.strip()
]

app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(RateLimitAndTraceMiddleware, rpm=int(os.getenv("RATE_LIMIT_RPM", "120")))
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

engine = TranslationEngine()
store = TranslationStore(Path(os.getenv("DB_PATH", str(PROJECT_ROOT / "data" / "panini.db"))))


class GlossaryEntry(BaseModel):
    source: str = Field(..., min_length=1, max_length=200)
    target: str = Field(..., min_length=1, max_length=200)


class TranslateRequest(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=16000)
    source_lang: str = Field(default="en")
    target_lang: str = Field(default="hi")
    mode: TranslationMode = Field(default="default")
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    target_style: str | None = Field(default=None, max_length=200)
    preferences: list[str] = Field(default_factory=list)
    format_type: str | None = Field(default="JSON", max_length=50)
    background_text: str | None = Field(default=None, max_length=4000)
    use_cache: bool = Field(default=True)

    @field_validator("source_lang", "target_lang")
    @classmethod
    def validate_lang(cls, v: str) -> str:
        get_language(v)
        return v


class TranslateResponse(BaseModel):
    translated_text: str
    source_lang: str
    target_lang: str
    mode: TranslationMode
    prompt_used: str
    backend: str
    model: str
    latency_ms: float
    cached: bool = False


class BatchTranslateRequest(BaseModel):
    items: list[TranslateRequest] = Field(..., min_length=1, max_length=50)


class EvaluateRequest(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=16000)
    target_lang: str = Field(default="hi")
    candidate_translation: str = Field(..., min_length=1, max_length=16000)
    rubric: list[str] = Field(..., min_length=1, max_length=20)

    @field_validator("target_lang")
    @classmethod
    def validate_target_lang(cls, v: str) -> str:
        get_language(v)
        return v


@app.get("/api/health")
async def health() -> JSONResponse:
    gguf = engine._find_local_gguf()
    try:
        active = await engine.aresolve_active_backend()
        ready = True
    except RuntimeError:
        active = "unconfigured"
        ready = False

    payload = {
        "status": "ok" if ready else "degraded",
        "ready": ready,
        "backend": active,
        "configured_backend": engine.settings.model_backend,
        "model": gguf.name if gguf else engine.settings.model_name,
        "local_gguf": str(gguf) if gguf else None,
        "languages_count": len(SUPPORTED_LANGUAGES),
    }
    return JSONResponse(status_code=200 if ready else 503, content=payload)


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    return {
        "engine": engine.get_model_status(),
        "telemetry": store.get_metrics(),
    }


@app.get("/api/languages")
def list_languages() -> dict[str, Any]:
    return {
        "languages": [
            {
                "code": lang.code,
                "name": lang.name,
                "native_name": lang.native_name,
                "script": lang.script,
                "rtl": lang.rtl,
            }
            for lang in SUPPORTED_LANGUAGES.values()
        ]
    }


@app.post("/api/translate", response_model=TranslateResponse)
async def translate(req: TranslateRequest) -> TranslateResponse:
    if req.source_lang == req.target_lang:
        raise HTTPException(status_code=400, detail="source_lang and target_lang must differ")

    tgt_spec = get_language(req.target_lang)
    prompt = build_translation_prompt(
        source_text=req.source_text,
        target_lang=tgt_spec.name,
        mode=req.mode,
        glossary=[(g.source, g.target) for g in req.glossary],
        target_style=req.target_style,
        preferences=req.preferences,
        format_type=req.format_type,
        background_text=req.background_text,
    )

    try:
        active_backend = await engine.aresolve_active_backend()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    cache_key = store.make_cache_key(
        source_text=req.source_text,
        source_lang=req.source_lang,
        target_lang=req.target_lang,
        mode=req.mode,
        options={
            "glossary": [g.model_dump() for g in req.glossary],
            "target_style": req.target_style,
            "preferences": req.preferences,
            "format_type": req.format_type,
            "background_text": req.background_text,
        },
        model=f"{active_backend}:{engine.settings.model_name}",
    )

    if req.use_cache:
        cached = store.get_cached(cache_key)
        if cached is not None:
            store.record_history_and_metrics(
                source_text=req.source_text,
                translated_text=cached["translated_text"],
                source_lang=req.source_lang,
                target_lang=req.target_lang,
                mode=req.mode,
                backend=cached["backend"],
                latency_ms=0.5,
                cached=True,
            )
            return TranslateResponse(
                translated_text=cached["translated_text"],
                source_lang=req.source_lang,
                target_lang=req.target_lang,
                mode=req.mode,
                prompt_used=prompt,
                backend=cached["backend"],
                model=cached["model"],
                latency_ms=0.5,
                cached=True,
            )

    try:
        res = await engine.generate(prompt)
    except Exception as exc:
        logger.exception("Inference backend error")
        raise HTTPException(status_code=502, detail="Inference backend unavailable") from exc

    if req.use_cache:
        store.put_cached(
            cache_key=cache_key,
            source_lang=req.source_lang,
            target_lang=req.target_lang,
            mode=req.mode,
            translated_text=res.text,
            model=res.model,
            backend=res.backend,
        )

    store.record_history_and_metrics(
        source_text=req.source_text,
        translated_text=res.text,
        source_lang=req.source_lang,
        target_lang=req.target_lang,
        mode=req.mode,
        backend=res.backend,
        latency_ms=round(res.latency_ms, 2),
        cached=False,
    )

    return TranslateResponse(
        translated_text=res.text,
        source_lang=req.source_lang,
        target_lang=req.target_lang,
        mode=req.mode,
        prompt_used=prompt,
        backend=res.backend,
        model=res.model,
        latency_ms=round(res.latency_ms, 2),
        cached=False,
    )


@app.post("/api/translate/batch")
async def translate_batch(req: BatchTranslateRequest) -> dict[str, Any]:
    sem = asyncio.Semaphore(4)

    async def _run_item(item: TranslateRequest) -> dict[str, Any]:
        async with sem:
            try:
                res = await translate(item)
                return res.model_dump()
            except HTTPException as exc:
                return {"error": exc.detail, "source_text": item.source_text}

    results = await asyncio.gather(*(_run_item(item) for item in req.items))
    return {"results": results, "count": len(results)}


@app.get("/api/history")
def get_history(limit: int = Query(default=30, ge=1, le=100)) -> dict[str, Any]:
    return {"history": store.get_history(limit)}


@app.delete("/api/history")
def clear_history() -> dict[str, str]:
    store.clear_history()
    return {"status": "cleared"}


@app.post("/api/evaluate")
async def evaluate_translation(req: EvaluateRequest) -> dict[str, Any]:
    tgt_spec = get_language(req.target_lang)
    task_prompt = build_translation_prompt(
        source_text=req.source_text,
        target_lang=tgt_spec.name,
        mode="default",
    )
    messages = build_translation_evaluation_messages(
        task_prompt=task_prompt,
        candidate_response=req.candidate_translation,
        rubric=req.rubric,
        response_id="web-eval-1",
    )
    try:
        res = await engine.generate(messages[1]["content"], system_prompt=messages[0]["content"])
    except Exception as exc:
        logger.exception("Evaluation backend error")
        raise HTTPException(status_code=502, detail="Evaluation backend unavailable") from exc

    try:
        parsed = json.loads(res.text)
    except json.JSONDecodeError:
        parsed = {"raw_response": res.text}
    return {"evaluation": parsed, "latency_ms": round(res.latency_ms, 2)}


@app.get("/api/eval-samples")
def get_eval_samples(limit: int = Query(default=10, ge=1, le=50)) -> dict[str, Any]:
    eval_file = PROJECT_ROOT / "data" / "eval" / "indic_flores_33langs_rubric.jsonl"
    if not eval_file.exists():
        return {"samples": []}
    samples = []
    with eval_file.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            samples.append(json.loads(line))
    return {"samples": samples}
