"""Production inference engine for Panini-1 — HarVa Literary & Linguistic Systems Lab (HLLS)."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict


class EngineSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model_backend: str = "auto"  # auto | openai_compat | llamacpp | transformers
    model_name: str = "hlls/Panini-1"
    gguf_filename: str = "Panini-1-Q4_K_M.gguf"
    model_dir: str = str(Path(__file__).resolve().parents[2] / "models")
    model_api_url: str = "http://127.0.0.1:8080/v1/chat/completions"
    model_api_key: str = ""
    temperature: float = 0.7
    top_p: float = 0.6
    top_k: int = 20
    repetition_penalty: float = 1.05
    max_tokens: int = 4096
    request_timeout_s: float = 120.0


@dataclass
class GenerationResult:
    text: str
    backend: str
    model: str
    latency_ms: float


class TranslationEngine:
    """Routes translation/evaluation prompts to llama.cpp (GGUF), vLLM/SGLang, or Transformers."""

    def __init__(self, settings: EngineSettings | None = None) -> None:
        self.settings = settings or EngineSettings()
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self._llama: Any = None
        self._load_lock = threading.Lock()
        self._llama_infer_lock = threading.Lock()

    def _find_local_gguf(self) -> Path | None:
        mdir = Path(self.settings.model_dir)
        if not mdir.exists():
            return None
        if self.settings.gguf_filename:
            candidate = mdir / self.settings.gguf_filename
            if candidate.is_file():
                return candidate
        ggufs = sorted(mdir.glob("*.gguf"))
        return ggufs[0] if ggufs else None

    async def _aprobe_openai_compat(self) -> bool:
        base = self.settings.model_api_url.split("/v1/")[0] + "/v1/models"
        try:
            async with httpx.AsyncClient(timeout=1.0) as client:
                r = await client.get(base)
                return r.status_code < 500
        except Exception:
            return False

    def _probe_openai_compat(self) -> bool:
        base = self.settings.model_api_url.split("/v1/")[0] + "/v1/models"
        try:
            with httpx.Client(timeout=1.0) as client:
                r = client.get(base)
                return r.status_code < 500
        except Exception:
            return False

    async def aresolve_active_backend(self) -> str:
        requested = self.settings.model_backend.lower()
        if requested == "openai_compat":
            if not await self._aprobe_openai_compat():
                raise RuntimeError(f"OpenAI-compatible endpoint unreachable at {self.settings.model_api_url}")
            return "openai_compat"
        if requested == "llamacpp":
            if self._find_local_gguf() is None:
                raise RuntimeError(f"No .gguf model found in {self.settings.model_dir}")
            return "llamacpp"
        if requested == "transformers":
            return "transformers"
        if requested != "auto":
            raise RuntimeError(f"Unsupported MODEL_BACKEND '{requested}'")

        if await self._aprobe_openai_compat():
            return "openai_compat"
        if self._find_local_gguf() is not None:
            return "llamacpp"
        raise RuntimeError(
            "No live inference backend available. Place a .gguf model in models/ "
            "or run an OpenAI-compatible server at MODEL_API_URL."
        )

    def resolve_active_backend(self) -> str:
        requested = self.settings.model_backend.lower()
        if requested == "openai_compat":
            if not self._probe_openai_compat():
                raise RuntimeError(f"OpenAI-compatible endpoint unreachable at {self.settings.model_api_url}")
            return "openai_compat"
        if requested == "llamacpp":
            if self._find_local_gguf() is None:
                raise RuntimeError(f"No .gguf model found in {self.settings.model_dir}")
            return "llamacpp"
        if requested == "transformers":
            return "transformers"
        if requested != "auto":
            raise RuntimeError(f"Unsupported MODEL_BACKEND '{requested}'")

        if self._probe_openai_compat():
            return "openai_compat"
        if self._find_local_gguf() is not None:
            return "llamacpp"
        raise RuntimeError(
            "No live inference backend available. Place a .gguf model in models/ "
            "or run an OpenAI-compatible server at MODEL_API_URL."
        )

    def get_model_status(self) -> dict[str, Any]:
        gguf = self._find_local_gguf()
        try:
            active = self.resolve_active_backend()
            ready = True
        except RuntimeError:
            active = "unconfigured"
            ready = False
        return {
            "ready": ready,
            "configured_backend": self.settings.model_backend,
            "active_backend": active,
            "model_name": gguf.name if gguf else self.settings.model_name,
            "local_gguf": str(gguf) if gguf else None,
        }

    def _ensure_llamacpp_loaded(self) -> None:
        if self._llama is not None:
            return
        with self._load_lock:
            if self._llama is not None:
                return
            from llama_cpp import Llama

            gguf_path = self._find_local_gguf()
            if gguf_path is None:
                raise FileNotFoundError(f"No .gguf model found in {self.settings.model_dir}")
            self._llama = Llama(
                model_path=str(gguf_path),
                n_ctx=8192,
                n_gpu_layers=-1,
                verbose=False,
            )

    def _run_llamacpp_sync(self, messages: list[dict[str, str]]) -> str:
        self._ensure_llamacpp_loaded()
        with self._llama_infer_lock:
            out = self._llama.create_chat_completion(
                messages=messages,
                temperature=self.settings.temperature,
                top_p=self.settings.top_p,
                top_k=self.settings.top_k,
                repeat_penalty=self.settings.repetition_penalty,
                max_tokens=self.settings.max_tokens,
            )
        return out["choices"][0]["message"]["content"].strip()

    def _ensure_hf_loaded(self) -> None:
        if self._hf_model is not None and self._hf_tokenizer is not None:
            return
        with self._load_lock:
            if self._hf_model is not None and self._hf_tokenizer is not None:
                return
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._hf_tokenizer = AutoTokenizer.from_pretrained(
                self.settings.model_name, trust_remote_code=True
            )
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                self.settings.model_name,
                dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
                trust_remote_code=True,
            )
            self._hf_model.eval()

    def _run_hf_sync(self, messages: list[dict[str, str]]) -> str:
        import torch

        self._ensure_hf_loaded()
        inputs = self._hf_tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._hf_model.device)
        with torch.no_grad():
            outputs = self._hf_model.generate(
                **inputs,
                max_new_tokens=self.settings.max_tokens,
                temperature=self.settings.temperature,
                top_p=self.settings.top_p,
                top_k=self.settings.top_k,
                repetition_penalty=self.settings.repetition_penalty,
                do_sample=True,
            )
        return self._hf_tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True
        ).strip()

    async def generate(self, prompt: str, *, system_prompt: str | None = None) -> GenerationResult:
        t0 = time.perf_counter()
        backend = await self.aresolve_active_backend()
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if backend == "openai_compat":
            headers = {"Content-Type": "application/json"}
            if self.settings.model_api_key:
                headers["Authorization"] = f"Bearer {self.settings.model_api_key}"

            payload = {
                "model": self.settings.model_name,
                "messages": messages,
                "temperature": self.settings.temperature,
                "top_p": self.settings.top_p,
                "max_tokens": self.settings.max_tokens,
            }
            async with httpx.AsyncClient(timeout=self.settings.request_timeout_s) as client:
                resp = await client.post(self.settings.model_api_url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            content = data["choices"][0]["message"]["content"].strip()
            return GenerationResult(
                text=content,
                backend="openai_compat",
                model=self.settings.model_name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if backend == "llamacpp":
            content = await asyncio.to_thread(self._run_llamacpp_sync, messages)
            gguf = self._find_local_gguf()
            return GenerationResult(
                text=content,
                backend="llamacpp",
                model=gguf.name if gguf else self.settings.model_name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if backend == "transformers":
            text = await asyncio.to_thread(self._run_hf_sync, messages)
            return GenerationResult(
                text=text,
                backend="transformers",
                model=self.settings.model_name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        raise RuntimeError(f"Unsupported backend '{backend}'")
