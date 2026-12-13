# e:\PaniniEval\Panini-1\benchmark\adapters\panini.py
"""Panini-1 adapter using official llama-server.exe (CUDA) + HLLS prompt builders."""

from __future__ import annotations

import atexit
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT.parent / "tools" / "llama-cpp-vk"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.languages import SUPPORTED_LANGUAGES  # noqa: E402
from backend.app.prompts import TranslationMode, build_translation_prompt  # noqa: E402

FLORES_TO_PANINI = {
    "eng_Latn": "en",
    "hin_Deva": "hi",
    "ben_Beng": "bn",
    "tam_Taml": "ta",
    "tel_Telu": "te",
    "mar_Deva": "mr",
    "guj_Gujr": "gu",
    "urd_Arab": "ur",
    "pan_Guru": "pa",
    "kan_Knda": "kn",
    "mal_Mlym": "ml",
    "ory_Orya": "or",
    "asm_Beng": "as",
    "snd_Arab": "sd",
    "san_Deva": "sa",
}


class PaniniAdapter:
    def __init__(
        self,
        gguf_path: str | Path | None = None,
        port: int = 8081,
        n_gpu_layers: int = 0,
        n_ctx: int = 2048,
        deterministic: bool = True,
        max_tokens: int = 512,
        system_prompt: str | None = None,
    ) -> None:
        if gguf_path is None:
            gguf_path = REPO_ROOT / "models" / "Panini-1-Q4_K_M.gguf"
        self.gguf_path = Path(gguf_path)
        if not self.gguf_path.is_file():
            raise FileNotFoundError(f"GGUF not found: {self.gguf_path}")

        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.deterministic = deterministic
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.session = requests.Session()
        self._proc: subprocess.Popen[str] | None = None

        if not self._is_healthy():
            server_exe = TOOLS_DIR / "llama-server.exe"
            if not server_exe.is_file():
                raise FileNotFoundError(f"llama-server.exe not found at {server_exe}")
            cmd = [
                str(server_exe),
                "-m", str(self.gguf_path),
                "--port", str(port),
                "--host", "127.0.0.1",
                "-c", str(n_ctx),
                "-ngl", str(n_gpu_layers),
                "-dev", "none",
                "-fa", "off",
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            atexit.register(self.close)
            deadline = time.time() + 60.0
            while time.time() < deadline:
                if self._proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited early with code {self._proc.returncode}")
                if self._is_healthy():
                    break
                time.sleep(0.5)
            else:
                self.close()
                raise TimeoutError("Timed out waiting for llama-server to become healthy")

    def _is_healthy(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/health", timeout=1.0)
            return r.status_code == 200 and r.json().get("status") == "ok"
        except Exception:
            return False

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

    def __del__(self) -> None:
        self.close()

    def translate_one(
        self,
        text: str,
        src: str,
        tgt: str,
        *,
        mode: TranslationMode = "default",
        glossary: list[tuple[str, str]] | None = None,
        target_style: str | None = None,
        preferences: list[str] | None = None,
        format_type: str | None = None,
        background_text: str | None = None,
    ) -> tuple[str, float, dict[str, Any]]:
        tgt_code = FLORES_TO_PANINI.get(tgt, tgt)
        tgt_name = SUPPORTED_LANGUAGES[tgt_code].name if tgt_code in SUPPORTED_LANGUAGES else tgt

        prompt = build_translation_prompt(
            source_text=text,
            target_lang=tgt_name,
            mode=mode,
            glossary=glossary,
            target_style=target_style,
            preferences=preferences,
            format_type=format_type,
            background_text=background_text,
        )

        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": "Panini-1-Q4_K_M",
            "messages": messages,
            "max_tokens": self.max_tokens,
        }
        if self.deterministic:
            payload.update({"temperature": 0.0, "top_p": 1.0, "top_k": 1, "repeat_penalty": 1.05, "seed": 42})
        else:
            payload.update({"temperature": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05, "seed": 42})

        t0 = time.perf_counter()
        resp = self.session.post(f"{self.base_url}/v1/chat/completions", json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = (data["choices"][0]["message"]["content"] or "").strip()
        usage = data.get("usage", {})
        return content, latency_ms, usage

    def translate(self, texts: list[str], src: str, tgt: str) -> list[dict[str, Any]]:
        results = []
        for text in texts:
            pred, lat_ms, usage = self.translate_one(text, src, tgt)
            results.append({"prediction": pred, "latency_ms": lat_ms, "usage": usage})
        return results
