# e:\PaniniEval\Panini-1\benchmark\adapters\nllb.py
"""NLLB-200 Hugging Face Transformers adapter."""

from __future__ import annotations

import time
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class NLLBAdapter:
    def __init__(
        self,
        model_id: str = "facebook/nllb-200-distilled-600M",
        revision: str | None = None,
        beams: int = 4,
        max_new_tokens: int = 256,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_id = model_id
        self.revision = revision
        self.beams = beams
        self.max_new_tokens = max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                model_id,
                revision=revision,
                dtype=torch.float16 if self.device == "cuda" else torch.float32,
            )
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def translate(self, texts: list[str], src: str, tgt: str) -> list[dict[str, Any]]:
        self.tokenizer.src_lang = src
        tgt_id = self.tokenizer.convert_tokens_to_ids(tgt)
        if tgt_id is None or tgt_id == self.tokenizer.unk_token_id:
            raise ValueError(f"Target language token '{tgt}' not found in NLLB tokenizer")

        t0 = time.perf_counter()
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)
        generated = self.model.generate(
            **inputs,
            forced_bos_token_id=tgt_id,
            num_beams=self.beams,
            max_new_tokens=self.max_new_tokens,
        )
        if self.device == "cuda":
            torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
        decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        per_item_ms = total_ms / max(len(texts), 1)
        return [{"prediction": d.strip(), "latency_ms": per_item_ms} for d in decoded]
