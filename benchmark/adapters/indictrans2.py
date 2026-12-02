# e:\PaniniEval\Panini-1\benchmark\adapters\indictrans2.py
"""AI4Bharat IndicTrans2 adapter with pure-Python IndicProcessor fallback."""

from __future__ import annotations

import re
import time
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from IndicTransToolkit.processor import IndicProcessor  # type: ignore
except ImportError:
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
    from indicnlp.tokenize import indic_detokenize, indic_tokenize
    from indicnlp.transliterate.unicode_transliterate import UnicodeIndicTransliterator
    from sacremoses import MosesDetokenizer, MosesPunctNormalizer, MosesTokenizer

    FLORES_TO_INDICNLP = {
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
        "san_Deva": "sa",
    }

    class IndicProcessor:  # type: ignore[no-redef]
        """Pure-Python equivalent of IndicTransToolkit.IndicProcessor for Windows."""

        def __init__(self, inference: bool = True) -> None:
            self.inference = inference
            self._normalizer_factory = IndicNormalizerFactory()
            self._en_punct = MosesPunctNormalizer(lang="en")
            self._en_tok = MosesTokenizer(lang="en")
            self._en_detok = MosesDetokenizer(lang="en")

        def _preprocess_one(self, text: str, src_lang: str, tgt_lang: str) -> str:
            text = re.sub(r"\s+", " ", text.strip())
            if src_lang == "eng_Latn":
                text = self._en_punct.normalize(text)
                text = self._en_tok.tokenize(text, return_str=True, escape=False)
            else:
                iso = FLORES_TO_INDICNLP.get(src_lang)
                if iso:
                    norm = self._normalizer_factory.get_normalizer(iso)
                    text = norm.normalize(text)
                    text = " ".join(indic_tokenize.trivial_tokenize(text, iso))
                    if iso != "hi":
                        text = UnicodeIndicTransliterator.transliterate(text, iso, "hi")
            return f"{src_lang} {tgt_lang} {text}"

        def preprocess_batch(self, batch: list[str], src_lang: str, tgt_lang: str) -> list[str]:
            return [self._preprocess_one(s, src_lang, tgt_lang) for s in batch]

        def postprocess_batch(self, sents: list[str], lang: str) -> list[str]:
            out = []
            for s in sents:
                s = s.strip()
                if lang == "eng_Latn":
                    s = self._en_detok.detokenize(s.split())
                else:
                    iso = FLORES_TO_INDICNLP.get(lang)
                    if iso:
                        s = indic_detokenize.trivial_detokenize(s, iso)
                        if iso != "hi":
                            s = UnicodeIndicTransliterator.transliterate(s, "hi", iso)
                out.append(s)
            return out


class IndicTrans2Adapter:
    def __init__(
        self,
        model_id: str,
        revision: str | None = None,
        beams: int = 5,
        max_new_tokens: int = 256,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_id = model_id
        self.revision = revision
        self.beams = beams
        self.max_new_tokens = max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, trust_remote_code=True
        )
        self.model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                model_id,
                revision=revision,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.bfloat16,
            )
            .to(self.device)
            .eval()
        )
        self.processor = IndicProcessor(inference=True)

    @torch.inference_mode()
    def translate(self, texts: list[str], src: str, tgt: str) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        batch = self.processor.preprocess_batch(texts, src_lang=src, tgt_lang=tgt)
        inputs = self.tokenizer(
            batch,
            truncation=True,
            padding="longest",
            return_tensors="pt",
            return_attention_mask=True,
        ).to(self.device)
        generated = self.model.generate(
            **inputs,
            use_cache=True,
            min_length=0,
            max_new_tokens=self.max_new_tokens,
            num_beams=self.beams,
            num_return_sequences=1,
        )
        decoded = self.tokenizer.batch_decode(
            generated.detach().cpu().tolist(),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        post = self.processor.postprocess_batch(decoded, lang=tgt)
        if self.device == "cuda":
            torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_ms / max(len(texts), 1)
        return [{"prediction": p.strip(), "latency_ms": per_item_ms} for p in post]
