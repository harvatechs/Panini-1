"""Lightweight Streamlit UI for Panini Studio (Panini-1) — HLLS."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_BASE = os.getenv("PANINI_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Panini — Indian Language Translation Studio | HLLS",
    page_icon="पा",
    layout="wide",
)


def api_get(path: str, timeout: float = 5.0) -> dict[str, Any]:
    with httpx.Client(timeout=timeout) as client:
        r = client.get(f"{API_BASE}{path}")
        r.raise_for_status()
        return r.json()


def api_post(path: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    with httpx.Client(timeout=timeout) as client:
        r = client.post(f"{API_BASE}{path}", json=payload)
        if r.status_code >= 400:
            detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
            raise RuntimeError(detail)
        return r.json()


def api_delete(path: str, timeout: float = 5.0) -> None:
    with httpx.Client(timeout=timeout) as client:
        r = client.delete(f"{API_BASE}{path}")
        r.raise_for_status()


@st.cache_data(ttl=60)
def fetch_languages() -> list[dict[str, Any]]:
    return api_get("/api/languages").get("languages", [])


# Header
col_brand, col_status = st.columns([3, 2])
with col_brand:
    st.markdown("### पा  Panini Studio")
    st.caption("Panini-1 Indic Translation Studio · HarVa Literary & Linguistic Systems Lab (HLLS)")

with col_status:
    try:
        health = api_get("/api/health")
        badge = "🟢 READY" if health.get("ready") else "🟠 DEGRADED"
        st.info(
            f"{badge} · `{health.get('backend', '').upper()}` · "
            f"`{health.get('model')}` · {health.get('languages_count', 15)} Languages"
        )
    except Exception as exc:
        st.error(f"🔴 API Offline ({API_BASE}): {exc}")

try:
    languages = fetch_languages()
except Exception:
    languages = []

if not languages:
    st.warning("Could not load supported languages from the Panini API. Ensure the backend is running.")
    st.stop()

lang_options = {l["code"]: f"{l['name']} ({l['native_name']})" for l in languages}
lang_meta = {l["code"]: l for l in languages}
codes = list(lang_options.keys())

tab_studio, tab_batch, tab_history, tab_qa = st.tabs(
    ["Translation Studio", "Batch Document (.txt)", "History", "Panini QA"]
)

with tab_studio:
    if "src_lang" not in st.session_state:
        st.session_state.src_lang = "en"
    if "tgt_lang" not in st.session_state:
        st.session_state.tgt_lang = "hi"
    if "translated_output" not in st.session_state:
        st.session_state.translated_output = ""
    if "last_meta" not in st.session_state:
        st.session_state.last_meta = ""

    c1, c_swap, c2 = st.columns([5, 1, 5])
    with c1:
        src_lang = st.selectbox(
            "Source Language",
            options=codes,
            index=codes.index(st.session_state.src_lang),
            format_func=lambda c: lang_options[c],
            key="src_select",
        )
        st.session_state.src_lang = src_lang
    with c_swap:
        st.write("")
        st.write("")
        if st.button("⇄ Swap", use_container_width=True):
            st.session_state.src_lang, st.session_state.tgt_lang = st.session_state.tgt_lang, st.session_state.src_lang
            st.rerun()
    with c2:
        tgt_lang = st.selectbox(
            "Target Language",
            options=codes,
            index=codes.index(st.session_state.tgt_lang),
            format_func=lambda c: lang_options[c],
            key="tgt_select",
        )
        st.session_state.tgt_lang = tgt_lang

    mode = st.radio(
        "Translation Mode",
        options=["default", "terminology", "style", "personalization", "delimiters", "structured", "context"],
        horizontal=True,
        format_func=lambda m: {
            "default": "Standard",
            "terminology": "Glossary / Terms",
            "style": "Tone & Style",
            "personalization": "Personalization",
            "delimiters": "Delimiters",
            "structured": "Structured JSON/Code",
            "context": "Context-Aware",
        }[m],
    )

    glossary_pairs: list[dict[str, str]] = []
    target_style: str | None = None
    preferences: list[str] = []
    format_type: str | None = None
    background_text: str | None = None

    if mode == "terminology":
        raw_glossary = st.text_area(
            "Glossary pairs (one per line: source = target)",
            value="Digital public infrastructure = डिजिटल पब्लिक इंफ्रास्ट्रक्चर",
            height=80,
        )
        for line in raw_glossary.splitlines():
            if "=" in line:
                s, t = line.split("=", 1)
                if s.strip() and t.strip():
                    glossary_pairs.append({"source": s.strip(), "target": t.strip()})
    elif mode == "style":
        target_style = st.text_input("Target Style / Register", value="Formal newsroom register")
    elif mode == "personalization":
        raw_prefs = st.text_area("User preferences (one rule per line)", value="Use respectful second-person pronouns.", height=80)
        preferences = [p.strip() for p in raw_prefs.splitlines() if p.strip()]
    elif mode == "structured":
        format_type = st.selectbox("Structured Format", options=["JSON", "YAML", "XML", "HTML"])
    elif mode == "context":
        background_text = st.text_area("Background Context", placeholder="Domain context, speaker roles, or product background...", height=80)

    col_in, col_out = st.columns(2)
    with col_in:
        source_text = st.text_area(
            f"Source ({lang_meta[src_lang]['script']})",
            value="Digital public infrastructure in India has transformed instant payments and multilingual citizen services.",
            height=220,
        )
    with col_out:
        st.text_area(
            f"Translation ({lang_meta[tgt_lang]['script']}) {st.session_state.last_meta}",
            value=st.session_state.translated_output,
            height=220,
            disabled=False,
        )
        if st.session_state.translated_output:
            st.download_button(
                "Download Translation (.txt)",
                data=st.session_state.translated_output.encode("utf-8"),
                file_name=f"panini_{src_lang}_to_{tgt_lang}.txt",
                mime="text/plain",
            )

    if st.button("Translate with Panini-1", type="primary", disabled=not source_text.strip()):
        with st.spinner("Translating..."):
            try:
                res = api_post(
                    "/api/translate",
                    {
                        "source_text": source_text,
                        "source_lang": src_lang,
                        "target_lang": tgt_lang,
                        "mode": mode,
                        "glossary": glossary_pairs,
                        "target_style": target_style,
                        "preferences": preferences,
                        "format_type": format_type,
                        "background_text": background_text,
                    },
                )
                st.session_state.translated_output = res["translated_text"]
                cache_tag = " · CACHED" if res.get("cached") else ""
                st.session_state.last_meta = f"· {res['latency_ms']} ms{cache_tag}"
                st.rerun()
            except Exception as exc:
                st.error(f"Translation failed: {exc}")

with tab_batch:
    st.subheader("Batch Document Translation (up to 50 lines)")
    b1, b2 = st.columns(2)
    with b1:
        b_src = st.selectbox("Batch Source", options=codes, index=codes.index("en"), format_func=lambda c: lang_options[c])
    with b2:
        b_tgt = st.selectbox("Batch Target", options=codes, index=codes.index("hi"), format_func=lambda c: lang_options[c])

    uploaded = st.file_uploader("Upload a UTF-8 .txt file (one segment per line)", type=["txt"])
    if uploaded is not None:
        lines = [ln.strip() for ln in uploaded.read().decode("utf-8", errors="replace").splitlines() if ln.strip()][:50]
        st.caption(f"Loaded {len(lines)} lines.")
        if lines and st.button("Translate All Lines", type="primary"):
            with st.spinner("Running batch translation..."):
                try:
                    batch_res = api_post(
                        "/api/translate/batch",
                        {"items": [{"source_text": ln, "source_lang": b_src, "target_lang": b_tgt, "mode": "default"} for ln in lines]},
                    )
                    out_lines = [r.get("translated_text") or f"[Error: {r.get('error')}]" for r in batch_res.get("results", [])]
                    joined = "\n".join(out_lines)
                    st.text_area("Batch Output", value=joined, height=240)
                    st.download_button("Download Batch Output (.txt)", data=joined.encode("utf-8"), file_name=f"panini_batch_{b_src}_{b_tgt}.txt")
                except Exception as exc:
                    st.error(f"Batch translation failed: {exc}")

with tab_history:
    h_col1, h_col2 = st.columns([4, 1])
    with h_col1:
        st.subheader("Recent Translations (SQLite)")
    with h_col2:
        if st.button("Clear History"):
            api_delete("/api/history")
            st.rerun()
    try:
        items = api_get("/api/history?limit=30").get("history", [])
        if not items:
            st.info("No translation history yet.")
        else:
            for item in items:
                tag = "CACHED" if item["cached"] else f"{item['latency_ms']} ms"
                with st.expander(f"{item['source_lang'].upper()} → {item['target_lang'].upper()} · {item['mode']} · {tag}"):
                    st.write("**Source:**", item["source_text"])
                    st.write("**Translation:**", item["translated_text"])
    except Exception as exc:
        st.error(f"Could not load history: {exc}")

with tab_qa:
    st.subheader("Panini QA — Indic Evaluation Rubrics")
    try:
        samples = api_get("/api/eval-samples?limit=8").get("samples", [])
        if not samples:
            st.info("No evaluation samples found in data/eval/.")
        for s in samples:
            with st.expander(f"{s['id']} · {s['source_language']} → {s['target_language']}"):
                st.write("**Source:**", s["source_text"])
                if s.get("reference"):
                    st.write("**Reference:**", s["reference"])
                st.write("**Rubric Criteria:**")
                for r in s.get("rubric", []):
                    st.markdown(f"- {r}")
    except Exception as exc:
        st.error(f"Could not load evaluation samples: {exc}")
