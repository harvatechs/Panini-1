"""Panini-1 prompt builders for all 7 translation task modes (HLLS)."""

from __future__ import annotations

from typing import Literal

TranslationMode = Literal[
    "default",
    "terminology",
    "style",
    "personalization",
    "delimiters",
    "structured",
    "context",
]


def build_translation_prompt(
    *,
    source_text: str,
    target_lang: str,
    mode: TranslationMode = "default",
    glossary: list[tuple[str, str]] | None = None,
    target_style: str | None = None,
    preferences: list[str] | None = None,
    format_type: str | None = None,
    background_text: str | None = None,
) -> str:
    text = source_text.strip()

    if mode == "terminology" and glossary:
        lines = ["Reference the following translations:"]
        for src_term, tgt_term in glossary:
            lines.append(f"{src_term.strip()} translates to {tgt_term.strip()}")
        lines.append("")
        lines.append(
            f"Translate the following text into {target_lang}. "
            "Note that you must ONLY output the translated result without any additional explanation:"
        )
        lines.append("")
        lines.append(text)
        return "\n".join(lines)

    if mode == "style" and target_style:
        return (
            f"Please translate the following text into {target_lang}. "
            f"Note that the translation style must strictly conform to [{target_style.strip()}]:\n\n"
            f"{text}"
        )

    if mode == "personalization" and preferences:
        tasks = "\n".join(f"{i}. {pref.strip()}" for i, pref in enumerate(preferences, start=1))
        next_idx = len(preferences) + 1
        return (
            f"[Source Text]\n{text}\n\n"
            f"[Translation Tasks]\n{tasks}\n"
            f"{next_idx}. Translate the [Source Text] into {target_lang}."
        )

    if mode == "delimiters":
        return (
            f"Please accurately translate the following text into {target_lang}.\n"
            "You must retain the exact same number of delimiters in the translation. "
            "Strictly do not omit, escape, or translate these symbols, and pay close attention to their placement.\n\n"
            f"{text}"
        )

    if mode == "structured":
        fmt = (format_type or "JSON").strip()
        return (
            f"### Task\nTranslate the user-facing text within the following {fmt} data into {target_lang}.\n\n"
            "### Strict Rules\n"
            f"1. Structure Preservation: You MUST preserve the original {fmt} data structure, nesting, hierarchy, and indentation exactly as they are.\n"
            "2. Selective Translation: Translate ONLY the visible, user-facing text content/values.\n"
            "3. Strict Non-Translation: NEVER translate or alter code tags, keys, properties, object names, or variable placeholders. "
            "Leave them exactly in their original English/code form.\n\n"
            f"### Source Data\n{text}"
        )

    if mode == "context" and background_text:
        return (
            f"[Background Information]\n{background_text.strip()}\n\n"
            f"Please translate the following text into {target_lang}, taking the provided background information into consideration.\n\n"
            f"[Source Text]\n{text}"
        )

    return (
        f"Translate the following text into {target_lang}. "
        "Note that you should only output the translated result without any additional explanation:\n\n"
        f"{text}"
    )
