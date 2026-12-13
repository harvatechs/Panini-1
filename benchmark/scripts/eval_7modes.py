# e:\PaniniEval\Panini-1\benchmark\scripts\eval_7modes.py
"""Evaluate all 7 Panini-1 translation modes with deterministic automated validators."""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.panini import PaniniAdapter  # noqa: E402


def extract_code_block(text: str) -> str:
    m = re.search(r"```(?:\w+)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def run_7mode_suite(adapter: PaniniAdapter) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = [
        # 1. Default + Numerical & Negation fidelity
        {
            "id": "def-neg-01",
            "mode": "default",
            "tgt": "hin_Deva",
            "source": "The patient must not take more than 500 mg of this medicine before 5 January.",
            "validator": lambda out: ("500" in out) and ("5" in out) and any(w in out for w in ["नहीं", "मत", "ना"]),
            "desc": "Negation + numerical preservation (EN->HI)",
        },
        {
            "id": "def-num-02",
            "mode": "default",
            "tgt": "kan_Knda",
            "source": "The total grant amount is ₹1,25,000.50 for 14 districts.",
            "validator": lambda out: ("1,25,000.50" in out or "125000.50" in out) and ("14" in out),
            "desc": "Currency & integer preservation (EN->KN)",
        },
        # 2. Terminology enforcement
        {
            "id": "term-01",
            "mode": "terminology",
            "tgt": "hin_Deva",
            "source": "The neural engine processes the context window in real time.",
            "kwargs": {"glossary": [("neural engine", "न्यूरल इंजन"), ("context window", "संदर्भ विंडो")]},
            "validator": lambda out: ("न्यूरल इंजन" in out) and ("संदर्भ विंडो" in out),
            "desc": "Glossary enforcement (2/2 terms, EN->HI)",
        },
        {
            "id": "term-02",
            "mode": "terminology",
            "tgt": "tam_Taml",
            "source": "Open the Digital Locker to verify your Aadhaar Card.",
            "kwargs": {"glossary": [("Digital Locker", "டிஜிட்டல் லாக்கர்"), ("Aadhaar Card", "ஆதார் அட்டை")]},
            "validator": lambda out: ("டிஜிட்டல் லாக்க" in out) and ("ஆதார் அட்டை" in out),
            "desc": "Glossary enforcement with Tamil agglutinative stem check (2/2 terms, EN->TA)",
        },
        # 3. Style adherence
        {
            "id": "style-01",
            "mode": "style",
            "tgt": "hin_Deva",
            "source": "Please submit your application before Friday.",
            "kwargs": {"target_style": "Formal Official Government Notice"},
            "validator": lambda out: len(out.strip()) > 10 and any(w in out for w in ["कृपया", "आवेदन", "प्रस्तुत", "जमा"]),
            "desc": "Formal government register (EN->HI)",
        },
        # 4. Personalization / instruction compliance
        {
            "id": "pers-01",
            "mode": "personalization",
            "tgt": "kan_Knda",
            "source": "HarVa Labs released Panini-1 for 14 Indian languages.",
            "kwargs": {"preferences": ["Keep 'HarVa Labs' and 'Panini-1' untranslated in English.", "Output a single sentence only."]},
            "validator": lambda out: ("HarVa Labs" in out) and ("Panini-1" in out) and ("14" in out) and ("\n" not in out.strip()),
            "desc": "Brand preservation + single-sentence constraint (EN->KN)",
        },
        # 5. Delimiters
        {
            "id": "delim-01",
            "mode": "delimiters",
            "tgt": "hin_Deva",
            "source": "[[HEADER]] Welcome aboard! [[SEP]] Please verify your email. [[END]]",
            "validator": lambda out: out.count("[[HEADER]]") == 1 and out.count("[[SEP]]") == 1 and out.count("[[END]]") == 1,
            "desc": "Exact delimiter tag count preservation (EN->HI)",
        },
        {
            "id": "delim-02",
            "mode": "delimiters",
            "tgt": "tam_Taml",
            "source": "Step 1 | Click Save | Step 2 | Restart App",
            "validator": lambda out: out.count("|") == 3,
            "desc": "Pipe delimiter count preservation (EN->TA)",
        },
        # 6. Structured data: JSON, XML, HTML, YAML
        {
            "id": "struct-json-01",
            "mode": "structured",
            "tgt": "kan_Knda",
            "source": json.dumps({"id": 1024, "message": "Welcome to our platform", "username": "{{username}}", "amount": 5000}, indent=2),
            "kwargs": {"format_type": "JSON"},
            "validator": lambda out: _validate_json(out, {"id": 1024, "amount": 5000, "username": "{{username}}"}, ["id", "message", "username", "amount"]),
            "desc": "JSON parse validity + key/number/placeholder preservation (EN->KN)",
        },
        {
            "id": "struct-xml-01",
            "mode": "structured",
            "tgt": "hin_Deva",
            "source": "<notification id=\"42\">\n  <title>System Update</title>\n  <body>Your backup for {{date}} is complete.</body>\n</notification>",
            "kwargs": {"format_type": "XML"},
            "validator": lambda out: _validate_xml(out, "notification", ["title", "body"], "{{date}}"),
            "desc": "XML parse validity + tag/placeholder preservation (EN->HI)",
        },
        {
            "id": "struct-html-01",
            "mode": "structured",
            "tgt": "tam_Taml",
            "source": "<div class=\"alert\"><strong>Warning:</strong> Your session expires in {{minutes}} minutes.</div>",
            "kwargs": {"format_type": "HTML"},
            "validator": lambda out: ('class="alert"' in out or "class='alert'" in out) and "<strong>" in out and "</strong>" in out and "{{minutes}}" in out,
            "desc": "HTML tag/attribute/placeholder preservation (EN->TA)",
        },
        {
            "id": "struct-yaml-01",
            "mode": "structured",
            "tgt": "hin_Deva",
            "source": "app_name: PaniniStudio\nversion: 1.0\ngreeting: Hello, welcome to the translation studio.\nplaceholder: \"{{user_id}}\"",
            "kwargs": {"format_type": "YAML"},
            "validator": lambda out: _validate_yaml(out, {"app_name": "PaniniStudio", "version": 1.0, "placeholder": "{{user_id}}"}),
            "desc": "YAML parse validity + immutable field preservation (EN->HI)",
        },
        # 7. Context-aware translation
        {
            "id": "ctx-01",
            "mode": "context",
            "tgt": "hi",
            "source": "The bank is closed today.",
            "kwargs": {"background_text": "We are talking about the State Bank of India branch in Bengaluru, not a river."},
            "validator": lambda out: any(w in out for w in ["बैंक", "शाखा"]),
            "desc": "Lexical disambiguation ('bank' = financial, EN->HI)",
        },
    ]

    records: list[dict[str, Any]] = []
    for case in cases:
        kwargs = case.get("kwargs", {})
        pred, lat_ms, _ = adapter.translate_one(
            case["source"], "eng_Latn", case["tgt"], mode=case["mode"], **kwargs
        )
        try:
            passed = bool(case["validator"](pred))
        except Exception:
            passed = False

        records.append({
            "id": case["id"],
            "mode": case["mode"],
            "target_lang": case["tgt"],
            "description": case["desc"],
            "passed": passed,
            "latency_ms": round(lat_ms, 2),
            "source": case["source"],
            "prediction": pred,
        })
        print(f"[7mode] {case['id']} ({case['mode']}): {'PASS' if passed else 'FAIL'} ({lat_ms:.0f} ms)")

    return records


def _validate_json(raw: str, exact_fields: dict[str, Any], required_keys: list[str]) -> bool:
    data = json.loads(extract_code_block(raw))
    if not all(k in data for k in required_keys):
        return False
    for k, v in exact_fields.items():
        if data.get(k) != v:
            return False
    return bool(str(data.get("message", "")).strip())


def _validate_xml(raw: str, root_tag: str, child_tags: list[str], placeholder: str) -> bool:
    root = ET.fromstring(extract_code_block(raw))
    if root.tag != root_tag or root.attrib.get("id") != "42":
        return False
    for tag in child_tags:
        if root.find(tag) is None:
            return False
    return placeholder in raw


def _validate_yaml(raw: str, exact_fields: dict[str, Any]) -> bool:
    data = yaml.safe_load(extract_code_block(raw))
    if not isinstance(data, dict):
        return False
    for k, v in exact_fields.items():
        if data.get(k) != v:
            return False
    return bool(str(data.get("greeting", "")).strip())


def main() -> None:
    adapter = PaniniAdapter(deterministic=True)
    records = run_7mode_suite(adapter)
    out_jsonl = ROOT / "scores" / "panini_7mode_results.jsonl"
    out_csv = ROOT / "scores" / "panini_7mode_summary.csv"
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    df = pd.DataFrame(records)
    summary = df.groupby("mode").agg(
        test_cases=("id", "count"),
        passed=("passed", "sum"),
        pass_rate_pct=("passed", lambda s: round(s.mean() * 100.0, 1)),
        avg_latency_ms=("latency_ms", lambda s: round(s.mean(), 1)),
    ).reset_index()
    summary.to_csv(out_csv, index=False, encoding="utf-8")
    print("\n7-Mode Summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
