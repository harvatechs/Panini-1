"""Canonical Indian languages (+ English) supported by Panini-1 (HLLS)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageSpec:
    code: str
    name: str
    native_name: str
    script: str
    rtl: bool = False


SUPPORTED_LANGUAGES: dict[str, LanguageSpec] = {
    "en": LanguageSpec("en", "English", "English", "Latin"),
    "hi": LanguageSpec("hi", "Hindi", "हिन्दी", "Devanagari"),
    "bn": LanguageSpec("bn", "Bengali", "বাংলা", "Bengali"),
    "ta": LanguageSpec("ta", "Tamil", "தமிழ்", "Tamil"),
    "te": LanguageSpec("te", "Telugu", "తెలుగు", "Telugu"),
    "mr": LanguageSpec("mr", "Marathi", "मराठी", "Devanagari"),
    "gu": LanguageSpec("gu", "Gujarati", "ગુજરાતી", "Gujarati"),
    "ur": LanguageSpec("ur", "Urdu", "اردو", "Arabic", rtl=True),
    "pa": LanguageSpec("pa", "Punjabi", "ਪੰਜਾਬੀ", "Gurmukhi"),
    "kn": LanguageSpec("kn", "Kannada", "ಕನ್ನಡ", "Kannada"),
    "ml": LanguageSpec("ml", "Malayalam", "മലയാളം", "Malayalam"),
    "or": LanguageSpec("or", "Odia", "ଓଡ଼ିଆ", "Odia"),
    "as": LanguageSpec("as", "Assamese", "অসমীয়া", "Bengali-Assamese"),
    "sd": LanguageSpec("sd", "Sindhi", "سنڌي", "Arabic", rtl=True),
    "sa": LanguageSpec("sa", "Sanskrit", "संस्कृतम्", "Devanagari"),
}


def get_language(code: str) -> LanguageSpec:
    spec = SUPPORTED_LANGUAGES.get(code)
    if spec is None:
        raise ValueError(
            f"Unsupported language code '{code}'. "
            f"Only Indian languages and English are enabled: {sorted(SUPPORTED_LANGUAGES)}"
        )
    return spec
