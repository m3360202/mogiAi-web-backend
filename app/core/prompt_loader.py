from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional


class PromptLoader:
    """Load prompt markdown files by mode + language with fallback support."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        # app/core/prompt_loader.py -> web-backend/prompts
        self.base_dir = base_dir or (Path(__file__).resolve().parents[2] / "prompts")

    @staticmethod
    def normalize_language(language: Optional[str], default: str = "zh") -> str:
        lang = (language or default).strip().lower()
        if lang.startswith("zh"):
            return "zh"
        if lang.startswith("en"):
            return "en"
        if lang.startswith("ja"):
            return "ja"
        return default

    def load(
        self,
        *,
        mode: str,
        name: str,
        language: Optional[str] = None,
        fallback_language: str = "zh",
        variables: Optional[Dict[str, object]] = None,
    ) -> str:
        lang = self.normalize_language(language, default=fallback_language)
        fallback_lang = self.normalize_language(fallback_language, default="zh")

        candidates = [
            self.base_dir / mode / f"{name}.{lang}.md",
            self.base_dir / mode / f"{name}.{fallback_lang}.md",
            self.base_dir / mode / f"{name}.md",
        ]

        content = ""
        for path in candidates:
            if path.exists():
                content = path.read_text(encoding="utf-8")
                break

        if not content:
            raise FileNotFoundError(
                f"Prompt file not found. mode={mode}, name={name}, language={lang}, base_dir={self.base_dir}"
            )

        if variables:
            for key, value in variables.items():
                content = content.replace(f"{{{{{key}}}}}", str(value))
        return content


prompt_loader = PromptLoader()

