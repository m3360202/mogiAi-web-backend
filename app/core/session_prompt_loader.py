from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from app.core.prompt_loader import prompt_loader


class SessionPromptLoader:
    """
    Load session prompt sections from markdown files in prompts root.

    Files:
    - session_system.md
    - session_user.md
    - session_meta.md

    Each file uses H2 sections:
    ## section.key
    ...content...
    """

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = base_dir or (Path(__file__).resolve().parents[2] / "prompts")

    def _load_file(self, file_stem: str, language: Optional[str], fallback_language: str = "zh") -> str:
        lang = prompt_loader.normalize_language(language, default=fallback_language)
        fallback_lang = prompt_loader.normalize_language(fallback_language, default="zh")
        candidates = [
            self.base_dir / f"{file_stem}.md",
            self.base_dir / f"{file_stem}.{lang}.md",
            self.base_dir / f"{file_stem}.{fallback_lang}.md",
        ]
        for path in candidates:
            if path.exists():
                return path.read_text(encoding="utf-8")
        raise FileNotFoundError(
            f"Session prompt file not found. file_stem={file_stem}, language={lang}, base_dir={self.base_dir}"
        )

    @staticmethod
    def _parse_sections(markdown: str) -> Dict[str, str]:
        sections: Dict[str, str] = {}
        current_key: Optional[str] = None
        current_lines: list[str] = []

        for line in markdown.splitlines():
            if line.startswith("## "):
                if current_key is not None:
                    sections[current_key] = "\n".join(current_lines).strip()
                current_key = line[3:].strip()
                current_lines = []
            else:
                if current_key is not None:
                    current_lines.append(line)

        if current_key is not None:
            sections[current_key] = "\n".join(current_lines).strip()
        return sections

    def load_section(
        self,
        *,
        file_stem: str,
        section_key: str,
        language: Optional[str],
        fallback_language: str = "zh",
        variables: Optional[Dict[str, object]] = None,
    ) -> str:
        markdown = self._load_file(file_stem, language, fallback_language=fallback_language)
        sections = self._parse_sections(markdown)
        lang = prompt_loader.normalize_language(language, default=fallback_language)
        fallback_lang = prompt_loader.normalize_language(fallback_language, default="zh")
        content = ""
        for key in (f"{section_key}.{lang}", f"{section_key}.{fallback_lang}", section_key):
            content = sections.get(key, "").strip()
            if content:
                break
        if not content:
            raise KeyError(
                f"Section not found in session prompt file. file_stem={file_stem}, section_key={section_key}"
            )
        if variables:
            for key, value in variables.items():
                content = content.replace(f"{{{{{key}}}}}", str(value))
        return content


session_prompt_loader = SessionPromptLoader()

