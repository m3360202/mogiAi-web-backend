"""
讨论模式语音预设（Google Cloud TTS voice_name）。

支持中文/日语/英语，并按当前语言过滤可用语音预设。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Literal, List, Optional


VoicePresetId = Literal[
    "zh_cn_1",
    "zh_cn_2",
    "zh_cn_3",
    "zh_cn_4",
    "ja_jp_1",
    "ja_jp_2",
    "ja_jp_3",
    "ja_jp_4",
    "en_us_1",
    "en_us_2",
]


@dataclass(frozen=True)
class VoicePreset:
    preset_id: VoicePresetId
    label: str
    google_voice_name: str
    fallback_google_voice_name: str
    language_code: str


def _env(name: str, default: str) -> str:
    v = (os.getenv(name) or "").strip()
    return v or default


def _normalize_language(language: Optional[str]) -> str:
    lang = (language or "ja").strip().lower()
    if lang.startswith("zh"):
        return "zh"
    if lang.startswith("en"):
        return "en"
    return "ja"


def get_voice_presets() -> Dict[VoicePresetId, VoicePreset]:
    # 中文（4个）
    v1 = _env("DISCUSSION_ZH_VOICE_1", "cmn-CN-Wavenet-A")
    v2 = _env("DISCUSSION_ZH_VOICE_2", "cmn-CN-Wavenet-B")
    v3 = _env("DISCUSSION_ZH_VOICE_3", "cmn-CN-Wavenet-C")
    v4 = _env("DISCUSSION_ZH_VOICE_4", "cmn-CN-Wavenet-D")

    # 日语（4个）
    j1 = _env("DISCUSSION_JA_VOICE_1", "ja-JP-Wavenet-A")
    j2 = _env("DISCUSSION_JA_VOICE_2", "ja-JP-Wavenet-B")
    j3 = _env("DISCUSSION_JA_VOICE_3", "ja-JP-Wavenet-C")
    j4 = _env("DISCUSSION_JA_VOICE_4", "ja-JP-Wavenet-D")

    # 英语（2个；该语种可选音色较少）
    e1 = _env("DISCUSSION_EN_VOICE_1", "en-US-Neural2-C")
    e2 = _env("DISCUSSION_EN_VOICE_2", "en-US-Neural2-D")

    return {
        "zh_cn_1": VoicePreset(
            preset_id="zh_cn_1",
            label="中文音色 1",
            google_voice_name=v1,
            fallback_google_voice_name="cmn-CN-Standard-A",
            language_code="zh-CN",
        ),
        "zh_cn_2": VoicePreset(
            preset_id="zh_cn_2",
            label="中文音色 2",
            google_voice_name=v2,
            fallback_google_voice_name="cmn-CN-Standard-B",
            language_code="zh-CN",
        ),
        "zh_cn_3": VoicePreset(
            preset_id="zh_cn_3",
            label="中文音色 3",
            google_voice_name=v3,
            fallback_google_voice_name="cmn-CN-Standard-C",
            language_code="zh-CN",
        ),
        "zh_cn_4": VoicePreset(
            preset_id="zh_cn_4",
            label="中文音色 4",
            google_voice_name=v4,
            fallback_google_voice_name="cmn-CN-Standard-D",
            language_code="zh-CN",
        ),
        "ja_jp_1": VoicePreset(
            preset_id="ja_jp_1",
            label="日本語音声 1",
            google_voice_name=j1,
            fallback_google_voice_name="ja-JP-Standard-A",
            language_code="ja-JP",
        ),
        "ja_jp_2": VoicePreset(
            preset_id="ja_jp_2",
            label="日本語音声 2",
            google_voice_name=j2,
            fallback_google_voice_name="ja-JP-Standard-B",
            language_code="ja-JP",
        ),
        "ja_jp_3": VoicePreset(
            preset_id="ja_jp_3",
            label="日本語音声 3",
            google_voice_name=j3,
            fallback_google_voice_name="ja-JP-Standard-C",
            language_code="ja-JP",
        ),
        "ja_jp_4": VoicePreset(
            preset_id="ja_jp_4",
            label="日本語音声 4",
            google_voice_name=j4,
            fallback_google_voice_name="ja-JP-Standard-D",
            language_code="ja-JP",
        ),
        "en_us_1": VoicePreset(
            preset_id="en_us_1",
            label="English Voice 1",
            google_voice_name=e1,
            fallback_google_voice_name="en-US-Standard-C",
            language_code="en-US",
        ),
        "en_us_2": VoicePreset(
            preset_id="en_us_2",
            label="English Voice 2",
            google_voice_name=e2,
            fallback_google_voice_name="en-US-Standard-D",
            language_code="en-US",
        ),
    }


def resolve_google_voice_name(preset_id: str | None, language: Optional[str] = None) -> str | None:
    """
    由 preset_id 解析出 Google TTS voice_name。
    当传入 language 时，会校验预设语种是否与当前语言一致。
    """
    if not preset_id:
        return None
    presets = get_voice_presets()
    p = presets.get(preset_id)  # type: ignore[arg-type]
    if not p:
        return None
    if language:
        req_lang = _normalize_language(language)
        preset_lang = _normalize_language(p.language_code)
        if req_lang != preset_lang:
            return None
    return p.google_voice_name


def resolve_google_voice_candidates(preset_id: Optional[str], language: Optional[str] = None) -> List[Optional[str]]:
    """
    返回候选 voice_name 列表（按优先级排序），用于后端合成时做兜底重试。

    - [primary, fallback, None]
    """
    if not preset_id:
        return [None]
    presets = get_voice_presets()
    p = presets.get(preset_id)  # type: ignore[arg-type]
    if not p:
        return [None]
    if language:
        req_lang = _normalize_language(language)
        preset_lang = _normalize_language(p.language_code)
        if req_lang != preset_lang:
            return [None]
    # Ensure uniqueness while preserving order
    out: List[Optional[str]] = []
    for v in [p.google_voice_name, p.fallback_google_voice_name, None]:
        if v not in out:
            out.append(v)
    return out

