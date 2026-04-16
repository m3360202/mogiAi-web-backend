"""
应用内配置（非敏感、可直接提交到仓库）。

说明：
- 这里放“不会泄露密钥”的配置：默认语音、模型名等。
- 任何密钥/凭证（如 OPENAI_API_KEY、SUPABASE_KEY 等）仍必须放在环境变量或密钥管理中。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal


# -----------------------------
# ASR (Whisper)
# -----------------------------

# OpenAI Whisper model name used by backend ASR.
# 这是非敏感配置；是否可用取决于 OPENAI_API_KEY 以及账号权限。
WHISPER_MODEL: str = "whisper-1"


# -----------------------------
# Discussion mode TTS (Chinese)
# -----------------------------

VoicePresetId = Literal["zh_cn_1", "zh_cn_2", "zh_cn_3", "zh_cn_4"]


@dataclass(frozen=True)
class VoicePresetConfig:
    preset_id: VoicePresetId
    label: str
    google_voice_name: str
    fallback_google_voice_name: str
    language_code: str = "zh-CN"


# 默认沿用旧项目中使用的 4 个中文 Wavenet 音色，并提供 Standard 兜底。
DISCUSSION_ZH_VOICE_PRESETS: Dict[VoicePresetId, VoicePresetConfig] = {
    "zh_cn_1": VoicePresetConfig(
        preset_id="zh_cn_1",
        label="中文音色 1",
        google_voice_name="cmn-CN-Wavenet-A",
        fallback_google_voice_name="cmn-CN-Standard-A",
    ),
    "zh_cn_2": VoicePresetConfig(
        preset_id="zh_cn_2",
        label="中文音色 2",
        google_voice_name="cmn-CN-Wavenet-B",
        fallback_google_voice_name="cmn-CN-Standard-B",
    ),
    "zh_cn_3": VoicePresetConfig(
        preset_id="zh_cn_3",
        label="中文音色 3",
        google_voice_name="cmn-CN-Wavenet-C",
        fallback_google_voice_name="cmn-CN-Standard-C",
    ),
    "zh_cn_4": VoicePresetConfig(
        preset_id="zh_cn_4",
        label="中文音色 4",
        google_voice_name="cmn-CN-Wavenet-D",
        fallback_google_voice_name="cmn-CN-Standard-D",
    ),
}

