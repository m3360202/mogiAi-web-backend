"""Google Cloud Text-to-Speech 服务"""

from __future__ import annotations

import logging
import os
from typing import Optional

from google.cloud import texttospeech
from google.oauth2 import service_account

logger = logging.getLogger(__name__)


class GoogleTTSService:
    """Google Cloud Text-to-Speech 服务封装"""

    def __init__(self):
        """初始化 Google TTS 客户端（无凭证时跳过，不阻塞进程启动）"""
        self.client: Optional[texttospeech.TextToSpeechClient] = None
        credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

        # 如果设置了环境变量，优先使用服务账号文件
        if credentials_path:
            full_path = credentials_path
            if not os.path.isabs(credentials_path):
                backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
                full_path = os.path.join(backend_dir, credentials_path)

            if not os.path.exists(full_path):
                logger.warning(
                    "Google TTS: 未找到服务账号文件 %s，已跳过初始化（本地可忽略）。",
                    full_path,
                )
                return

            credentials = service_account.Credentials.from_service_account_file(full_path)
            self.client = texttospeech.TextToSpeechClient(credentials=credentials)
            return

        # 未设置环境变量时尝试 ADC（Cloud Run / gcloud 等）
        try:
            self.client = texttospeech.TextToSpeechClient()
        except Exception as e:
            logger.warning(
                "Google TTS: 无法使用默认凭证初始化，已跳过（本地开发可忽略）：%s",
                e,
            )
        
    async def synthesize(
        self,
        text: str,
        language_code: str = "ja-JP",
        voice_name: Optional[str] = None,
        speaking_rate: float = 1.0,
        pitch: float = 0.0,
        audio_encoding: str = "MP3"
    ) -> bytes:
        """
        合成语音
        
        Args:
            text: 要合成的文本
            language_code: 语言代码 (如 'ja-JP', 'zh-CN', 'en-US')
            voice_name: 语音名称 (如 'ja-JP-Neural2-B')
                       如果为 None，将自动选择该语言的默认语音
            speaking_rate: 语速 (0.25-4.0，默认 1.0)
            pitch: 音调 (-20.0 到 20.0，默认 0.0)
            audio_encoding: 音频编码格式 ('MP3', 'LINEAR16', 'OGG_OPUS')
        
        Returns:
            音频数据 (bytes)
        """
        if self.client is None:
            raise RuntimeError(
                "Google TTS 未配置：请设置 GOOGLE_APPLICATION_CREDENTIALS 指向服务账号 JSON，"
                "或在 GCP 环境中运行。"
            )

        # 构建合成输入
        synthesis_input = texttospeech.SynthesisInput(text=text)
        
        # 如果没有指定语音名称，使用默认语音
        if not voice_name:
            voice_name = self._get_default_voice(language_code)
        
        # 构建语音选择
        voice = texttospeech.VoiceSelectionParams(
            language_code=language_code,
            name=voice_name
        )
        
        # 映射音频编码
        encoding_map = {
            "MP3": texttospeech.AudioEncoding.MP3,
            "LINEAR16": texttospeech.AudioEncoding.LINEAR16,
            "OGG_OPUS": texttospeech.AudioEncoding.OGG_OPUS,
        }
        audio_encoding_enum = encoding_map.get(audio_encoding.upper(), texttospeech.AudioEncoding.MP3)
        
        # 构建音频配置
        audio_config = texttospeech.AudioConfig(
            audio_encoding=audio_encoding_enum,
            speaking_rate=speaking_rate,
            pitch=pitch
        )
        
        # 调用 Google TTS API
        response = self.client.synthesize_speech(
            input=synthesis_input,
            voice=voice,
            audio_config=audio_config
        )
        
        return response.audio_content
    
    @staticmethod
    def _get_default_voice(language_code: str) -> str:
        """根据语言代码返回推荐的默认语音"""
        default_voices = {
            "ja-JP": "ja-JP-Neural2-B",  # 日语女声（自然）
            "zh-CN": "cmn-CN-Standard-A",  # 中文女声
            "en-US": "en-US-Neural2-C",  # 英语女声
            "ko-KR": "ko-KR-Neural2-A",  # 韩语女声
        }
        return default_voices.get(language_code, "en-US-Standard-A")
    
    def get_available_voices(self, language_code: Optional[str] = None) -> list:
        """
        获取可用的语音列表
        
        Args:
            language_code: 可选的语言代码过滤器
        
        Returns:
            语音列表
        """
        if self.client is None:
            return []

        response = self.client.list_voices(language_code=language_code)
        
        voices = []
        for voice in response.voices:
            voices.append({
                "name": voice.name,
                "language_codes": list(voice.language_codes),
                "ssml_gender": texttospeech.SsmlVoiceGender(voice.ssml_gender).name,
                "natural_sample_rate_hertz": voice.natural_sample_rate_hertz
            })
        
        return voices

