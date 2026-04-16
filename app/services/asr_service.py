"""
ASR service helpers (shared across endpoints).
Moved from segmented_interview to avoid endpoint coupling.
"""
from __future__ import annotations

import os
from typing import Optional

from app.core.app_config import WHISPER_MODEL

NO_ANSWER_MARKER = "ユーザーはこの質問に回答していません"


async def transcribe_audio(
    audio_path: str,
    duration: Optional[float] = None,
    language: Optional[str] = None,
) -> str:
    """
    Transcribe audio to text using OpenAI Whisper.
    Returns a standard no-answer marker if ASR is not configured.
    """
    print(f"[ASR] Transcribing audio file: {audio_path} (language: {language})")

    # Check file size
    file_size = os.path.getsize(audio_path) / (1024 * 1024)  # MB
    print(f"[ASR] Audio file size: {file_size:.2f} MB")

    # Use OpenAI Whisper if available
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        print("[ASR] Using OpenAI Whisper")
        return await _transcribe_with_openai(audio_path, openai_key, language=language)

    print("[ASR] Warning: OPENAI_API_KEY not configured")
    return NO_ANSWER_MARKER


async def _transcribe_with_openai(
    audio_path: str,
    api_key: str,
    language: Optional[str] = None,
) -> str:
    """OpenAI Whisper API."""
    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=api_key, timeout=60.0)

        # Check file size and format
        file_size = os.path.getsize(audio_path)
        file_ext = os.path.splitext(audio_path)[1].lower()

        print(f"[ASR] Audio file: {audio_path}, size: {file_size} bytes, ext: {file_ext}")

        # If file too small, user likely did not speak
        if file_size < 1024:
            print(f"[ASR] ⚠️ File too small ({file_size} bytes), user may not have spoken")
            return NO_ANSWER_MARKER

        # For m4a format, check header
        if file_ext == ".m4a":
            with open(audio_path, 'rb') as f:
                header = f.read(12)
                if not header.startswith(b'\x00\x00\x00') and b'ftyp' not in header[:12]:
                    print("[ASR] ⚠️ M4A file header may be corrupted, attempting to read anyway")

        # Map language code for Whisper
        whisper_lang = language
        if language:
            if language.lower().startswith('zh'):
                whisper_lang = 'zh'
            elif '-' in language:
                whisper_lang = language.split('-')[0]

        target_lang = whisper_lang or "ja"

        for attempt in range(2):
            try:
                print(f"[ASR] Attempt {attempt + 1}/2: Whisper (language={target_lang})...")
                with open(audio_path, 'rb') as audio_file:
                    initial_prompt = "これは面接の回答です。句読点を含めて正確に書き起こしてください。"
                    if target_lang == "en":
                        initial_prompt = "This is an interview answer. Please transcribe accurately with punctuation."
                    elif target_lang == "zh":
                        initial_prompt = "这是一个面试回答，请准确转录并保留标点符号。"

                    transcript = await client.audio.transcriptions.create(
                        model=WHISPER_MODEL,
                        file=audio_file,
                        language=target_lang,
                        prompt=initial_prompt,
                        response_format="text",
                        temperature=0.0,
                    )

                if isinstance(transcript, str) and transcript.strip():
                    return transcript.strip()

                print("[ASR] Empty transcript, fallback to no-answer marker")
                return NO_ANSWER_MARKER
            except Exception as e:
                print(f"[ASR] Attempt {attempt + 1} failed: {e}")
                if attempt == 1:
                    return NO_ANSWER_MARKER

        return NO_ANSWER_MARKER
    except Exception as e:
        print(f"[ASR] Error: {e}")
        return NO_ANSWER_MARKER
