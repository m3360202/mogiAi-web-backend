"""
Realtime rooms for chat + WebRTC signaling.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, List
from io import BytesIO
import time
import random
import logging
import base64

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query, UploadFile, File, Form, HTTPException
from pydantic import BaseModel, Field

from app.services.realtime_room_manager import room_manager
from app.services.doc_text_service import doc_text_service
from app.services.deepseek_interview_service import DeepseekInterviewService
from app.services.google_tts_service import GoogleTTSService
from app.services.storage_service import storage_service
from app.services.discussion_llm_service import DiscussionLLMService
from app.services.discussion_voice_presets import resolve_google_voice_name, resolve_google_voice_candidates
from app.core.session_prompt_loader import session_prompt_loader

router = APIRouter()
logger = logging.getLogger(__name__)

deepseek_service = DeepseekInterviewService()
tts_service = GoogleTTSService()
discussion_llm = DiscussionLLMService()


def _resolve_language_code(language: str) -> str:
    lang = (language or "ja").lower()
    if lang.startswith("zh"):
        return "zh-CN"
    if lang.startswith("en"):
        return "en-US"
    return "ja-JP"


def _load_session_prompt(
    *,
    file_stem: str,
    section_key: str,
    language: str,
    variables: Optional[Dict[str, object]] = None,
    default_text: str = "",
) -> str:
    try:
        return session_prompt_loader.load_section(
            file_stem=file_stem,
            section_key=section_key,
            language=language,
            variables=variables,
        )
    except Exception:
        return default_text


async def _synthesize_and_upload_audio(text: str, language: str, voice_name: Optional[str], room_id: str) -> Optional[str]:
    voice_candidates = [voice_name] if voice_name is not None else [None]
    audio_payload = await _build_audio_payload(text, language, voice_candidates, room_id)
    return audio_payload.get("audio_url")


def _resolve_discussion_voice_candidates(language: str, voice_preset_id: Optional[str]) -> List[Optional[str]]:
    return resolve_google_voice_candidates(voice_preset_id, language=language)


async def _synthesize_audio_with_fallback(
    text: str, language: str, voice_candidates: List[Optional[str]]
) -> tuple[Optional[bytes], Optional[str]]:
    tried: List[Optional[str]] = []
    for voice in voice_candidates or [None]:
        if voice in tried:
            continue
        tried.append(voice)
        try:
            audio_content = await tts_service.synthesize(
                text=text,
                language_code=_resolve_language_code(language),
                voice_name=voice,
                speaking_rate=1.1,
                pitch=0.0,
                audio_encoding="MP3",
            )
            return audio_content, voice
        except Exception as exc:
            logger.exception(
                "[RealtimeRooms] TTS synth failed voice=%r lang=%s text_preview=%r err=%s",
                voice,
                language,
                (text[:120] + ("…" if len(text) > 120 else "")),
                str(exc),
            )
    return None, None


async def _build_audio_payload(
    text: str, language: str, voice_candidates: List[Optional[str]], room_id: str
) -> Dict[str, Optional[str]]:
    audio_content, voice_name = await _synthesize_audio_with_fallback(text, language, voice_candidates)
    if not audio_content:
        return {
            "audio_url": None,
            "audio_base64": None,
            "audio_mime": None,
            "voice_name": voice_name,
        }

    result = await storage_service.upload_audio(
        file=BytesIO(audio_content),
        user_id="system",
        interview_id=room_id,
        file_extension="mp3",
    )
    if result.get("success"):
        return {
            "audio_url": result.get("url"),
            "audio_base64": None,
            "audio_mime": None,
            "voice_name": voice_name,
        }

    logger.error(
        "[RealtimeRooms] TTS upload failed room=%s voice=%r err=%r bucket=%r path=%r",
        room_id,
        voice_name,
        result.get("error"),
        result.get("bucket"),
        result.get("path"),
    )
    return {
        "audio_url": None,
        "audio_base64": base64.b64encode(audio_content).decode("ascii"),
        "audio_mime": "audio/mpeg",
        "voice_name": voice_name,
    }


async def _broadcast_ai_question(
    room_id: str,
    question: str,
    *,
    language: str,
    voice_name: Optional[str],
    index: int,
    total: int
) -> None:
    audio_payload = await _build_audio_payload(
        question,
        language,
        [voice_name] if voice_name is not None else [None],
        room_id,
    )
    start_at = time.time() + 1.5
    payload = {
        "question": question,
        "text": question,
        "kind": "question",
        "language": language,
        "speaker": {"type": "system", "display_name": "AI"},
        "voice": {"google_voice_name": audio_payload.get("voice_name")},
        "audio_url": audio_payload.get("audio_url"),
        "audio_base64": audio_payload.get("audio_base64"),
        "audio_mime": audio_payload.get("audio_mime"),
        "start_at": start_at,
        "server_time": time.time(),
        "index": index,
        "total": total,
    }
    await room_manager.set_last_ai_speak(room_id, payload)
    await _broadcast(room_id, {"type": "ai_speak", "payload": payload})


async def _broadcast_ai_speak(
    room_id: str,
    text: str,
    *,
    kind: str,
    language: str,
    speaker_role_id: Optional[str],
    speaker_name: str,
    voice_preset_id: Optional[str],
) -> None:
    voice_candidates = _resolve_discussion_voice_candidates(language, voice_preset_id)
    audio_payload = await _build_audio_payload(text, language, voice_candidates, room_id)
    start_at = time.time() + 1.5
    payload = {
        # Keep backward compatible field
        "question": text,
        "text": text,
        "kind": kind,
        "language": language,
        "speaker": {
            "type": "ai_role" if speaker_role_id else "system",
            "role_id": speaker_role_id,
            "display_name": speaker_name,
        },
        "voice": {
            "preset_id": voice_preset_id,
            "google_voice_name": audio_payload.get("voice_name"),
        },
        "audio_url": audio_payload.get("audio_url"),
        "audio_base64": audio_payload.get("audio_base64"),
        "audio_mime": audio_payload.get("audio_mime"),
        "start_at": start_at,
        "server_time": time.time(),
    }
    await room_manager.set_last_ai_speak(room_id, payload)
    await _broadcast(room_id, {"type": "ai_speak", "payload": payload})


class DiscussionRoleIn(BaseModel):
    role_id: str = Field(..., description="前端角色ID（如 official-1 或 custom-xxx）")
    name: str = Field(..., description="角色显示名")
    avatar: Optional[str] = Field(default=None, description="头像（emoji 或 URL）")
    personality: str = Field(default="", description="性格设定")
    expertise: str = Field(default="", description="专业领域")
    tone: str = Field(default="", description="语气风格")
    voice_preset_id: Optional[str] = Field(default=None, description="语音预设ID（按语言可选）")


class DiscussionSessionIn(BaseModel):
    language: str = Field(default="zh", description="语言（zh/ja/en）")
    duration_sec: int = Field(default=60, ge=10, le=600, description="整场讨论总时长（秒）")
    scenario: Optional[str] = Field(default=None, description="场景，可复用面试 scenario 概念")
    topic_hint: Optional[str] = Field(default=None, description="用于生成话题的提示（可用课程/材料摘要）")
    roles: List[DiscussionRoleIn] = Field(default_factory=list, description="参与讨论的 AI 角色列表")


class TtsPreviewIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=300, description="要试音的文本（建议短句）")
    voice_preset_id: Optional[str] = Field(default=None, description="语音预设ID（按语言可选）")
    language: str = Field(default="zh", description="语言（zh/ja/en）")


@router.websocket("/ws/rooms/{room_id}")
async def rooms_ws(
    websocket: WebSocket,
    room_id: str,
    user_id: str = Query(...),
    display_name: str = Query("Guest"),
    role: str = Query("participant")
):
    await websocket.accept()
    await room_manager.join(room_id, user_id, websocket, display_name, role)

    # notify join + send full state
    state = await room_manager.get_state(room_id)
    await _broadcast(room_id, {
        "type": "user_joined",
        "payload": {
            "user_id": user_id,
            "display_name": display_name,
            "role": role
        }
    })
    await _broadcast_state(room_id)
    await websocket.send_json({"type": "room_state", "payload": state})

    try:
        while True:
            message = await websocket.receive_json()
            msg_type = message.get("type")
            payload = message.get("payload", {}) or {}

            if msg_type == "chat":
                await _broadcast(room_id, {
                    "type": "chat",
                    "payload": {
                        "user_id": user_id,
                        "display_name": display_name,
                        "text": payload.get("text", "")
                    }
                })
            elif msg_type == "request_speak":
                await room_manager.request_speak(room_id, user_id, payload)
                await _broadcast_state(room_id)
            elif msg_type == "stop_speak":
                await room_manager.stop_speak(room_id, user_id, payload)
                # 如果是完成回答，先添加用户回答到conversation，再广播状态
                if payload.get("reason") == "completed":
                    answer_text = (payload.get("answer_text") or "").strip()
                    logger.info(
                        "[RealtimeRooms] stop_speak completed room=%s user=%s answer_len=%s answer_preview=%r",
                        room_id,
                        user_id,
                        len(answer_text),
                        (answer_text[:120] + ("…" if len(answer_text) > 120 else "")),
                    )
                    if answer_text:
                        await room_manager.append_user_answer(
                            room_id,
                            answer_text,
                            user_id=user_id,
                            display_name=display_name,
                        )
                await _broadcast_state(room_id)
                if payload.get("reason") == "completed":
                    room = await room_manager.get_room(room_id)
                    # === Discussion Mode: generate AI reply (role-picked) ===
                    if getattr(room, "mode", "interview") == "discussion":
                        # Update phase: deciding
                        await room_manager.set_discussion_phase(room_id, "AI_DECIDING")
                        await _broadcast_state(room_id)

                        # Build context
                        topic = room.discussion_topic or ""
                        roles = list(room.discussion_roles or [])
                        discussion_language = getattr(room, "discussion_language", "zh") or "zh"

                        # Ask LLM to pick role + reply
                        picked = await discussion_llm.pick_role_and_reply(
                            roles=roles,
                            topic=topic,
                            user_answer=answer_text,
                            language=discussion_language,
                        )

                        # Resolve role details
                        selected_role = next(
                            (r for r in roles if str(r.get("role_id") or r.get("id") or "") == picked.selected_role_id),
                            None,
                        )
                        role_name = str((selected_role or {}).get("name") or "AI")
                        voice_preset_id = (selected_role or {}).get("voice_preset_id") if selected_role else None

                        # Persist assistant reply in conversation for reconnect
                        await room_manager.append_assistant_reply(
                            room_id,
                            picked.reply_text,
                            ai_role_id=picked.selected_role_id,
                            ai_role_name=role_name,
                        )

                        # Broadcast reply as ai_speak
                        await room_manager.set_discussion_phase(room_id, "AI_REPLY_PLAYING")
                        await _broadcast_state(room_id)
                        await _broadcast_ai_speak(
                            room_id,
                            picked.reply_text,
                            kind="reply",
                            language=discussion_language,
                            speaker_role_id=picked.selected_role_id,
                            speaker_name=role_name,
                            voice_preset_id=voice_preset_id,
                        )

                        # Mark result ready (frontend will wait for audio end)
                        await room_manager.mark_discussion_result_ready(room_id, True)
                        await _broadcast_state(room_id)
                        continue

                    # === Interview Mode (existing): generate next question ===
                    ctx = await room_manager.get_doc_context(room_id)
                    logger.info(
                        "[RealtimeRooms] gen_next_question room=%s round=%s/%s conv_len=%s",
                        room_id,
                        ctx.get("current_round", 0),
                        ctx.get("target_rounds", 0),
                        len(ctx.get("conversation", []) or []),
                    )
                    # Broadcast "generating_question" status before starting generation
                    await _broadcast(room_id, {
                        "type": "generating_question",
                        "payload": {
                            "current_round": ctx.get("current_round", 0),
                            "target_rounds": ctx.get("target_rounds", 0),
                        }
                    })
                    next_question = None
                    try:
                        system_message = _load_session_prompt(
                            file_stem="session_system",
                            section_key="realtime.interview.next.system",
                            language=ctx.get("language", "zh"),
                            variables={
                                "summary": ctx.get("summary", ""),
                                "scenario": ctx.get("scenario", ""),
                            },
                            default_text=(
                                "You are an interviewer. Ask the next question based on the user's last answer "
                                "and the document context below. Keep it concise and in the target language.\n\n"
                                f"Document context:\n{ctx.get('summary','')}\n"
                                f"Scenario: {ctx.get('scenario','')}"
                            ),
                        )
                        next_question = await deepseek_service.generate_next_question(
                            conversation_history=ctx.get("conversation", []),
                            user_answer=answer_text,
                            role="document interviewer",
                            system_message=system_message,
                            language=ctx.get("language", "zh")  # 默认使用中文
                        )
                    except Exception:
                        next_question = None
                    if not next_question:
                        next_question = _load_session_prompt(
                            file_stem="session_meta",
                            section_key="realtime.interview.next.fallback",
                            language=ctx.get("language", "zh"),
                            default_text="请基于上一轮回答再展开一些细节。",
                        )
                    if next_question:
                        logger.info(
                            "[RealtimeRooms] next_question room=%s q_preview=%r",
                            room_id,
                            (next_question[:120] + ("…" if len(next_question) > 120 else "")),
                        )
                        await room_manager.append_system_question(room_id, next_question)
                        # 确保在单用户场景下，activeSpeaker已被清除（在stop_speak中已处理）
                        # 再次广播状态，确保前端收到activeSpeaker为null的更新
                        await _broadcast_state(room_id)
                        total_rounds = max(ctx.get("target_rounds", 0), ctx.get("current_round", 0))
                        await _broadcast_ai_question(
                            room_id,
                            next_question,
                            language=ctx.get("language", "zh"),  # 默认使用中文
                            voice_name=ctx.get("tts_voice"),
                            index=ctx.get("current_round", 0),
                            total=total_rounds,
                        )
                        # 在AI播报完成后再次广播状态，确保activeSpeaker为null
                        await _broadcast_state(room_id)
            elif msg_type == "start_speak":
                await room_manager.start_speak(room_id, user_id)
                await _broadcast_state(room_id)
            elif msg_type == "force_speaker":
                # host-only force switch
                if role != "host":
                    await websocket.send_json({
                        "type": "error",
                        "payload": {"message": "permission_denied"}
                    })
                    continue
                target = payload.get("target")
                if target:
                    # move target to active speaker
                    await room_manager.request_speak(room_id, target)
                    await room_manager.stop_speak(room_id, user_id)
                    await _broadcast_state(room_id)
            elif msg_type == "webrtc_offer":
                await _broadcast(room_id, {
                    "type": "webrtc_offer",
                    "payload": {
                        "from": user_id,
                        "to": payload.get("to"),
                        "sdp": payload.get("sdp")
                    }
                }, target_id=payload.get("to"))
            elif msg_type == "webrtc_answer":
                await _broadcast(room_id, {
                    "type": "webrtc_answer",
                    "payload": {
                        "from": user_id,
                        "to": payload.get("to"),
                        "sdp": payload.get("sdp")
                    }
                }, target_id=payload.get("to"))
            elif msg_type == "webrtc_ice":
                await _broadcast(room_id, {
                    "type": "webrtc_ice",
                    "payload": {
                        "from": user_id,
                        "to": payload.get("to"),
                        "candidate": payload.get("candidate")
                    }
                }, target_id=payload.get("to"))
            elif msg_type == "leave":
                # explicit leave (useful for SPA navigation / page unload)
                next_speaker = await room_manager.leave(room_id, user_id, websocket)
                await _broadcast(room_id, {
                    "type": "user_left",
                    "payload": {"user_id": user_id}
                })
                await _broadcast_state(room_id)
                if next_speaker:
                    await _broadcast_state(room_id)
                try:
                    await websocket.close()
                except Exception:
                    pass
                return
            elif msg_type == "ping":
                await websocket.send_json({"type": "pong"})
            else:
                await websocket.send_json({
                    "type": "error",
                    "payload": {"message": "unknown_type"}
                })

    except WebSocketDisconnect:
        next_speaker = await room_manager.leave(room_id, user_id, websocket)
        await _broadcast(room_id, {
            "type": "user_left",
            "payload": {"user_id": user_id}
        })
        await _broadcast_state(room_id)
        if next_speaker:
            await _broadcast_state(room_id)
    except Exception:
        await room_manager.leave(room_id, user_id, websocket)
        await _broadcast_state(room_id)


async def _broadcast_state(room_id: str):
    state = await room_manager.get_state(room_id)
    await _broadcast(room_id, {"type": "room_state", "payload": state})


@router.post("/rooms/{room_id}/doc-session")
async def create_doc_session(
    room_id: str,
    file: UploadFile = File(...),
    language: str = Form("zh"),  # 默认使用中文
    min_rounds: int = Form(7),
    max_rounds: int = Form(7),
    scenario: Optional[str] = Form(None),
    tts_voice: Optional[str] = Form(None),
):
    if not file:
        raise HTTPException(status_code=400, detail="file_required")
    file_bytes = await file.read()
    extracted = doc_text_service.extract_text(file_bytes, filename=file.filename, content_type=file.content_type)
    normalized = doc_text_service.normalize(extracted)
    if not normalized:
        raise HTTPException(status_code=400, detail="document_parse_failed")

    if min_rounds < 1 or max_rounds < min_rounds:
        raise HTTPException(status_code=400, detail="invalid_rounds")
    target_rounds = random.randint(min_rounds, max_rounds)

    await room_manager.set_doc_questions(
        room_id,
        [],
        language=language,
        tts_voice=tts_voice,
        summary=normalized[:600],
        target_rounds=target_rounds,
        scenario=scenario,
    )
    first_question = await deepseek_service.generate_doc_first_question(
        normalized,
        language=language,
        scenario=scenario,
    )
    if first_question:
        await room_manager.append_system_question(room_id, first_question)
        await _broadcast_ai_question(
            room_id,
            first_question,
            language=language,
            voice_name=tts_voice,
            index=0,
            total=target_rounds,
        )
    await _broadcast_state(room_id)
    return {
        "room_id": room_id,
        "total_rounds": target_rounds,
        "first_question": first_question,
    }


@router.post("/rooms/{room_id}/topic-session")
async def create_topic_session(
    room_id: str,
    topic: str = Form(...),
    language: str = Form("zh"),  # 默认使用中文
    min_rounds: int = Form(7),
    max_rounds: int = Form(7),
    scenario: Optional[str] = Form(None),
    tts_voice: Optional[str] = Form(None),
):
    logger.info(
        "[topic-session] start room=%s language=%s scenario=%s min=%s max=%s summary_len=%s",
        room_id, language, scenario, min_rounds, max_rounds, len(topic or ""),
    )
    if not topic or not topic.strip():
        raise HTTPException(status_code=400, detail="topic_required")
    if min_rounds < 1 or max_rounds < min_rounds:
        raise HTTPException(status_code=400, detail="invalid_rounds")
    room = await room_manager.get_room(room_id)
    async with room.session_init_lock:
        # If already initialized, do NOT regenerate (idempotent)
        existing_first = next(
            (m.get("content") for m in room.conversation if m.get("role") == "system" and m.get("content")),
            None,
        )
        if existing_first and (room.doc_summary or "").strip() and room.doc_target_rounds:
            logger.info("[topic-session] skip (already initialized) room=%s", room_id)
            return {
                "room_id": room_id,
                "total_rounds": room.doc_target_rounds,
                "first_question": existing_first,
                "skipped": True,
            }

        target_rounds = random.randint(min_rounds, max_rounds)
        summary = topic.strip()

        await room_manager.set_doc_questions(
            room_id,
            [],
            language=language,
            tts_voice=tts_voice,
            summary=summary[:600],
            target_rounds=target_rounds,
            scenario=scenario,
        )
        first_question = await deepseek_service.generate_doc_first_question(
            summary,
            language=language,
            scenario=scenario,
        )
        logger.info(
            "[topic-session] generated first_question? %s target_rounds=%s room=%s",
            bool(first_question), target_rounds, room_id
        )
        if first_question:
            await room_manager.append_system_question(room_id, first_question)
            await _broadcast_ai_question(
                room_id,
                first_question,
                language=language,
                voice_name=tts_voice,
                index=0,
                total=target_rounds,
            )
        await _broadcast_state(room_id)
        logger.info(
            "[topic-session] done room=%s rounds=%s", room_id, target_rounds
        )
        return {
            "room_id": room_id,
            "total_rounds": target_rounds,
            "first_question": first_question,
            "skipped": False,
        }


async def _broadcast(room_id: str, message: Dict[str, Any], target_id: Optional[str] = None):
    room = await room_manager.get_room(room_id)
    # Take a snapshot to avoid "dictionary changed size during iteration"
    targets = list(room.sockets.items())
    for uid, socket in targets:
        if target_id and uid != target_id:
            continue
        try:
            await socket.send_json(message)
        except Exception:
            # ignore broken socket
            pass


@router.post("/rooms/{room_id}/discussion-session")
async def create_discussion_session(room_id: str, body: DiscussionSessionIn):
    """
    初始化“讨论模式”会话：
    - 保存角色列表（含 voice_preset_id）
    - 设置整场讨论 deadline（epoch seconds）
    - 生成话题并通过 ai_speak 广播（kind=topic）
    """
    language = (body.language or "zh").strip() or "zh"
    duration_sec = int(body.duration_sec or 60)
    scenario = (body.scenario or "").strip()
    topic_hint = (body.topic_hint or "").strip()
    roles = [r.model_dump() for r in (body.roles or [])]

    room = await room_manager.get_room(room_id)
    async with room.session_init_lock:
        # Idempotent: if already initialized as discussion with topic + deadline, skip regeneration
        if getattr(room, "mode", "interview") == "discussion" and room.discussion_topic and room.discussion_deadline_at:
            return {
                "room_id": room_id,
                "duration_sec": room.discussion_duration_sec,
                "deadline_at": room.discussion_deadline_at,
                "topic_text": room.discussion_topic,
                "skipped": True,
            }

        deadline_at = time.time() + max(10, duration_sec)
        topic = await discussion_llm.generate_topic(language=language, topic_hint=topic_hint, scenario=scenario)

        await room_manager.init_discussion_session(
            room_id,
            duration_sec=duration_sec,
            deadline_at=deadline_at,
            roles=roles,
            topic=topic,
            language=language,
        )
        # Persist topic in conversation as system message (for reconnect)
        await room_manager.append_system_question(room_id, topic)

        # Choose a voice for topic: prefer first role's preset, else None (use Google default)
        topic_voice_preset_id = None
        if roles:
            topic_voice_preset_id = roles[0].get("voice_preset_id")

        await _broadcast_state(room_id)
        await _broadcast_ai_speak(
            room_id,
            topic,
            kind="topic",
            language=language,
            speaker_role_id=None,
            speaker_name="主持人",
            voice_preset_id=topic_voice_preset_id,
        )
        # Move phase to USER_ANSWERING (frontend still blocks while audio plays)
        await room_manager.set_discussion_phase(room_id, "USER_ANSWERING")
        await _broadcast_state(room_id)

        return {
            "room_id": room_id,
            "duration_sec": duration_sec,
            "deadline_at": deadline_at,
            "topic_text": topic,
            "skipped": False,
        }


@router.post("/tts/preview")
async def tts_preview(body: TtsPreviewIn):
    """
    讨论模式试音：使用 voice_preset_id 映射的 Google voice_name 生成短音频，并上传到存储返回可播放 URL。
    """
    text = (body.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text_required")
    language = (body.language or "zh").strip() or "zh"
    voice_name = resolve_google_voice_name(body.voice_preset_id, language=language)
    audio_content = await tts_service.synthesize(
        text=text,
        language_code=_resolve_language_code(language),
        voice_name=voice_name,
        speaking_rate=1.05,
        pitch=0.0,
        audio_encoding="MP3",
    )
    result = await storage_service.upload_audio(
        file=BytesIO(audio_content),
        user_id="system",
        interview_id="tts-preview",
        file_extension="mp3",
    )
    if not result.get("success"):
        # Storage may be misconfigured on Cloud Run (bucket missing / key lacks permission).
        # Fallback: return audio bytes as base64 so frontend can still play the preview.
        logger.error(
            "[RealtimeRooms] tts_preview upload failed voice=%r err=%r bucket=%r path=%r",
            voice_name,
            result.get("error"),
            result.get("bucket"),
            result.get("path"),
        )
        b64 = base64.b64encode(audio_content).decode("ascii")
        return {
            "audio_url": None,
            "audio_base64": b64,
            "audio_mime": "audio/mpeg",
            "voice_name": voice_name,
            "warning": "upload_failed_fallback_base64",
        }
    return {"audio_url": result.get("url"), "voice_name": voice_name}
