"""
In-memory realtime room manager for WebSocket chat + WebRTC signaling.
For production scale, replace with Redis-backed state.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import time

from fastapi import WebSocket


@dataclass
class Participant:
    user_id: str
    display_name: str
    role: str = "participant"
    weight: int = 0  # 权重，每次请求后+1，权重低的优先

@dataclass
class SpeakRequest:
    user_id: str
    requested_at: float
    has_spoken: bool
    seq: int
    weight: int = 0  # 用户权重


@dataclass
class RoomState:
    room_id: str
    participants: Dict[str, Participant] = field(default_factory=dict)
    sockets: Dict[str, WebSocket] = field(default_factory=dict)
    active_speaker: Optional[str] = None
    speak_queue: List[SpeakRequest] = field(default_factory=list)
    spoken_users: set[str] = field(default_factory=set)
    request_seq: int = 0
    active_speaker_started: bool = False
    active_speaker_timeout_task: Optional[asyncio.Task] = None

    # Session mode: "interview" (existing) or "discussion" (new)
    mode: str = "interview"

    # Discussion session config/state (optional; valid when mode == "discussion")
    discussion_duration_sec: int = 60
    discussion_deadline_at: Optional[float] = None  # epoch seconds
    discussion_phase: str = "SETUP"  # SETUP/AI_TOPIC_PLAYING/USER_ANSWERING/AI_DECIDING/AI_REPLY_PLAYING/RESULT_READY
    discussion_result_ready: bool = False
    # Selected AI roles (persist in-memory for reconnect UX)
    # Each item is an app-level dict with at least: role_id, name, personality, expertise, tone, voice_preset_id
    discussion_roles: List[Dict[str, Any]] = field(default_factory=list)
    discussion_topic: Optional[str] = None
    discussion_language: str = "zh"
    doc_questions: List[str] = field(default_factory=list)
    doc_question_index: int = -1
    doc_language: str = "zh"  # 默认使用中文
    doc_tts_voice: Optional[str] = None
    doc_summary: Optional[str] = None
    doc_scenario: Optional[str] = None
    doc_target_rounds: int = 0
    doc_current_round: int = 0
    # Conversation items:
    # - system: {role:"system", content:"..."}
    # - user:   {role:"user", content:"...", user_id:"...", display_name:"..."}
    # - assistant: {role:"assistant", content:"...", ai_role_id:"...", ai_role_name:"..."}
    conversation: List[Dict[str, Any]] = field(default_factory=list)
    last_ai_speak: Optional[Dict[str, Any]] = None
    session_init_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class RealtimeRoomManager:
    def __init__(self) -> None:
        self._rooms: Dict[str, RoomState] = {}
        self._lock = asyncio.Lock()

    async def get_room(self, room_id: str) -> RoomState:
        async with self._lock:
            if room_id not in self._rooms:
                self._rooms[room_id] = RoomState(room_id=room_id)
            return self._rooms[room_id]

    async def join(self, room_id: str, user_id: str, socket: WebSocket, display_name: str, role: str) -> RoomState:
        room = await self.get_room(room_id)
        # If the same user reconnects, close the previous socket to avoid dangling entries.
        existing = room.sockets.get(user_id)
        if existing and existing is not socket:
            try:
                await existing.close()
            except Exception:
                pass
        room.participants[user_id] = Participant(user_id=user_id, display_name=display_name, role=role)
        room.sockets[user_id] = socket
        return room

    async def leave(self, room_id: str, user_id: str, socket: Optional[WebSocket] = None) -> Optional[str]:
        room = await self.get_room(room_id)
        # If a stale socket disconnects (after a reconnect), don't remove the active session.
        current_socket = room.sockets.get(user_id)
        if socket is not None and current_socket is not None and current_socket is not socket:
            return None

        room.participants.pop(user_id, None)
        room.sockets.pop(user_id, None)

        if room.speak_queue:
            room.speak_queue = [req for req in room.speak_queue if req.user_id != user_id]

        if room.active_speaker == user_id:
            room.active_speaker = None
            room.active_speaker_started = False
            self._cancel_start_timeout(room)
            next_speaker = self._assign_next_speaker(room)
            
            # 检查是否所有用户都已退出，如果是则清空房间信息
            async with self._lock:
                if not room.participants and not room.sockets:
                    # 清空房间状态
                    room.active_speaker = None
                    room.active_speaker_started = False
                    room.speak_queue = []
                    room.spoken_users = set()
                    room.request_seq = 0
                    room.doc_questions = []
                    room.doc_question_index = -1
                    room.doc_current_round = 0
                    room.doc_target_rounds = 0
                    room.conversation = []
                    room.last_ai_speak = None
                    room.doc_summary = None
                    room.doc_scenario = None
                    room.discussion_language = "zh"
                    self._cancel_start_timeout(room)
                    # 删除房间
                    self._rooms.pop(room_id, None)
            
            return next_speaker
        
        # 检查是否所有用户都已退出（即使不是active_speaker）
        async with self._lock:
            if not room.participants and not room.sockets:
                # 清空房间状态
                room.active_speaker = None
                room.active_speaker_started = False
                room.speak_queue = []
                room.spoken_users = set()
                room.request_seq = 0
                room.doc_questions = []
                room.doc_question_index = -1
                room.doc_current_round = 0
                room.doc_target_rounds = 0
                room.conversation = []
                room.last_ai_speak = None
                room.doc_summary = None
                room.doc_scenario = None
                room.discussion_language = "zh"
                self._cancel_start_timeout(room)
                # 删除房间
                self._rooms.pop(room_id, None)
        
        return None

    async def request_speak(self, room_id: str, user_id: str, payload: Optional[Dict[str, Any]] = None) -> None:
        room = await self.get_room(room_id)
        if room.active_speaker == user_id:
            return

        payload = payload or {}
        requested_at = float(payload.get("requested_at") or time.time() * 1000)
        has_spoken = bool(payload.get("has_spoken")) or (user_id in room.spoken_users)

        # 获取或创建participant，增加权重
        participant = room.participants.get(user_id)
        if participant:
            participant.weight += 1
        else:
            # 如果participant不存在，创建一个（理论上不应该发生）
            participant = Participant(user_id=user_id, display_name="", role="participant", weight=1)
            room.participants[user_id] = participant

        existing = next((req for req in room.speak_queue if req.user_id == user_id), None)
        if existing:
            existing.requested_at = requested_at
            existing.has_spoken = has_spoken
            existing.weight = participant.weight
        else:
            room.request_seq += 1
            room.speak_queue.append(SpeakRequest(
                user_id=user_id,
                requested_at=requested_at,
                has_spoken=has_spoken,
                seq=room.request_seq,
                weight=participant.weight,
            ))

        self._sort_queue(room)
        if room.active_speaker is None:
            self._assign_next_speaker(room)

    async def stop_speak(self, room_id: str, user_id: str, payload: Optional[Dict[str, Any]] = None) -> Optional[str]:
        room = await self.get_room(room_id)
        payload = payload or {}
        reason = str(payload.get("reason") or "")

        if reason in {"completed"}:
            room.spoken_users.add(user_id)

        if user_id in [req.user_id for req in room.speak_queue]:
            room.speak_queue = [req for req in room.speak_queue if req.user_id != user_id]

        if room.active_speaker == user_id:
            room.active_speaker = None
            room.active_speaker_started = False
            self._cancel_start_timeout(room)
            # 如果是单用户场景，不自动分配下一个speaker，让按钮重新可用
            real_users = [p for p in room.participants.values() if p.role != "host"]
            if len(real_users) <= 1:
                return None
            return self._assign_next_speaker(room)
        return None

    async def start_speak(self, room_id: str, user_id: str) -> None:
        room = await self.get_room(room_id)
        if room.active_speaker == user_id:
            room.active_speaker_started = True
            self._cancel_start_timeout(room)
            return None

    def _assign_next_speaker(self, room: RoomState) -> Optional[str]:
        if room.speak_queue:
            self._sort_queue(room)
            next_req = room.speak_queue.pop(0)
            room.active_speaker = next_req.user_id
            room.active_speaker_started = False
            self._schedule_start_timeout(room)
            return room.active_speaker
        return None

    def _sort_queue(self, room: RoomState) -> None:
        # 排序规则：1. 权重低的优先 2. 权重相同则按响应时间（requested_at）早的优先 3. 最后按seq
        room.speak_queue.sort(key=lambda req: (req.weight, req.requested_at, req.seq))

    def _cancel_start_timeout(self, room: RoomState) -> None:
        task = room.active_speaker_timeout_task
        if task and not task.done():
            task.cancel()
        room.active_speaker_timeout_task = None

    def _schedule_start_timeout(self, room: RoomState) -> None:
        self._cancel_start_timeout(room)

        async def _timeout() -> None:
            try:
                await asyncio.sleep(5)
                if room.active_speaker and not room.active_speaker_started:
                    await self.stop_speak(room.room_id, room.active_speaker, {"reason": "timeout"})
            except asyncio.CancelledError:
                return

        room.active_speaker_timeout_task = asyncio.create_task(_timeout())

    async def get_state(self, room_id: str) -> Dict[str, Any]:
        room = await self.get_room(room_id)
        return {
            "room_id": room.room_id,
            "participants": [
                {
                    "user_id": p.user_id,
                    "display_name": p.display_name,
                    "role": p.role,
                    "weight": p.weight
                }
                for p in room.participants.values()
            ],
            "active_speaker": room.active_speaker,
            "speak_queue": [req.user_id for req in room.speak_queue],
            "doc_question_index": room.doc_question_index,
            "doc_questions_total": len(room.doc_questions),
            "doc_current_round": room.doc_current_round,
            "doc_target_rounds": room.doc_target_rounds,
            "conversation": list(room.conversation),
            "last_ai_speak": dict(room.last_ai_speak) if room.last_ai_speak else None,
            "mode": room.mode,
            "discussion": {
                "duration_sec": room.discussion_duration_sec,
                "deadline_at": room.discussion_deadline_at,
                "phase": room.discussion_phase,
                "result_ready": room.discussion_result_ready,
                "roles": list(room.discussion_roles),
                "topic": room.discussion_topic,
                "language": room.discussion_language,
            },
        }

    async def set_doc_questions(
        self,
        room_id: str,
        questions: List[str],
        *,
        language: str = "zh",  # 默认使用中文
        tts_voice: Optional[str] = None,
        summary: Optional[str] = None,
        target_rounds: Optional[int] = None,
        scenario: Optional[str] = None
    ) -> None:
        room = await self.get_room(room_id)
        room.mode = "interview"
        room.doc_questions = questions
        room.doc_question_index = -1
        room.doc_language = language
        room.doc_tts_voice = tts_voice
        room.doc_summary = summary
        room.doc_scenario = scenario
        room.doc_target_rounds = int(target_rounds or len(questions))
        room.doc_current_round = 0
        room.conversation = []
        room.last_ai_speak = None
        # reset discussion state
        room.discussion_phase = "SETUP"
        room.discussion_result_ready = False
        room.discussion_roles = []
        room.discussion_topic = None
        room.discussion_deadline_at = None
        room.discussion_language = "zh"

    async def init_discussion_session(
        self,
        room_id: str,
        *,
        duration_sec: int,
        deadline_at: float,
        roles: List[Dict[str, Any]],
        topic: str,
        language: str,
    ) -> None:
        room = await self.get_room(room_id)
        room.mode = "discussion"
        room.discussion_duration_sec = int(duration_sec or 60)
        room.discussion_deadline_at = float(deadline_at)
        room.discussion_roles = list(roles or [])
        room.discussion_topic = topic
        room.discussion_language = str(language or "zh")
        room.discussion_phase = "AI_TOPIC_PLAYING"
        room.discussion_result_ready = False
        # Reset interview/doc state and conversation for a clean discussion run
        room.doc_questions = []
        room.doc_question_index = -1
        room.doc_current_round = 0
        room.doc_target_rounds = 0
        room.doc_summary = None
        room.doc_scenario = None
        room.doc_tts_voice = None
        room.conversation = []
        room.last_ai_speak = None

    async def set_discussion_phase(self, room_id: str, phase: str) -> None:
        room = await self.get_room(room_id)
        room.discussion_phase = str(phase or room.discussion_phase)

    async def mark_discussion_result_ready(self, room_id: str, ready: bool = True) -> None:
        room = await self.get_room(room_id)
        room.discussion_result_ready = bool(ready)
        if ready:
            room.discussion_phase = "RESULT_READY"

    async def append_assistant_reply(self, room_id: str, reply: str, *, ai_role_id: str, ai_role_name: str) -> None:
        room = await self.get_room(room_id)
        room.conversation.append(
            {
                "role": "assistant",
                "content": reply,
                "ai_role_id": ai_role_id,
                "ai_role_name": ai_role_name,
            }
        )

    async def advance_doc_question(self, room_id: str) -> Optional[Dict[str, Any]]:
        room = await self.get_room(room_id)
        if not room.doc_questions:
            return None
        next_index = room.doc_question_index + 1
        if next_index >= len(room.doc_questions):
            return None
        room.doc_question_index = next_index
        return {
            "question": room.doc_questions[next_index],
            "index": next_index,
            "total": len(room.doc_questions),
            "language": room.doc_language,
            "tts_voice": room.doc_tts_voice,
        }

    async def append_system_question(self, room_id: str, question: str) -> None:
        room = await self.get_room(room_id)
        room.conversation.append({"role": "system", "content": question})

    async def append_user_answer(self, room_id: str, answer: str, *, user_id: str, display_name: str) -> None:
        room = await self.get_room(room_id)
        room.conversation.append(
            {
                "role": "user",
                "content": answer,
                "user_id": user_id,
                "display_name": display_name,
            }
        )
        room.doc_current_round += 1

    async def set_last_ai_speak(self, room_id: str, payload: Optional[Dict[str, Any]]) -> None:
        room = await self.get_room(room_id)
        room.last_ai_speak = dict(payload) if payload else None

    async def get_doc_context(self, room_id: str) -> Dict[str, Any]:
        room = await self.get_room(room_id)
        return {
            "summary": room.doc_summary or "",
            "language": room.doc_language,
            "tts_voice": room.doc_tts_voice,
            "scenario": room.doc_scenario or "",
            "target_rounds": room.doc_target_rounds,
            "current_round": room.doc_current_round,
            "conversation": list(room.conversation),
        }


room_manager = RealtimeRoomManager()
