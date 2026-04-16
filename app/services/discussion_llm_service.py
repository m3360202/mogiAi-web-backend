"""
讨论模式：LLM 话题生成 + 选角回复生成

实现原则：
- 复用现有环境变量（QWEN_API_KEY/DASHSCOPE_API_KEY 或 OPENAI_API_KEY）
- 产出严格 JSON，便于后端解析
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from openai import AsyncOpenAI
from app.core.session_prompt_loader import session_prompt_loader


@dataclass(frozen=True)
class PickRoleResult:
    selected_role_id: str
    reply_text: str
    reason: str = ""


class DiscussionLLMService:
    def __init__(self) -> None:
        self.model = os.getenv("DISCUSSION_MODEL") or os.getenv("INTERVIEW_MODEL", "qwen-turbo")

        qwen_api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
        openai_api_key = os.getenv("OPENAI_API_KEY")

        if qwen_api_key:
            api_key = qwen_api_key
            qwen_region = os.getenv("QWEN_REGION", "intl").lower()
            if qwen_region == "cn":
                base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
            else:
                base_url = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
        elif openai_api_key:
            api_key = openai_api_key
            base_url = None
        else:
            self.client = None
            return

        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=30.0)

    @staticmethod
    def _normalize_language(language: str) -> str:
        lang = (language or "zh").strip().lower()
        if lang.startswith("ja"):
            return "ja"
        if lang.startswith("en"):
            return "en"
        return "zh"

    def _topic_prompt_bundle(self, language: str) -> Tuple[str, Dict[str, Any], str]:
        lang = self._normalize_language(language)
        try:
            sys = session_prompt_loader.load_section(
                file_stem="session_system",
                section_key="discussion.topic.system",
                language=lang,
            ).strip()
            fallback = session_prompt_loader.load_section(
                file_stem="session_meta",
                section_key="discussion.topic.fallback",
                language=lang,
            ).strip()
            req_text = session_prompt_loader.load_section(
                file_stem="session_meta",
                section_key="discussion.topic.requirements",
                language=lang,
            ).strip()
            requirements = [line.strip("- ").strip() for line in req_text.splitlines() if line.strip()]
            return (
                sys,
                {
                    "language": language,
                    "requirements": requirements,
                },
                fallback,
            )
        except Exception:
            return (
                "你是讨论主持人。请生成一个可辩论的话题，格式：话题：<一句话命题>。",
                {"language": language, "requirements": ["输出中文", "一句话命题"]},
                "话题：在工作汇报中，先给结论再展开细节比先铺垫背景更有效。",
            )

    def _reply_prompt_bundle(self, language: str) -> Tuple[str, Dict[str, str], str]:
        lang = self._normalize_language(language)
        try:
            sys = session_prompt_loader.load_section(
                file_stem="session_system",
                section_key="discussion.reply.system",
                language=lang,
            ).strip()
            fallback = session_prompt_loader.load_section(
                file_stem="session_meta",
                section_key="discussion.reply.fallback",
                language=lang,
            ).strip()
            schema_raw = session_prompt_loader.load_section(
                file_stem="session_meta",
                section_key="discussion.reply.schema",
                language=lang,
            )
            schema_obj = json.loads(schema_raw)
            if not isinstance(schema_obj, dict):
                schema_obj = {}
            return sys, {str(k): str(v) for k, v in schema_obj.items()}, fallback
        except Exception:
            return (
                "你是一个多角色讨论系统。只输出 JSON。",
                {
                    "selected_role_id": "必须是 roles 里的 role_id 之一",
                    "reply_text": "中文回复，建议 3-6 句",
                    "reason": "可选",
                },
                "我理解你的立场。你可以再补充一个具体事实来增强说服力。",
            )

    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        if not text:
            return None
        s = text.strip()
        # Try direct JSON first
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        # Try to extract first {...} block
        m = re.search(r"\{[\s\S]*\}", s)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
        return None

    def _detect_preferred_role(self, roles: List[Dict[str, Any]], user_answer: str) -> Tuple[Optional[str], str]:
        """
        Heuristic preference detector.

        If user explicitly addresses / requests a role (by name or role_id), prefer that role.
        Returns (preferred_role_id, reason).
        """
        s = (user_answer or "").strip()
        if not s:
            return None, ""

        lowered = s.lower()

        def _norm(x: str) -> str:
            # normalize for loose matching
            return re.sub(r"[\s\W_]+", "", (x or "").lower())

        norm_text = _norm(s)

        mention_hints = [
            "请",
            "让",
            "由",
            "麻烦",
            "希望",
            "想听",
            "更想听",
            "我更认同",
            "我更倾向",
            "你怎么看",
            "你觉得",
            "回答一下",
            "来回答",
            "来说说",
        ]

        best: Tuple[int, Optional[str], str] = (10**9, None, "")

        for r in roles or []:
            rid = str(r.get("role_id") or r.get("id") or "").strip()
            name = str(r.get("name") or "").strip()
            if not rid and not name:
                continue

            candidates: List[Tuple[str, str]] = []
            if rid:
                candidates.append((rid, "role_id"))
            if name:
                candidates.append((name, "name_full"))
                # short alias: before '(' or first token
                short = name.split("(")[0].strip()
                if short:
                    candidates.append((short, "name_short"))
                first_token = name.split()[0].strip()
                if first_token and first_token != short:
                    candidates.append((first_token, "name_token"))

            for cand, kind in candidates:
                if not cand:
                    continue
                # Prefer explicit patterns like "请Sarah回答"
                hit_pos = -1
                if any(h in s and cand in s for h in mention_hints):
                    hit_pos = s.find(cand)
                if hit_pos < 0:
                    # loose match (normalized)
                    nc = _norm(cand)
                    if nc and nc in norm_text:
                        hit_pos = norm_text.find(nc)
                if hit_pos >= 0 and hit_pos < best[0]:
                    best = (hit_pos, rid or None, f"matched_{kind}:{cand}")

        return best[1], best[2]

    async def generate_topic(self, *, language: str = "zh", topic_hint: str = "", scenario: str = "") -> str:
        sys, base_user, fallback = self._topic_prompt_bundle(language)
        user = {
            **base_user,
            "hint": topic_hint,
            "scenario": scenario,
        }
        if not self.client:
            return fallback
        try:
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": sys},
                    {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
                ],
                temperature=0.7,
                max_tokens=120,
            )
            text = (resp.choices[0].message.content or "").strip()
            return text or fallback
        except Exception:
            return fallback

    async def pick_role_and_reply(
        self,
        *,
        roles: List[Dict[str, Any]],
        topic: str,
        user_answer: str,
        language: str = "zh",
    ) -> PickRoleResult:
        # Fallbacks if client is missing
        role_ids = [str(r.get("role_id") or r.get("id") or "").strip() for r in (roles or [])]
        role_ids = [x for x in role_ids if x]
        fallback_role_id = role_ids[0] if role_ids else "official-1"
        sys, schema, fallback_reply = self._reply_prompt_bundle(language)

        if not self.client:
            return PickRoleResult(
                selected_role_id=fallback_role_id,
                reply_text=fallback_reply,
                reason="fallback_no_client",
            )

        # Provide a concise roles summary for the model
        role_summary = []
        for r in roles or []:
            rid = str(r.get("role_id") or r.get("id") or "").strip()
            if not rid:
                continue
            role_summary.append(
                {
                    "role_id": rid,
                    "name": r.get("name") or "",
                    "personality": r.get("personality") or "",
                    "expertise": r.get("expertise") or "",
                    "tone": r.get("tone") or "",
                }
            )

        preferred_role_id, preferred_reason = self._detect_preferred_role(roles or [], user_answer or "")
        if preferred_role_id and role_ids and preferred_role_id not in role_ids:
            preferred_role_id = None
            preferred_reason = ""

        user = {
            "language": language,
            "topic": topic,
            "user_answer": user_answer,
            "roles": role_summary,
            "preferred_role_id": preferred_role_id,
            "preferred_role_reason": preferred_reason,
            "output_schema": schema,
        }

        try:
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": sys},
                    {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
                ],
                temperature=0.7,
                max_tokens=400,
            )
            raw = (resp.choices[0].message.content or "").strip()
            obj = self._extract_json(raw) or {}
            selected = str(obj.get("selected_role_id") or "").strip() or fallback_role_id
            if role_ids and selected not in role_ids:
                selected = fallback_role_id
            reply = str(obj.get("reply_text") or "").strip()
            if not reply:
                reply = fallback_reply
            reason = str(obj.get("reason") or "").strip()
            return PickRoleResult(selected_role_id=selected, reply_text=reply, reason=reason)
        except Exception:
            return PickRoleResult(
                selected_role_id=fallback_role_id,
                reply_text=fallback_reply,
                reason="fallback_exception",
            )

