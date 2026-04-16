"""
Interview Service
Handles interview question generation using Qwen API (qwen-turbo) or OpenAI API (GPT-4o-mini)
支持流式和非流式生成
"""
import os
import json
from typing import List, Dict, Optional, AsyncGenerator
from openai import AsyncOpenAI
from app.core.session_prompt_loader import session_prompt_loader

class DeepseekInterviewService:
    """Generates interview questions using Qwen API (qwen-turbo) or OpenAI API (GPT-4o-mini)"""
    
    def __init__(self):
        # 模型配置
        self.model = os.getenv("INTERVIEW_MODEL", "qwen-turbo")
        
        # 选择 API Key 和 Base URL
        qwen_api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
        openai_api_key = os.getenv("OPENAI_API_KEY")
        
        # 优先使用千问，如果没有配置则使用 OpenAI
        if qwen_api_key:
            api_key = qwen_api_key
            # 支持地域配置：cn (北京) 或 intl (新加坡)，默认使用新加坡
            qwen_region = os.getenv("QWEN_REGION", "intl").lower()
            if qwen_region == "cn":
                base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
            else:  # intl (新加坡) 或其他值默认使用新加坡
                base_url = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
            print(f"[Interview] Using Qwen API ({qwen_region.upper()}) with model: {self.model}")
        elif openai_api_key:
            api_key = openai_api_key
            base_url = None  # 使用 OpenAI 默认 URL
            print(f"[Interview] Using OpenAI API with model: {self.model}")
        else:
            print("[Interview] Warning: No API key configured (QWEN_API_KEY/DASHSCOPE_API_KEY or OPENAI_API_KEY)")
            self.client = None
            return
        
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,  # 如果是千问则设置 base_url
            timeout=30.0,  # 30秒超时
        )
        print(f"[Interview] ✓ Initialized with model: {self.model}")

    @staticmethod
    def _normalize_language(language: Optional[str]) -> str:
        lang = (language or "zh").strip().lower()
        if lang.startswith("zh"):
            return "zh"
        if lang.startswith("en"):
            return "en"
        return "ja"

    def _load_session_prompt(
        self,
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
                language=self._normalize_language(language),
                variables=variables,
            )
        except Exception:
            return default_text
    
    async def generate_first_question(self, role: str, system_message: Optional[str] = None, language: str = "zh") -> str:  # 默认使用中文
        """Generate the first interview question (non-stream)"""
        if not system_message:
            system_message = self._load_session_prompt(
                file_stem="session_system",
                section_key="interview.first.system",
                language=language,
                variables={"role": role},
                default_text=f"あなたは専門的な{role}の面接官です。最初の面接質問を提案し、候補者に自己紹介を依頼してください。",
            )
        
        print(f"[Interview] Role: {role}")
        print(f"[Interview] System message: {system_message[:100]}...")
        
        user_content = self._load_session_prompt(
            file_stem="session_user",
            section_key="interview.first.user",
            language=language,
            default_text="请开始面试并提出第一个问题。问题要简洁明确，控制在100字以内。重要：请仅使用中文回答，并务必使用正确的标点符号。",
        )

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_content}
                ],
                max_tokens=150,  # 限制为150 tokens（约100字）
                temperature=0.7
            )
            question = response.choices[0].message.content.strip()
            print(f"[Interview] Generated first question: {question[:80]}...")
            return question
        except Exception as e:
            error_msg = str(e)
            print(f"[Interview] Error generating first question: {e}")
            
            # 检查是否是模型访问权限错误
            if "AccessDenied" in error_msg or "Unpurchased" in error_msg:
                print(f"[Interview] ⚠️ Model access denied. Please check:")
                print(f"  1. Your account has access to model: {self.model}")
                print(f"  2. Try a different model (e.g., qwen-plus, qwen-max, or free models)")
                print(f"  3. Check your DashScope account billing status")
            
            fallback = self._load_session_prompt(
                file_stem="session_meta",
                section_key="interview.first.fallback",
                language=language,
                default_text="您好。请简单自我介绍一下，并谈谈最能体现您能力的一个项目经历。",
            )
            return fallback
    
    async def generate_first_question_stream(
        self, 
        role: str, 
        system_message: Optional[str] = None,
        language: str = "zh",  # 默认使用中文
        framework_config: Optional[Dict[str, str]] = None,
        all_frameworks_summary: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        """流式生成第一个面试问题"""
        if not system_message:
            system_message = self._load_session_prompt(
                file_stem="session_system",
                section_key="interview.first.system",
                language=language,
                variables={"role": role},
                default_text=f"あなたは専門的な{role}の面接官です。最初の面接質問を提案し、候補者に自己紹介を依頼してください。",
            )
        
        # 注入框架约束（如果 system_message 中还没有 framework 列表）
        # 注意：现在 framework 列表已经在 start-stream 时注入到 system_message 中了
        # 这里只处理向后兼容的情况
        if framework_config and all_frameworks_summary:
            # 检查 system_message 中是否已经包含 framework 列表
            if "框架使用规则" not in system_message and "Framework Usage Rules" not in system_message and "フレームワーク使用ルール" not in system_message:
                # 让LLM根据上下文从框架列表中选择合适的框架
                if language.startswith("zh"):
                    system_message += f"\n\n【框架选择要求】\n请根据当前话题内容和面试目标，从以下框架列表中选择一个最适合提出第一个问题的框架。框架范围如下：\n\n{all_frameworks_summary}\n\n请按照你选择的框架的结构来设计第一个问题，但不要在问题中明确提到框架名称。\n\n重要：在问题文本的最后，添加一个标记来标识你使用的框架，格式为：[FRAMEWORK: 框架名称]，例如：[FRAMEWORK: STAR] 或 [FRAMEWORK: CAR]。这个标记不会显示给候选人，仅用于系统记录。"
                elif language.startswith("en"):
                    system_message += f"\n\n【Framework Selection Requirement】\nBased on the current topic and interview objectives, please select the most appropriate framework from the following list for asking the first question:\n\n{all_frameworks_summary}\n\nDesign your first question according to the structure of the framework you selected, but do NOT explicitly mention the framework name in your question.\n\nIMPORTANT: At the end of your question text, add a marker to identify the framework you used, in the format: [FRAMEWORK: FrameworkName], e.g., [FRAMEWORK: STAR] or [FRAMEWORK: CAR]. This marker will not be shown to the candidate, only for system recording."
                else:
                    system_message += f"\n\n【フレームワーク選択要件】\n現在のトピックと面接の目的に基づいて、最初の質問を出すために最も適切なフレームワークを以下のリストから選択してください：\n\n{all_frameworks_summary}\n\n選択したフレームワークの構造に従って最初の質問を設計してください。ただし、質問の中でフレームワーク名を明確に言及しないでください。\n\n重要：質問テキストの最後に、使用したフレームワークを識別するマーカーを追加してください。形式：[FRAMEWORK: フレームワーク名]、例：[FRAMEWORK: STAR] または [FRAMEWORK: CAR]。このマーカーは候補者には表示されず、システム記録のみに使用されます。"
                print(f"[Interview] (Stream) Framework selection mode: LLM will choose from available frameworks")
        elif framework_config:
            # 向后兼容：如果只有framework_config但没有all_frameworks_summary，使用旧逻辑
            method_name = framework_config.get("methodName")
            category = framework_config.get("category")
            if language.startswith("zh"):
                system_message += f"\n\n约束：请按照「{method_name}」框架（属于{category}类）的结构来设计问题，但不要在问题中明确提到框架名称。"
            elif language.startswith("en"):
                system_message += f"\n\nConstraint: Design your question according to the structure of the '{method_name}' framework (Category: {category}), but do NOT explicitly mention the framework name in your question."
            else:
                system_message += f"\n\n制約事項：質問を「{method_name}」フレームワーク（カテゴリ：{category}）の構造に従って設計してください。ただし、質問の中でフレームワーク名を明確に言及しないでください。"
            print(f"[Interview] (Stream) Framework constraint applied: {framework_config.get('methodName')}")
        
        print(f"[Interview] (Stream) 🌊 Starting stream generation...")
        print(f"[Interview] (Stream) Role: {role}, Model: {self.model}, Language: {language}")
        
        user_content = self._load_session_prompt(
            file_stem="session_user",
            section_key="interview.first.user",
            language=language,
            default_text="请开始面试并提出第一个问题。问题要简洁明确，控制在100字以内。重要：请仅使用中文回答，并务必使用正确的标点符号。",
        )
        
        try:
            print(f"[Interview] (Stream) 📡 Sending request to API...")
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_content}
                ],
                max_tokens=150,  # 限制为150 tokens（约100字）
                temperature=0.7,
                stream=True
            )
            
            print(f"[Interview] (Stream) ✅ Stream started, yielding chunks...")
            chunk_count = 0
            total_content = ""
            
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    chunk_count += 1
                    total_content += content
                    yield content
            
            print(f"[Interview] (Stream) 🏁 Stream completed! Total chunks: {chunk_count}, Total chars: {len(total_content)}")
            print(f"[Interview] (Stream) 📄 Full question: {total_content}")
                    
        except Exception as e:
            error_msg = str(e)
            print(f"[Interview] Stream error: {e}")
            
            # 检查是否是模型访问权限错误
            if "AccessDenied" in error_msg or "Unpurchased" in error_msg:
                print(f"[Interview] ⚠️ Model access denied. Please check:")
                print(f"  1. Your account has access to model: {self.model}")
                print(f"  2. Try a different model (e.g., qwen-plus, qwen-max, or free models)")
                print(f"  3. Check your DashScope account billing status")
            
            fallback = self._load_session_prompt(
                file_stem="session_meta",
                section_key="interview.first.fallback",
                language=language,
                default_text="您好。请简单自我介绍一下，并谈谈最能体现您能力的一个项目经历。",
            )
            for char in fallback:
                yield char
    
    async def generate_next_question(
        self, 
        conversation_history: List[Dict[str, str]],
        user_answer: str,
        role: str,
        system_message: Optional[str] = None,
        language: str = "zh"  # 默认使用中文
    ) -> str:
        """Generate the next interview question based on conversation history"""
        if not system_message:
            system_message = self._load_session_prompt(
                file_stem="session_system",
                section_key="interview.next.system",
                language=language,
                variables={"role": role},
                default_text=f"あなたは専門的な{role}の面接官です。候補者の回答に基づいて、深い追及質問または次の関連質問を提出してください。",
            )
        
        instruction = self._load_session_prompt(
            file_stem="session_user",
            section_key="interview.next.user",
            language=language,
            default_text="请根据候选人的回答，提出下一个问题。问题要简洁明确，控制在150字以内。重要：不要包含任何对回答的反馈或建议。请仅使用中文回答，并务必使用正确的标点符号。",
        )
        
        messages = [{"role": "system", "content": system_message}]
        
        # Add conversation history
        for turn in conversation_history[-5:]:  # Last 5 turns for context
            if turn["role"] == "system":
                messages.append({"role": "assistant", "content": turn["content"]})
            else:
                messages.append({"role": "user", "content": turn["content"]})
        
        # Add current answer
        messages.append({"role": "user", "content": user_answer})
        messages.append({"role": "system", "content": instruction})
        
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=200,  # 限制为200 tokens（约150字）
                temperature=0.7
            )
            question = response.choices[0].message.content.strip()
            print(f"[Interview] Generated next question: {question[:50]}...")
            return question
        except Exception as e:
            print(f"[Interview] Error generating next question: {e}")
            return self._load_session_prompt(
                file_stem="session_meta",
                section_key="interview.next.fallback",
                language=language,
                default_text="请详细介绍一下您的相关经验？",
            )

    async def generate_doc_questions(
        self,
        doc_text: str,
        *,
        language: str = "zh",  # 默认使用中文
        min_rounds: int = 5,
        max_rounds: int = 7
    ) -> List[str]:
        if not self.client:
            return ["Please introduce yourself."] * max(1, min_rounds)

        rounds = max(min_rounds, min(max_rounds, 7))
        user_instruction = self._load_session_prompt(
            file_stem="session_user",
            section_key="interview.doc_questions.user",
            language=language,
            default_text="请根据以下资料生成面试问题列表。问题要简洁明确，每个问题一句话，且只用中文输出。只返回 JSON 数组。",
        )
        system_message = self._load_session_prompt(
            file_stem="session_system",
            section_key="interview.doc_questions.system",
            language=language,
            default_text=(
                "You are an interview question generator. "
                "Do not include explanations, numbering, or extra text."
            ),
        )
        user_message = (
            f"{user_instruction}\n"
            f"目标轮数: {rounds}\n"
            f"资料内容:\n{doc_text}"
        )

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.4,
                max_tokens=800,
            )
            raw = (response.choices[0].message.content or "").strip()
            questions = json.loads(raw)
            if isinstance(questions, list):
                cleaned = [str(q).strip() for q in questions if str(q).strip()]
                if cleaned:
                    return cleaned[:rounds]
        except Exception:
            pass

        fallback_raw = self._load_session_prompt(
            file_stem="session_meta",
            section_key="interview.doc_questions.fallback_list",
            language=language,
            default_text="请简要介绍这份材料的核心内容。",
        )
        fallback = [line.strip("- ").strip() for line in fallback_raw.splitlines() if line.strip()]
        if not fallback:
            fallback = ["请简要介绍这份材料的核心内容。"]
        return fallback[:rounds]

    async def generate_doc_first_question(
        self,
        doc_text: str,
        *,
        language: str = "zh",  # 默认使用中文
        scenario: Optional[str] = None
    ) -> str:
        if not self.client:
            return await self.generate_first_question("document interviewer", None, language)

        user_instruction = self._load_session_prompt(
            file_stem="session_user",
            section_key="interview.doc_first.user",
            language=language,
            default_text="请根据以下资料和场景生成第一个面试问题，要求简洁明确，只输出一个中文问题。",
        )

        system_message = self._load_session_prompt(
            file_stem="session_system",
            section_key="interview.doc_first.system",
            language=language,
            default_text=(
                "You are an interviewer. Ask a concise first question grounded in the document. "
                "Do not include explanations or extra text."
            ),
        )
        user_message = (
            f"{user_instruction}\n"
            f"Scenario: {scenario or ''}\n"
            f"Document:\n{doc_text}"
        )

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.5,
                max_tokens=200,
            )
            question = (response.choices[0].message.content or "").strip()
            if question:
                return question
        except Exception:
            pass

        return await self.generate_first_question("document interviewer", None, language)
    
    async def generate_next_question_stream(
        self, 
        conversation_history: List[Dict[str, str]],
        user_answer: str,
        role: str,
        system_message: Optional[str] = None,
        language: str = "zh",  # 默认使用中文
        framework_config: Optional[Dict[str, str]] = None,
        all_frameworks_summary: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        """流式生成下一个面试问题"""
        import time
        call_start = time.time()
        
        if not system_message:
            system_message = self._load_session_prompt(
                file_stem="session_system",
                section_key="interview.next.system",
                language=language,
                variables={"role": role},
                default_text=f"あなたは専門的な{role}の面接官です。候補者の回答に基づいて、深い追及質問または次の関連質問を提出してください。",
            )
        
        # 注入框架约束
        if framework_config and all_frameworks_summary:
            # 让LLM根据上下文从框架列表中选择合适的框架
            if language.startswith("zh"):
                system_message += f"\n\n【框架选择要求】\n请根据上一个问题和候选人的回答，以及当前话题内容，从以下框架列表中选择一个最适合提出下一个问题的框架。框架范围如下：\n\n{all_frameworks_summary}\n\n请按照你选择的框架的结构来设计下一个问题，但不要在问题中明确提到框架名称。\n\n重要：在问题文本的最后，添加一个标记来标识你使用的框架，格式为：[FRAMEWORK: 框架名称]，例如：[FRAMEWORK: STAR] 或 [FRAMEWORK: CAR]。这个标记不会显示给候选人，仅用于系统记录。"
            elif language.startswith("en"):
                system_message += f"\n\n【Framework Selection Requirement】\nBased on the previous question and candidate's answer, as well as the current topic, please select the most appropriate framework from the following list for asking the next question:\n\n{all_frameworks_summary}\n\nDesign your next question according to the structure of the framework you selected, but do NOT explicitly mention the framework name in your question.\n\nIMPORTANT: At the end of your question text, add a marker to identify the framework you used, in the format: [FRAMEWORK: FrameworkName], e.g., [FRAMEWORK: STAR] or [FRAMEWORK: CAR]. This marker will not be shown to the candidate, only for system recording."
            else:
                system_message += f"\n\n【フレームワーク選択要件】\n前の質問と候補者の回答、および現在のトピックに基づいて、次の質問を出すために最も適切なフレームワークを以下のリストから選択してください：\n\n{all_frameworks_summary}\n\n選択したフレームワークの構造に従って次の質問を設計してください。ただし、質問の中でフレームワーク名を明確に言及しないでください。\n\n重要：質問テキストの最後に、使用したフレームワークを識別するマーカーを追加してください。形式：[FRAMEWORK: フレームワーク名]、例：[FRAMEWORK: STAR] または [FRAMEWORK: CAR]。このマーカーは候補者には表示されず、システム記録のみに使用されます。"
            print(f"[Interview] (Stream) Framework selection mode: LLM will choose from available frameworks")
        elif framework_config:
            # 向后兼容：如果只有framework_config但没有all_frameworks_summary，使用旧逻辑
            method_name = framework_config.get("methodName")
            category = framework_config.get("category")
            if language.startswith("zh"):
                system_message += f"\n\n约束：请按照「{method_name}」框架（属于{category}类）的结构来设计下一个问题，但不要在问题中明确提到框架名称。"
            elif language.startswith("en"):
                system_message += f"\n\nConstraint: Design your next question according to the structure of the '{method_name}' framework (Category: {category}), but do NOT explicitly mention the framework name in your question."
            else:
                system_message += f"\n\n制約事項：次の質問を「{method_name}」フレームワーク（カテゴリ：{category}）の構造に従って設計してください。ただし、質問の中でフレームワーク名を明確に言及しないでください。"
            print(f"[Interview] (Stream) Framework constraint applied: {method_name}")
        
        instruction = self._load_session_prompt(
            file_stem="session_user",
            section_key="interview.next.stream.user",
            language=language,
            default_text="请根据候选人的回答，提出下一个问题。问题要简洁明确，控制在100字以内。重要：不要包含任何对回答的反馈或建议。请仅使用中文回答，并务必使用正确的标点符号。",
        )
            
        # ⚡ 优化：将instruction整合到system message中，避免重复的system role
        system_message_with_instruction = f"{system_message}\n\n{instruction}"
        
        messages = [{"role": "system", "content": system_message_with_instruction}]
        
        # Add conversation history (只取最后3轮，减少token消耗)
        for turn in conversation_history[-3:]:  # Last 3 turns for context
            if turn["role"] == "system":
                messages.append({"role": "assistant", "content": turn["content"]})
            else:
                messages.append({"role": "user", "content": turn["content"]})
        
        # Add current answer
        messages.append({"role": "user", "content": user_answer})
        
        print(f"[Interview] (Stream) 📊 Total messages: {len(messages)}, Total chars: {sum(len(m['content']) for m in messages)}")
        
        try:
            print(f"[Interview] (Stream) 📡 API call started at {time.time():.3f}")
            import asyncio
            
            # ⚡ 创建API调用任务
            async def api_call_with_timeout():
                stream = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=150,  # 减少到150 tokens（约100字）
                    temperature=0.7,
                    stream=True
                )
                
                first_chunk = True
                async for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        if first_chunk:
                            ttfb = (time.time() - call_start) * 1000
                            print(f"[Interview] (Stream) ⚡ API TTFB: {ttfb:.1f}ms")
                            first_chunk = False
                        content = chunk.choices[0].delta.content
                        yield content
            
            # 异步迭代并处理超时
            async for content in api_call_with_timeout():
                yield content
                    
        except asyncio.TimeoutError:
            elapsed = (time.time() - call_start) * 1000
            print(f"[Interview] ⚠️ API timeout after {elapsed:.1f}ms, using fallback")
            fallback = self._load_session_prompt(
                file_stem="session_meta",
                section_key="interview.next.stream.fallback",
                language=language,
                default_text="关于在这个项目中遇到的最大挑战，能否请您再详细谈谈？",
            )
            for char in fallback:
                yield char
        except Exception as e:
            elapsed = (time.time() - call_start) * 1000
            error_msg = str(e)
            print(f"[Interview] ❌ Stream error after {elapsed:.1f}ms: {e}")
            
            # 检查是否是模型访问权限错误
            if "AccessDenied" in error_msg or "Unpurchased" in error_msg:
                print(f"[Interview] ⚠️ Model access denied. Please check:")
                print(f"  1. Your account has access to model: {self.model}")
                print(f"  2. Try a different model (e.g., qwen-plus, qwen-max, or free models)")
                print(f"  3. Check your DashScope account billing status")
            
            fallback = self._load_session_prompt(
                file_stem="session_meta",
                section_key="interview.next.stream.fallback",
                language=language,
                default_text="关于在这个项目中遇到的最大挑战，能否请您再详细谈谈？",
            )
            for char in fallback:
                yield char

