"""
Fast Interview Evaluator - 快速面试评估服务
一次LLM调用获取所有维度的评分和评语
使用 v3/content 预设规则
"""
import json
import os
import re
from pathlib import Path
from typing import Dict, Any, List, Optional
from openai import AsyncOpenAI
from pydantic import BaseModel


class DimensionScore(BaseModel):
    """单个维度的评分"""
    score: int  # 0-100分（与v3体系对齐）
    brief_feedback: str  # 简要评语 (20-30字)
    detailed_feedback: str  # 详细反馈（包含详细评价和改进建议）


class FastEvaluationResult(BaseModel):
    """快速评估结果"""
    overall_score: float  # 总分 0-100（平均分）
    overall_brief: str  # 整体简评 (30-50字)
    dimensions: Dict[str, DimensionScore]  # 各维度评分
    # 6个维度: clarity/evidence/impact/engagement + verbal_performance/visual_performance


class FastInterviewEvaluator:
    """快速面试评估器 - 一次LLM调用搞定所有评估，使用v3/content规则"""
    
    def __init__(self):
        """初始化评估器"""
        # 优先使用千问
        qwen_api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
        openai_api_key = os.getenv("OPENAI_API_KEY")
        
        if not qwen_api_key and not openai_api_key:
            raise ValueError("QWEN_API_KEY/DASHSCOPE_API_KEY or OPENAI_API_KEY must be configured")
        
        if qwen_api_key:
            api_key = qwen_api_key
            # 支持地域配置：cn (北京) 或 intl (新加坡)，默认使用新加坡
            qwen_region = os.getenv("QWEN_REGION", "intl").lower()
            if qwen_region == "cn":
                base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
            else:  # intl (新加坡) 或其他值默认使用新加坡
                base_url = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
            self.model = "qwen-turbo"
            provider = f"Qwen ({qwen_region.upper()})"
        else:
            api_key = openai_api_key
            base_url = None
            self.model = "gpt-4o-mini"  # 备用 OpenAI
            provider = "OpenAI"
        
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=60.0,  # 60秒超时
        )
        print(f"[FastEvaluator] ✓ Initialized with {provider} model: {self.model}")
        
        # v3/content 的4个评估维度（LLM评测）
        self.content_dimensions = {
            "clarity": "明确性",
            "evidence": "根据",
            "impact": "影响力",
            "engagement": "参与度"
        }
        # Backward-compatible alias: some prompt builders refer to `self.dimensions`
        # In v3/content fast-eval, only these 4 dimensions are evaluated by the LLM.
        self.dimensions = self.content_dimensions
        # Non-verbal dimensions（前端传入指标，本服务快速生成）
        self.nonverbal_dimensions = {
            "verbal_performance": "语音表现",
            "visual_performance": "视觉表现",
        }
        
        # 加载v3/content规则
        self.v3_rules = self._load_v3_content_rules()
    
    def _load_v3_content_rules(self) -> Dict[str, Dict[str, str]]:
        """加载v3/content下的预设规则"""
        rules = {}
        base_path = Path(__file__).parent.parent / "config" / "prompts" / "evaluation" / "v3" / "content"
        
        for dim_key, dim_name in self.content_dimensions.items():
            dim_path = base_path / dim_key / "system_msg_zh.md"
            if dim_path.exists():
                try:
                    content = dim_path.read_text(encoding='utf-8')
                    # 提取关键信息：维度定义、词汇集
                    definition_match = re.search(r'\*\*{dimension_name}.*?\*\*:\s*(.+?)(?:\n|$)', content, re.MULTILINE)
                    vocab_match = re.search(r'优先词汇[：:]\s*(.+?)(?:\n|$)', content, re.MULTILINE)
                    avoid_match = re.search(r'避免词汇[：:]\s*(.+?)(?:\n|$)', content, re.MULTILINE)
                    
                    rules[dim_key] = {
                        "definition": definition_match.group(1).strip() if definition_match else f"{dim_name}的评估标准",
                        "priority_vocab": vocab_match.group(1).strip() if vocab_match else "",
                        "avoid_vocab": avoid_match.group(1).strip() if avoid_match else "",
                        "full_prompt": content  # 保留完整prompt用于参考
                    }
                except Exception as e:
                    print(f"[FastEvaluator] ⚠️ Failed to load rule for {dim_key}: {e}")
                    # Fallback
                    rules[dim_key] = {
                        "definition": f"{dim_name}的评估标准",
                        "priority_vocab": "",
                        "avoid_vocab": "",
                        "full_prompt": ""
        }
            else:
                # Fallback
                rules[dim_key] = {
                    "definition": f"{dim_name}的评估标准",
                    "priority_vocab": "",
                    "avoid_vocab": "",
                    "full_prompt": ""
                }
        
        return rules

    def _compute_nonverbal_dimensions(
        self,
        *,
        speech_metrics: Optional[Dict[str, Any]],
        visual_metrics: Optional[Dict[str, Any]],
        language: str,
    ) -> Dict[str, DimensionScore]:
        """
        Compute lightweight nonverbal scores from frontend-provided metrics.
        This keeps /fast-eval fast and avoids heavy audio/video uploads.
        """
        lang = (language or "zh").lower()

        # ---------------------------
        # Verbal (speech) dimension
        # ---------------------------
        sm = speech_metrics or {}
        avg_wpm = sm.get("avg_wpm")
        avg_vol = sm.get("avg_volume_norm")
        peak_vol = sm.get("peak_volume_norm")
        answers_count = sm.get("answers_count")

        def _num(v: Any) -> Optional[float]:
            try:
                if v is None:
                    return None
                x = float(v)
                if x != x:  # NaN
                    return None
                return x
            except Exception:
                return None

        avg_wpm_f = _num(avg_wpm)
        avg_vol_f = _num(avg_vol)
        peak_vol_f = _num(peak_vol)
        answers_count_i = None
        try:
            answers_count_i = int(answers_count) if answers_count is not None else None
        except Exception:
            answers_count_i = None

        verbal_score = 50
        if avg_wpm_f is not None:
            # Heuristic banding (works for both "word" and CJK-char based WPM approx)
            if avg_wpm_f < 80:
                verbal_score = 45
            elif avg_wpm_f < 120:
                verbal_score = 55
            elif avg_wpm_f <= 220:
                verbal_score = 75
            elif avg_wpm_f <= 300:
                verbal_score = 65
            else:
                verbal_score = 55
        if avg_vol_f is not None:
            # Ideal speaking loudness around mid range; penalize too low/high.
            if avg_vol_f < 0.18:
                verbal_score -= 10
            elif avg_vol_f < 0.28:
                verbal_score -= 5
            elif avg_vol_f > 0.85:
                verbal_score -= 10
            elif avg_vol_f > 0.70:
                verbal_score -= 5
        if peak_vol_f is not None and avg_vol_f is not None:
            if peak_vol_f - avg_vol_f > 0.55:
                verbal_score -= 5
        verbal_score = max(0, min(100, int(round(verbal_score))))

        if lang.startswith("zh"):
            wpm_text = f"{int(round(avg_wpm_f))}wpm" if avg_wpm_f is not None else "—"
            vol_text = f"{int(round((avg_vol_f or 0) * 100))}%" if avg_vol_f is not None else "—"
            brief = f"语速{wpm_text}、音量{vol_text}，表达节奏可再优化。"
            detail = (
                "🔸 详细评价：\n"
                f"系统检测到你的平均语速约为 {wpm_text}，平均音量约为 {vol_text}。"
                "如果语速偏快/偏慢或音量过低/过高，会影响面试官的理解和信心感。\n\n"
                "💡 改进建议：\n"
                "- 尝试用“结论→要点→例子→回扣问题”的节奏控制语速；\n"
                "- 说到关键词时稍放慢、加重语气；\n"
                "- 若音量偏低，靠近麦克风并保持稳定呼吸。"
            )
        elif lang.startswith("en"):
            brief = "Speech pace/volume could be tuned for clearer delivery."
            detail = (
                "🔸 Detailed evaluation:\n"
                "We estimated your average speaking pace and volume from session metrics. "
                "If pace is too fast/slow or volume is unstable, clarity suffers.\n\n"
                "💡 Improvement suggestions:\n"
                "- Use a steady cadence and pause briefly after key points;\n"
                "- Emphasize keywords with slight slowdown and clearer articulation;\n"
                "- Keep mic distance consistent for stable volume."
            )
        else:
            brief = "話す速さ・音量の安定を整えると伝わりやすいです。"
            detail = (
                "🔸 詳細評価：\n"
                "セッションの指標から話速・音量の傾向を推定しました。速すぎ/遅すぎ、音量の不安定さは聞き取りに影響します。\n\n"
                "💡 改善提案：\n"
                "- 要点の後に短い間を入れる\n"
                "- キーワードで少し減速し、発音を明確に\n"
                "- マイク距離を一定に保つ"
            )

        if answers_count_i is not None and answers_count_i <= 0:
            # No answer metrics captured
            verbal_score = 50

        verbal = DimensionScore(score=verbal_score, brief_feedback=brief, detailed_feedback=detail)

        # ---------------------------
        # Visual dimension
        # ---------------------------
        vm = visual_metrics or {}
        visual_enabled = vm.get("visual_enabled")
        visual_ratio = _num(vm.get("video_on_ratio"))

        # Determine if camera was enabled
        cam_on = None
        if isinstance(visual_enabled, bool):
            cam_on = visual_enabled
        elif visual_ratio is not None:
            cam_on = visual_ratio >= 0.5

        if cam_on is False:
            visual_score = 20
            if lang.startswith("zh"):
                v_brief = "本次未开启摄像头，视觉表现无法充分评估。"
                v_detail = (
                    "🔸 详细评价：\n"
                    "检测到本次练习未开启摄像头或开启比例较低，因此无法对眼神接触、表情与姿态进行有效评估。\n\n"
                    "💡 改进建议：\n"
                    "- 下次练习尽量开启摄像头，保持面部在画面中央；\n"
                    "- 说关键点时看向镜头，姿态保持稳定。"
                )
            elif lang.startswith("en"):
                v_brief = "Camera was off, so visual performance couldn't be assessed well."
                v_detail = (
                    "🔸 Detailed evaluation:\n"
                    "Your camera appears to be off (or on for a very small portion), so we cannot assess eye contact, facial expression, and posture reliably.\n\n"
                    "💡 Improvement suggestions:\n"
                    "- Turn on the camera next time and keep your face centered;\n"
                    "- Look at the lens on key points and keep posture steady."
                )
            else:
                v_brief = "カメラがオフのため視覚面の評価が十分にできませんでした。"
                v_detail = (
                    "🔸 詳細評価：\n"
                    "カメラがオフ（またはオンの割合が低い）ため、視線・表情・姿勢を信頼して評価できません。\n\n"
                    "💡 改善提案：\n"
                    "- 次回はカメラをオンにし、顔を中央に\n"
                    "- 重要点でレンズを見る、姿勢を安定させる"
                )
        else:
            visual_score = 75
            if lang.startswith("zh"):
                v_brief = "已开启摄像头，建议强化眼神与姿态稳定。"
                v_detail = (
                    "🔸 详细评价：\n"
                    "本次练习已开启摄像头，具备良好的展示条件。视觉表达的关键在于：面部可见性、眼神接触与姿态稳定。\n\n"
                    "💡 改进建议：\n"
                    "- 镜头高度与眼睛齐平，面部保持在画面中央；\n"
                    "- 关键句尽量看镜头，避免频繁低头读稿；\n"
                    "- 肩颈放松、上半身稳定，减少无意识小动作。"
                )
            elif lang.startswith("en"):
                v_brief = "Camera on—improve eye contact and posture consistency."
                v_detail = (
                    "🔸 Detailed evaluation:\n"
                    "With camera enabled, your visual delivery can be a strong signal. Focus on face visibility, eye contact, and stable posture.\n\n"
                    "💡 Improvement suggestions:\n"
                    "- Place the camera at eye level and keep your face centered;\n"
                    "- Look at the lens on key sentences; avoid reading off-screen;\n"
                    "- Keep shoulders relaxed and minimize small fidgeting."
                )
            else:
                v_brief = "カメラON。視線と姿勢の安定を意識すると良いです。"
                v_detail = (
                    "🔸 詳細評価：\n"
                    "カメラがONのため視覚的に伝える条件は良好です。顔の見え方、視線、姿勢の安定が重要です。\n\n"
                    "💡 改善提案：\n"
                    "- 目線の高さにカメラを置き、顔を中央に\n"
                    "- 要点でレンズを見る\n"
                    "- 姿勢を安定させ、無意識の動きを減らす"
                )

        visual = DimensionScore(score=int(visual_score), brief_feedback=v_brief, detailed_feedback=v_detail)

        return {"verbal_performance": verbal, "visual_performance": visual}
    
    async def evaluate(
        self,
        interview_data: List[Dict[str, Any]],
        position: str = "候选人",
        language: str = "zh",
        topic: Optional[str] = None,
        speech_metrics: Optional[Dict[str, Any]] = None,
        visual_metrics: Optional[Dict[str, Any]] = None,
    ) -> FastEvaluationResult:
        """
        快速评估面试表现（使用v3/content规则）
        
        Args:
            interview_data: 面试对话数据 [{"role": "system/user", "content": "...", "timestamp": ...}]
            position: 应聘职位
            language: 语言代码 (zh/ja/en)
            
        Returns:
            FastEvaluationResult: 评估结果
        """
        print(f"[FastEvaluator] 🚀 Starting fast evaluation (v3/content rules) for {len(interview_data)} messages...")
        
        # 构建简洁的对话历史
        conversation = []
        for item in interview_data:
            role = "面试官" if item.get("role") in ("system", "agent") else "候选人"
            content = item.get("content", "")
            conversation.append(f"{role}: {content}")
        
        conversation_text = "\n\n".join(conversation)
        
        # 构建prompt（使用v3规则）
        system_prompt = self._build_system_prompt_v3(position, language, topic=topic)
        user_prompt = self._build_user_prompt_v3(conversation_text, language, topic=topic)

        # Compute lightweight nonverbal dimensions in parallel (no I/O, immediate)
        nonverbal_dims = self._compute_nonverbal_dimensions(
            speech_metrics=speech_metrics,
            visual_metrics=visual_metrics,
            language=language,
        )
        
        try:
            # 调用LLM
            print(f"[FastEvaluator] 📡 Calling {self.model}...")
            start_time = __import__('time').time()
            
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                response_format={"type": "json_object"},
                max_tokens=3000,  # 增加token以支持详细反馈
            )
            
            elapsed = __import__('time').time() - start_time
            print(f"[FastEvaluator] ✅ LLM responded in {elapsed:.2f}s")
            
            # 解析结果
            result_text = response.choices[0].message.content
            result_json = json.loads(result_text)
            
            print(f"[FastEvaluator] 📊 Parsing evaluation result...")
            
            # 转换为FastEvaluationResult（v3格式）
            dimensions = {}
            total_score = 0.0
            valid_dims = 0
            
            for dim_key, dim_name in self.content_dimensions.items():
                dim_data = result_json.get("dimensions", {}).get(dim_key, {})
                score = dim_data.get("score", 50)
                if isinstance(score, (int, float)) and 0 <= score <= 100:
                    total_score += score
                    valid_dims += 1
                
                dimensions[dim_key] = DimensionScore(
                    score=score if isinstance(score, (int, float)) else 50,
                    brief_feedback=dim_data.get("brief_feedback", "评估中"),
                    detailed_feedback=dim_data.get("detailed_feedback", "详细评估正在生成中")
                )

            # Merge nonverbal dimensions
            for dim_key, dim_score in nonverbal_dims.items():
                dimensions[dim_key] = dim_score
                if isinstance(dim_score.score, (int, float)) and 0 <= dim_score.score <= 100:
                    total_score += float(dim_score.score)
                    valid_dims += 1
            
            overall_score = total_score / valid_dims if valid_dims > 0 else 50.0
            
            evaluation = FastEvaluationResult(
                overall_score=round(overall_score, 1),
                overall_brief=result_json.get("overall_brief", "整体表现良好"),
                dimensions=dimensions
            )
            
            print(f"[FastEvaluator] ✅ Evaluation completed! Overall: {evaluation.overall_score}/100")
            return evaluation
            
        except Exception as e:
            print(f"[FastEvaluator] ❌ Evaluation failed: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def _build_system_prompt_v3(self, position: str, language: str = "zh", *, topic: Optional[str] = None) -> str:
        """构建系统提示（使用v3/content规则）"""
        # 构建维度说明（从v3规则中提取）
        dimension_descriptions = []
        for dim_key, dim_name in self.content_dimensions.items():
            rule = self.v3_rules.get(dim_key, {})
            definition = rule.get("definition", f"{dim_name}的评估标准")
            priority_vocab = rule.get("priority_vocab", "")
            avoid_vocab = rule.get("avoid_vocab", "")
            
            desc = f"**{dim_name} ({dim_key})**：{definition}"
            if priority_vocab:
                desc += f"\n  - 优先词汇：{priority_vocab}"
            if avoid_vocab:
                desc += f"\n  - 避免词汇：{avoid_vocab}"
            dimension_descriptions.append(desc)
        
        dimensions_text = "\n".join([f"{i+1}. {desc}" for i, desc in enumerate(dimension_descriptions)])
        
        topic_block = ""
        if isinstance(topic, str) and topic.strip():
            topic_block = (
                "\n\n**本次课题/课程信息（用于判断是否跑题、建议是否贴合目标；不要机械复述）**：\n"
                f"{topic.strip()}\n"
            )

        return f"""你是一名资深的面试评估专家，擅长快速准确地评估候选人的面试表现。{topic_block}

**评估维度说明**（基于v3/content评估体系）：
{dimensions_text}

**评分标准**（0-100分）：
- 90-100分：优秀，表现突出
- 75-89分：良好，符合期望
- 60-74分：一般，基本达标
- 40-59分：欠佳，需要改进
- 0-39分：较差，明显不足

**反馈生成规则**：

### 一句话点评（brief_feedback）
1. **控制在20-30字以内**
2. **使用第二人称语气（对候选人直接说"你/您"）**
3. **当候选人发言长度尚可时（≥40个汉字或≥2句完整表达），必须引用并评价其具体表述**
   - 在brief_feedback中至少引用1处候选人原话（用引号""或『』），并紧贴引用点指出问题/亮点
4. **禁止使用抽象词汇**
5. **根据得分调整语气**：
   - 如果得分 > 75分：使用褒义语气，重点指出优秀之处

### 详细反馈（detailed_feedback）
必须严格按照以下结构：
```
🔸 详细评价：
（基于评估维度详细分析现状和问题）

💡 改进建议：
（提供具体的改进方法和行动建议）
```

**重要规则**：
- 使用第二人称语气（你/您）
- 当候选人发言长度尚可时，详细评价必须包含引用与逐点点评
- 至少引用1-2处候选人原话，并对每个引用点分别给出"为什么这样说不够好/哪里做得好 + 如何改写/如何补充"的建议

**你的任务**：
快速分析面试对话，为每个维度给出评分（0-100分）、一句话点评（20-30字）和详细反馈。
评语要**具体、简洁、有建设性**，避免空话套话。

**职位**：{position}"""
    
    def _build_user_prompt_v3(self, conversation: str, language: str = "zh", *, topic: Optional[str] = None) -> str:
        """构建用户提示（v3格式）"""
        topic_hint = ""
        if isinstance(topic, str) and topic.strip():
            topic_hint = f"\n\n课题/课程信息：\n{topic.strip()}\n"

        return f"""请评估以下面试对话中候选人的表现：{topic_hint}

{conversation}

---

请以JSON格式返回评估结果（严格遵循以下结构）：

{{
  "overall_brief": "候选人表现良好，回答较为完整，但逻辑条理可以更清晰。",
  "dimensions": {{
    "clarity": {{
      "score": 75,
      "brief_feedback": "你的回答逻辑清晰，但结论可以更明确。",
      "detailed_feedback": "🔸 详细评价：\n你的回答在逻辑结构上基本清晰，能够按照一定的顺序组织内容。然而，在结论部分，你提到"我觉得还可以"，这样的表述不够明确，面试官可能无法准确理解你的最终观点。\n\n💡 改进建议：\n建议在回答结尾时，用一句话明确总结你的核心观点，例如"综上所述，我认为..."或"我的结论是..."，这样可以让面试官更清楚地理解你的立场。"
    }},
    "evidence": {{
      "score": 80,
      "brief_feedback": "你提供了具体案例，如"在XX项目中负责XX功能"，增强了说服力。",
      "detailed_feedback": "🔸 详细评价：\n你在回答中提到了具体的项目经历，例如"在XX项目中负责XX功能"，这为你的回答提供了有力的支撑。这些具体案例能够帮助面试官更好地理解你的能力和经验。\n\n💡 改进建议：\n可以进一步补充这些案例的结果和影响，例如"通过这个功能，我们提升了XX%的用户满意度"，这样可以让你的回答更有说服力。"
    }},
    "impact": {{
      "score": 70,
      "brief_feedback": "你的回答内容较为完整，但可以更突出专业性和影响力。",
      "detailed_feedback": "🔸 详细评价：\n你的回答涵盖了主要要点，但在展现专业性和影响力方面还有提升空间。面试官可能希望看到你如何通过具体行动产生实际影响。\n\n💡 改进建议：\n建议在回答中突出你的专业判断和决策带来的实际效果，例如"基于我的分析，我们采用了XX方案，最终实现了XX目标"，这样可以更好地展现你的专业能力和影响力。"
    }},
    "engagement": {{
      "score": 65,
      "brief_feedback": "你能够回应面试官的问题，但可以更主动地引导对话。",
      "detailed_feedback": "🔸 详细评价：\n你能够及时回应面试官的问题，展现出基本的沟通意愿。然而，你的回答主要是单向陈述，缺乏主动引导对话的尝试。\n\n💡 改进建议：\n可以在回答中适当加入反问或延伸话题，例如"关于这个问题，我还想了解贵公司在这方面的具体做法"，这样可以让对话更加互动，展现出你的主动性和思考深度。"
    }}
  }}
}}

**重要提示**：
1. 所有brief_feedback控制在20-30字
2. detailed_feedback必须包含"🔸 详细评价："和"💡 改进建议："两部分
3. 当候选人发言长度≥40个汉字时，brief_feedback和detailed_feedback中必须引用候选人原话
4. 评语要具体、有针对性，避免"表现良好"之类的空话
5. 必须严格遵循JSON格式，不要添加其他内容
6. 所有分数使用0-100分制"""


# 创建全局单例
_fast_evaluator: Optional[FastInterviewEvaluator] = None


def get_fast_evaluator() -> FastInterviewEvaluator:
    """获取快速评估器单例"""
    global _fast_evaluator
    if _fast_evaluator is None:
        _fast_evaluator = FastInterviewEvaluator()
    return _fast_evaluator

