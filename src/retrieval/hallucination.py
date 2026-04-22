#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
NLI-based 幻觉检测模块 — 检查 LLM 有没有"瞎编"

NLI 模型判断两段文本之间的关系:
  - entailment (蕴含): 证据支持回答 → 没有幻觉
  - contradiction (矛盾): 证据与回答冲突 → 有幻觉
  - neutral (中立): 证据无法判断 → 可能有幻觉

"""

import json
from typing import List, Dict, Optional


class NLIHallucinationDetector:
    """
    基于 NLI (Natural Language Inference) 的幻觉检测

    """

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base"):
        """
        Args:
            model_name: NLI 模型名称
              
        """
        self.model = None
        self.model_name = model_name
        self._label_mapping = None

    def _load_model(self):
        """延迟加载模型"""
        if self.model is not None:
            return

        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(self.model_name, max_length=512)
        # NLI 模型输出: [contradiction, entailment, neutral]
        self._label_mapping = ["contradiction", "entailment", "neutral"]

    def check_answer(
        self,
        answer: str,
        evidences: List[str],
        threshold: float = 0.5,
    ) -> Dict:
        """
        检测整段回答的幻觉程度

        Args:
            answer: 模型生成的回答
            evidences: 检索到的参考文档列表
            threshold: 幻觉判断阈值 (entailment score < threshold 视为幻觉)

        Returns:
            {
                "is_hallucinated": bool,
                "confidence": float,  # 0-1, 越高越可信
                "details": [...]
            }
        """
        self._load_model()

        if not evidences:
            return {
                "is_hallucinated": True,
                "confidence": 0.0,
                "details": [{"reason": "no_evidence"}],
            }

        # 将所有 evidence 拼接 (截断到合理长度)
        combined_evidence = " ".join(e[:300] for e in evidences[:5])

        # NLI 判断: (evidence, answer)
        pairs = [(combined_evidence, answer[:512])]
        scores = self.model.predict(pairs)

        # scores shape: (1, 3) → [contradiction, entailment, neutral]
        if len(scores.shape) == 1:
            # 如果模型只输出一个分数 (reranker 模式)
            confidence = float(scores[0])
            return {
                "is_hallucinated": confidence < threshold,
                "confidence": confidence,
                "details": [{"relevance_score": confidence}],
            }

        # NLI 三分类模式
        score = scores[0]
        entailment_score = float(score[1])
        contradiction_score = float(score[0])

        return {
            "is_hallucinated": entailment_score < threshold,
            "confidence": entailment_score,
            "contradiction_score": contradiction_score,
            "details": [{
                "entailment": entailment_score,
                "contradiction": contradiction_score,
                "neutral": float(score[2]),
            }],
        }


class ClaimLevelDetector:
    """
    Claim-level 幻觉检测：将回答拆成独立的 claim，逐个验证是否有 evidence 支持。
    比整段检测更精细，可以定位具体哪句话是幻觉。
    """

    def __init__(self, llm, nli_detector: Optional[NLIHallucinationDetector] = None):
        self.llm = llm
        self.nli = nli_detector or NLIHallucinationDetector()

    async def check_claims(
        self,
        answer: str,
        evidences: List[str],
        threshold: float = 0.5,
    ) -> Dict:
        """
        Claim-level 检测

        Returns:
            {
                "overall_pass": bool,
                "total_claims": int,
                "supported_claims": int,
                "unsupported_claims": [{"claim": str, "confidence": float}],
                "support_ratio": float,
            }
        """
        # Step 1: 拆分 claims
        claims = await self._extract_claims(answer)
        if not claims:
            return {
                "overall_pass": True,
                "total_claims": 0,
                "supported_claims": 0,
                "unsupported_claims": [],
                "support_ratio": 1.0,
            }

        # Step 2: 逐个验证
        supported = []
        unsupported = []
        for claim in claims:
            result = self.nli.check_answer(claim, evidences, threshold)
            if result["is_hallucinated"]:
                unsupported.append({
                    "claim": claim,
                    "confidence": result["confidence"],
                })
            else:
                supported.append(claim)

        support_ratio = len(supported) / len(claims) if claims else 1.0

        return {
            "overall_pass": len(unsupported) == 0,
            "total_claims": len(claims),
            "supported_claims": len(supported),
            "unsupported_claims": unsupported,
            "support_ratio": support_ratio,
        }

    async def _extract_claims(self, answer: str) -> List[str]:
        """用 LLM 将回答拆分为独立的事实性声明"""
        prompt = (
            "将以下回答拆分为独立的事实性声明 (claim)。\n"
            "每个 claim 应该是一个可以独立验证真假的陈述。\n"
            "忽略过渡句、语气词等非事实性内容。\n\n"
            f"回答:\n{answer}\n\n"
            '返回JSON列表: ["claim1", "claim2", ...]\n'
            "如果回答中没有事实性声明，返回 []"
        )

        try:
            result = await self.llm.ainvoke(prompt)
            return json.loads(result.content)
        except (json.JSONDecodeError, Exception):
            # fallback: 按句号拆分
            return [s.strip() for s in answer.split("。") if len(s.strip()) > 10]
