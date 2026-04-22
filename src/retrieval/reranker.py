#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
精排与融合模块 — 让检索结果排序更准确
"""

import json
from typing import List, Dict

import numpy as np


class CrossEncoderReranker:
    """
    Cross-encoder 精排
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, max_length=512)

    def rerank(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 5,
    ) -> List[Dict]:
        """
        对召回结果精排

        Args:
            query: 用户查询
            documents: 粗排结果 [{"content": str, "score": float, ...}]
            top_k: 返回前 K 个

        Returns:
            重排序后的文档列表，附带 rerank_score
        """
        if not documents:
            return []

        # 构建 (query, doc) 对
        pairs = [(query, doc["content"][:512]) for doc in documents]

        # Cross-encoder 打分
        scores = self.model.predict(pairs)

        # 按分数排序
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        results = []
        for doc, score in scored_docs[:top_k]:
            doc_copy = doc.copy()
            doc_copy["rerank_score"] = float(score)
            doc_copy["original_score"] = doc.get("score", 0)
            results.append(doc_copy)

        return results


class LLMReranker:
    """
    LLM-based 精排
    """

    def __init__(self, llm):
        self.llm = llm

    async def rerank(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 5,
    ) -> List[Dict]:
        if not documents or len(documents) <= 1:
            return documents[:top_k]

        docs_text = "\n".join(
            f"[{i}] {d['content'][:300]}"
            for i, d in enumerate(documents[:10])
        )

        prompt = (
            f"根据查询的相关性对以下文档排序。\n\n"
            f"查询: {query}\n\n文档:\n{docs_text}\n\n"
            "返回按相关性从高到低排序的文档编号列表 (JSON): [0, 3, 1, ...]"
        )

        try:
            result = await self.llm.ainvoke(prompt)
            ranking = json.loads(result.content)
            reranked = []
            for rank, idx in enumerate(ranking[:top_k]):
                if 0 <= idx < len(documents):
                    doc = documents[idx].copy()
                    doc["rerank_score"] = 1.0 - rank * 0.1
                    reranked.append(doc)
            return reranked
        except Exception:
            return documents[:top_k]


class ReciprocalRankFusion:
    """
    RRF (Reciprocal Rank Fusion)

    将多路召回的结果融合为统一排序。
    """

    @staticmethod
    def fuse(
        result_lists: List[List[Dict]],
        k: int = 60,
        top_n: int = 10,
    ) -> List[Dict]:
        """
        融合多路召回结果

        Args:
            result_lists: 多路召回结果
                [
                    [dense_result_1, dense_result_2, ...],
                    [bm25_result_1, bm25_result_2, ...],
                    [graph_result_1, ...],
                ]
            k: RRF 参数，控制排名差异的敏感度
            top_n: 返回前 N 个

        Returns:
            融合排序后的结果
        """
        doc_scores: Dict[str, float] = {}
        doc_map: Dict[str, Dict] = {}
        doc_sources: Dict[str, List[str]] = {}

        for results in result_lists:
            for rank, doc in enumerate(results):
                key = doc["content"][:200]  # 用内容前缀去重
                rrf_score = 1.0 / (k + rank + 1)

                if key in doc_scores:
                    doc_scores[key] += rrf_score
                else:
                    doc_scores[key] = rrf_score
                    doc_map[key] = doc
                    doc_sources[key] = []

                method = doc.get("method", "unknown")
                if method not in doc_sources[key]:
                    doc_sources[key].append(method)

        sorted_keys = sorted(doc_scores, key=doc_scores.get, reverse=True)

        return [
            {
                **doc_map[key],
                "rrf_score": doc_scores[key],
                "recall_sources": doc_sources[key],
            }
            for key in sorted_keys[:top_n]
        ]
