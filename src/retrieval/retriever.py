import asyncio
import math
from datetime import datetime
from typing import List, Dict, Optional

from src.memory.manager import CognitiveMemoryManager, DEFAULT_USER_ID
from src.retrieval.sparse_retriever import BM25Index
from src.retrieval.reranker import (
    CrossEncoderReranker,
    ReciprocalRankFusion,
)


class AdvancedRetriever:
    def __init__(
        self,
        llm,
        memory_manager: CognitiveMemoryManager,
        bm25_index: Optional[BM25Index] = None,
        cross_encoder: Optional[CrossEncoderReranker] = None,
    ):
        self.llm = llm
        self.memory = memory_manager
        self.bm25 = bm25_index
        self.reranker = cross_encoder

   
    # 核心方法: 多路召回 → RRF → 精排
    async def hybrid_retrieve_with_rerank(
        self,
        query: str,
        entities: Optional[List[str]] = None,
        use_hyde: bool = False,
        top_k: int = 5,
        user_id: str = DEFAULT_USER_ID,
    ) -> List[Dict]:
        """多路并发召回 → RRF 融合 → Cross-encoder 精排 (按 user_id 隔离)"""
        recall_tasks = []

        recall_tasks.append(self._dense_recall(query, top_k * 2, user_id))

        if self.bm25:
            recall_tasks.append(self._bm25_recall(query, top_k * 2, user_id))

        recall_tasks.append(self._time_decay_recall(query, top_k, user_id))

        if entities:
            recall_tasks.append(self._graph_recall(entities, user_id))

        if use_hyde:
            recall_tasks.append(self._hyde_recall(query, top_k, user_id))

        recall_results = await asyncio.gather(*recall_tasks)
        recall_results = [r for r in recall_results if r]

        if not recall_results:
            return []

        fused = ReciprocalRankFusion.fuse(recall_results, top_n=top_k * 2)

        if self.reranker and fused:
            return self.reranker.rerank(query, fused, top_k=top_k)

        return fused[:top_k]

    # 各路召回实现
    async def _dense_recall(
        self, query: str, top_k: int, user_id: str
    ) -> List[Dict]:
        """Dense 向量召回"""
        results = self.memory.search_semantic(query, user_id=user_id, top_k=top_k)
        for r in results:
            r["method"] = "dense"
        return results

    async def _bm25_recall(
        self, query: str, top_k: int, user_id: str
    ) -> List[Dict]:
        """BM25 关键词召回"""
        return self.bm25.search(query, top_k=top_k, user_id=user_id)

    async def _time_decay_recall(
        self, query: str, top_k: int, user_id: str
    ) -> List[Dict]:
        """时间衰减召回 — 优先返回近期入库的文档"""
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        coll_info = self.memory.qdrant.get_collection("semantic_memory")
        if coll_info.points_count == 0:
            return []

        query_vec = self.memory.encode_with_cache(query)
        response = self.memory.qdrant.query_points(
            collection_name="semantic_memory",
            query=query_vec,
            query_filter=Filter(
                must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
            ),
            limit=top_k * 2,
        )
        results = response.points

        now = datetime.now()
        scored = []
        decay_lambda = 0.05

        for r in results:
            metadata = r.payload.get("metadata", {})
            indexed_at = metadata.get("indexed_at")

            if indexed_at:
                try:
                    ts = datetime.fromisoformat(indexed_at)
                    days_ago = (now - ts).total_seconds() / 86400
                    freshness_boost = math.exp(-decay_lambda * days_ago)
                except (ValueError, TypeError):
                    freshness_boost = 0.0
            else:
                freshness_boost = 0.0

            scored.append({
                "content": r.payload["content"],
                "score": r.score * (1 + freshness_boost),
                "method": "time_decay",
                "metadata": metadata,
                "freshness_boost": freshness_boost,
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    async def _graph_recall(
        self, entities: List[str], user_id: str
    ) -> List[Dict]:
        """图谱多跳召回"""
        all_results = []
        for entity in entities:
            rows = self.memory.search_graph(entity, user_id=user_id, depth=2)
            for r in rows:
                relations = r.get("relations", [])
                rel_str = " -> ".join(relations) if isinstance(relations, list) else str(relations)
                all_results.append({
                    "content": f"{r.get('head', '')} --[{rel_str}]--> {r.get('tail', '')}",
                    "score": 1.0,
                    "method": "graph",
                })
        return all_results

    async def _hyde_recall(
        self, query: str, top_k: int, user_id: str
    ) -> List[Dict]:
        """HyDE — 用假设文档的 embedding 检索"""
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        prompt = (
            "请针对以下问题写一段专业详细的回答，"
            "尽量包含相关专业术语和关键词。\n\n"
            f"问题: {query}\n回答:"
        )
        hypo_doc = await self.llm.ainvoke(prompt)
        hypo_vec = self.memory.encode_with_cache(hypo_doc.content)

        response = self.memory.qdrant.query_points(
            collection_name="semantic_memory",
            query=hypo_vec,
            query_filter=Filter(
                must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
            ),
            limit=top_k,
        )
        return [
            {"content": r.payload["content"], "score": r.score, "method": "hyde"}
            for r in response.points
        ]


    def basic_retrieve(
        self, query: str, top_k: int = 5, user_id: str = DEFAULT_USER_ID
    ) -> List[Dict]:
        results = self.memory.search_semantic(query, user_id=user_id, top_k=top_k)
        for r in results:
            r["method"] = "dense"
        return results

    async def hyde_retrieve(
        self, query: str, top_k: int = 5, user_id: str = DEFAULT_USER_ID
    ) -> List[Dict]:
        return await self._hyde_recall(query, top_k, user_id)

    async def mqe_retrieve(
        self, query: str, top_k: int = 5, user_id: str = DEFAULT_USER_ID
    ) -> List[Dict]:
        prompt = (
            "将以下查询从不同角度改写为 3 个查询以提高检索全面性。"
            "每行一个。\n\n"
            f"原始查询: {query}\n改写:"
        )
        result = await self.llm.ainvoke(prompt)
        sub_queries = [q.strip() for q in result.content.strip().split("\n") if q.strip()]
        sub_queries.append(query)

        all_results: List[Dict] = []
        for sq in sub_queries:
            docs = self.memory.search_semantic(sq, user_id=user_id, top_k=3)
            for d in docs:
                d["method"] = "mqe"
                d["sub_query"] = sq
            all_results.extend(docs)

        return self._deduplicate(all_results, top_k)

    def graph_retrieve(
        self, entities: List[str], depth: int = 2, user_id: str = DEFAULT_USER_ID
    ) -> List[Dict]:
        all_results: List[Dict] = []
        for entity in entities:
            rows = self.memory.search_graph(entity, user_id=user_id, depth=depth)
            for r in rows:
                relations = r.get("relations", [])
                rel_str = " -> ".join(relations) if isinstance(relations, list) else str(relations)
                all_results.append({
                    "content": f"{r.get('head', '')} --[{rel_str}]--> {r.get('tail', '')}",
                    "score": 1.0,
                    "method": "graph",
                })
        return all_results

    async def rewrite_query(
        self, original_query: str, failed_docs: List[Dict]
    ) -> str:
        failed_summary = "\n".join(d["content"][:100] for d in failed_docs[:3])
        prompt = (
            f"原始查询检索效果不好，请改写查询。\n\n"
            f"原始查询: {original_query}\n\n"
            f"检索到的不相关文档片段:\n{failed_summary}\n\n"
            "改写后的查询（只返回改写结果）:"
        )
        result = await self.llm.ainvoke(prompt)
        return result.content.strip()

    @staticmethod
    def _deduplicate(results: List[Dict], top_k: int) -> List[Dict]:
        seen: Dict[str, Dict] = {}
        for r in results:
            key = r["content"][:200]
            if key not in seen or r["score"] > seen[key]["score"]:
                seen[key] = r
        return sorted(seen.values(), key=lambda x: x["score"], reverse=True)[:top_k]
