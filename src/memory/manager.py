"""
  1. 感知层 (Perceptual):
     - 接收原始输入 (用户说的话)
     - 不持久化，直接传给工作记忆

  2. 工作记忆 (Working Memory):
     - 内存中的滑动窗口，固定容量 7 条 (心理学的"7±2"规则)
     - 每个 user_id 维护独立的工作记忆列表 (用户间完全隔离)

  3. 情景记忆 (Episodic Memory):
     - 存储在 Qdrant 的 episodic_memory 集合中
     - payload 带 user_id 字段，读写均通过 Filter 按用户隔离
     - 带时间衰减: 越久远的记忆权重越低

  4. 语义记忆 (Semantic Memory):
     - 存储在 Qdrant 的 semantic_memory 集合 + Neo4j 知识图谱
     - payload/节点属性带 user_id 字段
     - 永久知识，不会衰减
"""

import math
import hashlib
from collections import defaultdict
from datetime import datetime
from typing import List, Dict, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue,
    PayloadSchemaType,
)
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

from config import settings
from src.models import MemoryItem
from src.memory.importance import ImportanceScorer


DEFAULT_USER_ID = "default"


class CognitiveMemoryManager:
    """
    四层认知记忆管理器 (支持用户隔离)

    核心方法:
      - perceive(user_id, ...)              → 感知层
      - get_working_context(user_id)        → 工作记忆上下文
      - recall_episodic(query, user_id)     → 情景记忆 (按用户过滤)
      - search_semantic(query, user_id)     → 语义记忆 (按用户过滤)
      - search_graph(entity, user_id)       → 知识图谱 (按用户过滤)
      - store_semantic_chunks(..., user_id) → 批量入库
      - store_graph_triples(..., user_id)   → 图谱三元组入库
      - consolidate_interaction(..., user_id) → 对话固化决策
    """

    def __init__(
        self,
        qdrant_client: QdrantClient,
        neo4j_driver,
        embedding_model: SentenceTransformer,
        importance_scorer: Optional[ImportanceScorer] = None,
    ):
        self.qdrant = qdrant_client
        self.neo4j = neo4j_driver
        self.embed_model = embedding_model

        # 重要性评分器: 用于动态计算记忆重要性，替代硬编码 0.5/0.8
        self.scorer = importance_scorer or ImportanceScorer(
            weights_path=settings.IMPORTANCE_WEIGHTS_PATH or None
        )

        # 工作记忆: 每个用户独立的滑动窗口
        self.working_memory: Dict[str, List[MemoryItem]] = defaultdict(list)

        # Embedding 缓存 (跨用户共享，只是文本→向量映射)
        self._embed_cache: Dict[str, list] = {}
        self._embed_cache_max = 256

        self._init_collections()

    def encode_with_cache(self, text: str) -> list:
        """带缓存的 Embedding 编码"""
        if text in self._embed_cache:
            return self._embed_cache[text]

        embedding = self.embed_model.encode(text).tolist()

        if len(self._embed_cache) >= self._embed_cache_max:
            oldest_key = next(iter(self._embed_cache))
            del self._embed_cache[oldest_key]

        self._embed_cache[text] = embedding
        return embedding

    # ================================================================
    # 初始化
    # ================================================================
    def _init_collections(self):
        """确保 Qdrant 集合已创建，并建立 user_id 的 payload 索引"""
        for name in ["semantic_memory", "episodic_memory"]:
            if not self.qdrant.collection_exists(name):
                self.qdrant.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(
                        size=settings.EMBEDDING_DIMENSION,
                        distance=Distance.COSINE,
                    ),
                )
            # 为 user_id 字段建立 keyword 索引，加速过滤
            try:
                self.qdrant.create_payload_index(
                    collection_name=name,
                    field_name="user_id",
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass  # 索引已存在

    # ================================================================
    # 工具: 构造 user_id 过滤器
    # ================================================================
    @staticmethod
    def _user_filter(user_id: str) -> Filter:
        return Filter(
            must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
        )

    # ================================================================
    # 感知层
    # ================================================================
    def perceive(
        self, raw_input: str, user_id: str = DEFAULT_USER_ID, input_type: str = "text"
    ) -> MemoryItem:
        """接收用户输入并推入指定用户的工作记忆"""
        # 用评分器计算初始重要性 (替代硬编码 0.5)
        score = self.scorer.score(raw_input, metadata={"input_type": input_type})
        item = MemoryItem(
            content=raw_input,
            memory_type="perceptual",
            metadata={"input_type": input_type},
            importance_score=score,
            user_id=user_id,
        )
        self._push_to_working_memory(item, user_id)
        return item

    # ================================================================
    # 工作记忆
    # ================================================================
    def _push_to_working_memory(self, item: MemoryItem, user_id: str):
        item.memory_type = "working"
        item.user_id = user_id
        wm = self.working_memory[user_id]
        wm.append(item)

        while len(wm) > settings.WORKING_MEMORY_CAPACITY:
            evicted = wm.pop(0)
            if evicted.importance_score > settings.IMPORTANCE_THRESHOLD:
                self._consolidate_to_episodic(evicted)

    def add_working(
        self,
        content: str,
        user_id: str = DEFAULT_USER_ID,
        metadata: Optional[Dict] = None,
    ) -> MemoryItem:
        """外部追加一条工作记忆 (如反思结果)，重要性由 scorer 计算"""
        md = metadata or {}
        score = self.scorer.score(content, metadata=md)
        item = MemoryItem(
            content=content,
            memory_type="working",
            importance_score=score,
            metadata=md,
            user_id=user_id,
        )
        self._push_to_working_memory(item, user_id)
        return item

    def get_working_context(self, user_id: str = DEFAULT_USER_ID) -> str:
        wm = self.working_memory.get(user_id, [])
        if not wm:
            return ""
        recent = wm[-5:]
        return "\n".join(f"[{m.memory_type}] {m.content}" for m in recent)

    def clear_working_memory(self, user_id: Optional[str] = None):
        """清空工作记忆。user_id=None 时清空所有用户"""
        if user_id is None:
            self.working_memory.clear()
        else:
            self.working_memory.pop(user_id, None)

    # ================================================================
    # 情景记忆
    # ================================================================
    def _consolidate_to_episodic(self, item: MemoryItem):
        item.memory_type = "episodic"
        embedding = self.encode_with_cache(item.content)

        self.qdrant.upsert(
            collection_name="episodic_memory",
            points=[
                PointStruct(
                    id=self._content_hash(
                        f"{item.user_id}|{item.content}|{item.timestamp.isoformat()}"
                    ),
                    vector=embedding,
                    payload={
                        "content": item.content,
                        "timestamp": item.timestamp.isoformat(),
                        "importance": item.importance_score,
                        "access_count": item.access_count,
                        "user_id": item.user_id,
                        "metadata": item.metadata,
                    },
                )
            ],
        )

    def recall_episodic(
        self, query: str, user_id: str = DEFAULT_USER_ID, top_k: int = 3
    ) -> List[Dict]:
        """检索情景记忆，按 user_id 过滤后再做语义相似度 × 时间衰减"""
        coll_info = self.qdrant.get_collection("episodic_memory")
        if coll_info.points_count == 0:
            return []

        query_vec = self.encode_with_cache(query)
        response = self.qdrant.query_points(
            collection_name="episodic_memory",
            query=query_vec,
            query_filter=self._user_filter(user_id),
            limit=top_k * 2,
        )
        results = response.points

        scored = []
        now = datetime.now()
        for r in results:
            ts = datetime.fromisoformat(r.payload["timestamp"])
            hours_ago = (now - ts).total_seconds() / 3600
            decay = math.exp(-settings.EPISODIC_DECAY_LAMBDA * hours_ago)
            access_boost = 1 + 0.1 * r.payload.get("access_count", 0)
            scored.append({
                "content": r.payload["content"],
                "score": r.score * decay * access_boost,
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    # ================================================================
    # 语义记忆
    # ================================================================
    def store_semantic_chunks(
        self, chunks: List[Dict], user_id: str = DEFAULT_USER_ID
    ):
        """批量存入文档切块到 Qdrant，每条 payload 带 user_id"""
        if not chunks:
            return

        now_iso = datetime.now().isoformat()

        contents = [chunk["content"] for chunk in chunks]
        embeddings = self.embed_model.encode(
            contents,
            batch_size=64,
            show_progress_bar=len(contents) > 50,
            normalize_embeddings=True,
        )

        points = []
        for chunk, embedding in zip(chunks, embeddings):
            content = chunk["content"]
            metadata = chunk.get("metadata", {})
            metadata["indexed_at"] = now_iso
            points.append(
                PointStruct(
                    id=self._content_hash(f"{user_id}|{content}"),
                    vector=embedding.tolist(),
                    payload={
                        "content": content,
                        "metadata": metadata,
                        "type": metadata.get("chunk_type", "text"),
                        "user_id": user_id,
                    },
                )
            )

        batch_size = 100
        for i in range(0, len(points), batch_size):
            self.qdrant.upsert(
                collection_name="semantic_memory",
                points=points[i : i + batch_size],
            )

    def store_graph_triples(
        self, triples: List[Dict], user_id: str = DEFAULT_USER_ID
    ):
        """存入知识图谱三元组到 Neo4j，以 (name, user_id) 为组合键"""
        if not triples:
            return

        with self.neo4j.session() as session:
            for t in triples:
                if not (t.get("head") and t.get("relation") and t.get("tail")):
                    continue
                session.run(
                    """
                    MERGE (a:Entity {name: $head, user_id: $user_id})
                    MERGE (b:Entity {name: $tail, user_id: $user_id})
                    MERGE (a)-[r:RELATION {type: $relation, user_id: $user_id}]->(b)
                    """,
                    head=t["head"],
                    tail=t["tail"],
                    relation=t["relation"],
                    user_id=user_id,
                )

    def search_semantic(
        self, query: str, user_id: str = DEFAULT_USER_ID, top_k: int = 5
    ) -> List[Dict]:
        """向量检索语义记忆，按 user_id 过滤"""
        coll_info = self.qdrant.get_collection("semantic_memory")
        if coll_info.points_count == 0:
            return []

        query_vec = self.encode_with_cache(query)
        response = self.qdrant.query_points(
            collection_name="semantic_memory",
            query=query_vec,
            query_filter=self._user_filter(user_id),
            limit=top_k,
        )
        return [
            {
                "content": r.payload["content"],
                "score": r.score,
                "metadata": r.payload.get("metadata", {}),
            }
            for r in response.points
        ]

    def search_graph(
        self, entity: str, user_id: str = DEFAULT_USER_ID, depth: int = 2
    ) -> List[Dict]:
        """图谱多跳检索，按 user_id 过滤"""
        with self.neo4j.session() as session:
            result = session.run(
                f"""
                MATCH path = (a:Entity {{name: $entity, user_id: $user_id}})
                      -[r:RELATION*1..{depth}]->(b:Entity {{user_id: $user_id}})
                WHERE ALL(rel IN relationships(path) WHERE rel.user_id = $user_id)
                RETURN a.name AS head,
                       [rel IN relationships(path) | rel.type] AS relations,
                       b.name AS tail
                LIMIT 20
                """,
                entity=entity,
                user_id=user_id,
            )
            return [dict(record) for record in result]

    # ================================================================
    # 记忆固化决策
    # ================================================================
    def consolidate_interaction(
        self, query: str, answer: str, llm, user_id: str = DEFAULT_USER_ID
    ) -> str:
        """
        决策本次交互存入哪层记忆。
        重要性由 ImportanceScorer 动态计算，而非硬编码。
        """
        interaction = f"Q: {query}\nA: {answer}"

        personal_keywords = ["我的", "我是", "我喜欢", "帮我记住", "上次"]
        if any(kw in query for kw in personal_keywords):
            decision = "episodic"
        else:
            prompt = (
                f"判断以下对话是否值得记住：\n{interaction}\n\n"
                "- 一次性闲聊 → discard\n"
                "- 用户个人偏好/经历 → episodic\n"
                "- 产生了新的通用知识 → semantic\n"
                "只返回: discard / episodic / semantic"
            )
            try:
                result = llm.invoke(prompt)
                decision = result.content.strip().lower()
                if decision not in ("discard", "episodic", "semantic"):
                    decision = "discard"
            except Exception:
                decision = "discard"

        # 用 scorer 计算重要性 (替代硬编码 0.8/0.3)
        # discard 的记忆不存储，重要性无所谓；其余按特征评分
        score = self.scorer.score(
            interaction,
            metadata={"decision": decision, "is_interaction": True},
        )
        item = MemoryItem(
            content=interaction,
            memory_type="working",
            importance_score=score,
            user_id=user_id,
        )

        if decision == "episodic":
            self._consolidate_to_episodic(item)
        elif decision == "semantic":
            embedding = self.encode_with_cache(interaction)
            self.qdrant.upsert(
                collection_name="semantic_memory",
                points=[
                    PointStruct(
                        id=self._content_hash(f"{user_id}|{interaction}"),
                        vector=embedding,
                        payload={
                            "content": interaction,
                            "type": "learned_knowledge",
                            "user_id": user_id,
                            "metadata": {"indexed_at": datetime.now().isoformat()},
                        },
                    )
                ],
            )

        return decision

    # ================================================================
    # 工具方法
    # ================================================================
    @staticmethod
    def _content_hash(content: str) -> int:
        return abs(int(hashlib.md5(content.encode()).hexdigest(), 16)) % (2**63)
