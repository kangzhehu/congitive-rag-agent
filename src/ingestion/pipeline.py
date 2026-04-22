
"""
文档chunking

"""

import json
import asyncio
import hashlib
from typing import List, Dict, Optional

from src.models import ProcessedChunk
from src.processing.document import DocumentProcessor
from src.memory.manager import CognitiveMemoryManager
ENTITY_EXTRACTION_BATCH_SIZE = 5


class DocumentIngestionPipeline:

    def __init__(
        self,
        doc_processor: DocumentProcessor,
        memory_manager: CognitiveMemoryManager,
        llm,
        bm25_index=None,
    ):
        self.ENTITY_EXTRACTION_BATCH_SIZE = ENTITY_EXTRACTION_BATCH_SIZE
        self.processor = doc_processor
        self.memory = memory_manager
        self.llm = llm
        self.bm25 = bm25_index
        # 已入库文档的指纹 (用于去重)
        self._ingested_files: Dict[str, str] = {}

    @staticmethod
    def _file_hash(file_path: str) -> str:
        """计算文件内容的 MD5 指纹"""
        h = hashlib.md5()
        with open(file_path, "rb") as f:
            for block in iter(lambda: f.read(8192), b""):
                h.update(block)
        return h.hexdigest()

    async def ingest(self, file_path: str, user_id: str = "default") -> Dict:
        """
        摄入一个文档到知识库

        输入: 文件路径 (PDF/Excel/Word/图片等)
        输出: 统计信息 (存了多少 chunk、提取了多少三元组等)

        完整流程:
          0. 文档去重检查
          1. 解析+切块 (DocumentProcessor)
          2. 向量化存入 Qdrant + BM25 增量更新
          3. 实体关系提取 → Neo4j
          4. 跨表关系提取 → Neo4j
          5. 三元组去重 → 存入 Neo4j
        """
        # 0. ★ 文档去重: 按 (user_id, 文件内容) 独立去重
        file_hash = self._file_hash(file_path)
        dedup_key = f"{user_id}|{file_hash}"
        if dedup_key in self._ingested_files:
            return {
                "status": "skipped",
                "reason": "duplicate",
                "original_file": self._ingested_files[dedup_key],
            }
        self._ingested_files[dedup_key] = file_path

        # 1. 解析 + 切块
        chunks = await self.processor.process_pipeline(file_path)

        # 2. 所有切块 → Qdrant 语义记忆 (附带 user_id)
        self.memory.store_semantic_chunks(
            [{"content": c.content, "metadata": c.metadata} for c in chunks],
            user_id=user_id,
        )

        # 2b. ★ BM25 增量更新: 每个文档记录所属 user_id
        if self.bm25:
            new_docs = [
                {
                    "content": c.content,
                    "id": str(self.memory._content_hash(f"{user_id}|{c.content}")),
                    "user_id": user_id,
                }
                for c in chunks
            ]
            self.bm25.add_documents(new_docs)
        # 3. ★ 按类型分组提取实体
        entity_chunks = [c for c in chunks if c.metadata.get("has_entities")]

        table_chunks = [c for c in entity_chunks if c.chunk_type == "table"]
        text_chunks = [c for c in entity_chunks if c.chunk_type == "text"]
        image_chunks = [c for c in entity_chunks if c.chunk_type == "image_description"]

        # 3. 标记 has_entities 的切块 → 提取三元组 → Neo4j
        all_triples: List[Dict] = []

        # 3a. 表格: 逐个提取（表格结构特殊，需要专用prompt）
        for chunk in table_chunks:
            triples = await self._extract_table_entities(chunk)
            all_triples.extend(triples)

        # 3b. ★ 正文: 批量提取（多个chunk合并成一个prompt）
        text_triples = await self._batch_extract_text_entities(text_chunks)
        all_triples.extend(text_triples)

        # 3c. 图片描述: 逐个提取
        for chunk in image_chunks:
            triples = await self._extract_text_entities(chunk.content)
            all_triples.extend(triples)

        # 4. 跨表格关系
        if len(table_chunks) >= 2:
            cross = await self._extract_cross_table_relations(table_chunks)
            all_triples.extend(cross)

        # 5. 去重 → Neo4j (按 user_id 归属)
        unique = self._deduplicate_triples(all_triples)
        if unique:
            self.memory.store_graph_triples(unique, user_id=user_id)

        return {
            "chunks_stored": len(chunks),
            "entity_chunks_processed": len(entity_chunks),
            "text_chunks_with_entities": len(text_chunks),
            "triples_extracted": len(unique),
            "tables_found": len([c for c in chunks if c.chunk_type == "table"]),
            "images_found": len([c for c in chunks if c.chunk_type == "image_description"]),
        }

    # ================================================================
    # ★ 正文批量实体提取（核心优化）
    # ================================================================
    async def _batch_extract_text_entities(
            self, text_chunks: List[ProcessedChunk]
    ) -> List[Dict]:
        """
        将多个正文 chunk 合并成一个 prompt 提取实体

        优化:
          - 每5个chunk合并为一批 (减少 API 调用次数)
          - ★ 多批次并发执行 (最多 3 路并发，避免 API 限流)
          - 100个chunk: 串行20批 ≈ 40秒 → 并发7批 ≈ 14秒
        """
        if not text_chunks:
            return []

        batch_size = self.ENTITY_EXTRACTION_BATCH_SIZE
        batches = [
            text_chunks[i: i + batch_size]
            for i in range(0, len(text_chunks), batch_size)
        ]

        # ★ 并发执行，限制最大并发数为 3 (避免 API 限流)
        semaphore = asyncio.Semaphore(3)

        async def _extract_with_limit(batch):
            async with semaphore:
                return await self._extract_batch(batch)

        results = await asyncio.gather(
            *[_extract_with_limit(b) for b in batches]
        )

        all_triples: List[Dict] = []
        for triples in results:
            all_triples.extend(triples)

        return all_triples

    async def _extract_batch(self, batch: List[ProcessedChunk]) -> List[Dict]:
        """一次LLM调用处理一批chunk"""

        # 拼接多个chunk，用分隔符标记来源
        segments = []
        for j, chunk in enumerate(batch):
            header = chunk.metadata.get("header_path", "")
            source_label = f"[段落{j + 1}｜来源: {header}]" if header else f"[段落{j + 1}]"
            segments.append(f"{source_label}\n{chunk.content[:600]}")

        combined_text = "\n\n---\n\n".join(segments)

        prompt = (
            "从以下多段文本中提取所有实体关系三元组。\n\n"
            "提取规则:\n"
            "1. 实体包括: 人名、组织、地点、产品、技术、概念等\n"
            "2. 关系要具体: 不要用\"相关\"这种模糊词，"
            "用\"就职于/管理/位于/开发了/使用了\"等\n"
            "3. 只提取文本中明确表述的关系，不要推测\n"
            "4. 跨段落的关系也要提取（如果段落A提到张三，段落B提到张三的部门）\n\n"
            f"文本:\n{combined_text}\n\n"
            '返回JSON列表: [{"head":"实体","relation":"关系","tail":"实体"}]\n'
            "如果没有明确实体关系，返回 []"
        )

        return await self._call_llm_json(prompt)

    # ================================================================
    # 实体提取
    # ================================================================
    async def _extract_table_entities(self, chunk: ProcessedChunk) -> List[Dict]:
        caption = chunk.metadata.get("table_caption", "")
        prompt = (
            f"从以下表格中提取实体关系三元组。\n\n"
            f"表格标题: {caption}\n"
            f"表格内容:\n{chunk.content[:2000]}\n\n"
            '返回JSON列表: [{"head":"实体","relation":"关系","tail":"实体"}]\n'
            "如果没有明确关系，返回 []"
        )
        return await self._call_llm_json(prompt)

    async def _extract_text_entities(self, text: str) -> List[Dict]:
        if len(text.strip()) < 50:
            return []
        prompt = (
            "从以下文本中提取实体关系三元组，只提取明确关系。\n"
            '返回JSON列表: [{"head":"实体","relation":"关系","tail":"实体"}]\n'
            f"如果没有，返回 []\n\n文本: {text[:1000]}\n\n三元组:"
        )
        return await self._call_llm_json(prompt)

    async def _extract_cross_table_relations(
        self, table_chunks: List[ProcessedChunk]
    ) -> List[Dict]:
        summaries = []
        for i, tc in enumerate(table_chunks[:5]):
            cap = tc.metadata.get("table_caption", "未知")
            summaries.append(f"表格{i+1}({cap}):\n{tc.content[:500]}")

        prompt = (
            "分析以下多个表格之间是否存在实体关系。\n"
            "只提取有较高置信度的跨表关系。\n\n"
            + "\n---\n".join(summaries)
            + '\n\n跨表实体关系 (JSON列表, 无则 []):'
        )
        return await self._call_llm_json(prompt)

    # ================================================================
    # 工具
    # ================================================================
    async def _call_llm_json(self, prompt: str) -> List[Dict]:
        try:
            result = await self.llm.ainvoke(prompt)
            return json.loads(result.content)
        except (json.JSONDecodeError, Exception):
            return []

    @staticmethod
    def _deduplicate_triples(triples: List[Dict]) -> List[Dict]:
        seen = set()
        unique = []
        for t in triples:
            h, r, ta = t.get("head", ""), t.get("relation", ""), t.get("tail", "")
            if (h, r, ta) not in seen and h and r and ta:
                seen.add((h, r, ta))
                unique.append(t)
        return unique