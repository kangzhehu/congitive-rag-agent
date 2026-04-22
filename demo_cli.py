#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
启动: python demo_cli.py
"""

import os
import sys
import json
import time
import asyncio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import settings
from src.llm.factory import create_llm
from src.memory.manager import CognitiveMemoryManager
from src.retrieval.retriever import AdvancedRetriever
from src.retrieval.sparse_retriever import BM25Index
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.hallucination import NLIHallucinationDetector
from src.tools.web_search import WebSearchTool
from src.graph.graph_rag import GraphRAGEngine
from src.graph.builder import build_graph
from src.processing.document import DocumentProcessor
from src.ingestion.pipeline import DocumentIngestionPipeline


def init():
    """初始化系统"""
    from qdrant_client import QdrantClient
    from neo4j import GraphDatabase
    from sentence_transformers import SentenceTransformer

    print("[1/6] Loading embedding model...")
    embed_model = SentenceTransformer(settings.EMBEDDING_MODEL)

    print(f"[2/6] Creating LLM ({settings.LLM_PROVIDER})...")
    if settings.LLM_PROVIDER == "qwen_api":
        llm = create_llm("qwen_api", model=settings.QWEN_MODEL, api_key=settings.DASHSCOPE_API_KEY)
    elif settings.LLM_PROVIDER == "qwen_local":
        llm = create_llm("qwen_local", model=settings.QWEN_MODEL, base_url=settings.VLLM_URL)
    else:
        llm = create_llm(settings.LLM_PROVIDER, model=settings.LLM_MODEL,
                         api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL)

    print("[3/6] Connecting databases...")
    qdrant = QdrantClient(url=settings.QDRANT_URL)
    neo4j_drv = GraphDatabase.driver(settings.NEO4J_URI, auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD))
    memory = CognitiveMemoryManager(qdrant, neo4j_drv, embed_model)

    print("[4/6] Building retriever...")
    bm25 = BM25Index() if settings.ENABLE_BM25 else None
    if bm25:
        try:
            records, _ = qdrant.scroll(collection_name="semantic_memory", limit=10000, with_payload=True)
            if records:
                bm25.add_documents([
                    {
                        "content": r.payload.get("content", ""),
                        "id": str(r.id),
                        "user_id": r.payload.get("user_id", "default"),
                    }
                    for r in records if r.payload.get("content")
                ])
                print(f"     BM25: {len(records)} docs indexed")
        except Exception:
            pass

    reranker = None
    if settings.ENABLE_RERANK:
        print(f"[5/6] Loading reranker ({settings.RERANKER_MODEL})...")
        reranker = CrossEncoderReranker(model_name=settings.RERANKER_MODEL)
    else:
        print("[5/6] Reranker disabled")

    nli = NLIHallucinationDetector(model_name=settings.NLI_MODEL) if settings.ENABLE_NLI_CHECK else None
    retriever = AdvancedRetriever(llm, memory, bm25_index=bm25, cross_encoder=reranker)

    web_search = None
    if settings.ENABLE_WEB_SEARCH and settings.SEARCH_API_KEY:
        web_search = WebSearchTool(api_key=settings.SEARCH_API_KEY, provider=settings.SEARCH_PROVIDER)

    graph_rag = GraphRAGEngine(neo4j_drv, llm)

    print("[6/6] Building agent graph...")
    graph = build_graph(llm, memory, retriever, web_search, graph_rag, nli)

    # 文档管道
    pipeline = DocumentIngestionPipeline(DocumentProcessor(llm=llm), memory, llm)

    return graph, memory, pipeline, bm25, qdrant


def make_state(query: str, user_id: str = "default") -> dict:
    return {
        "query": query, "original_query": query, "user_id": user_id,
        "query_analysis": {}, "query_type": "", "entities": [],
        "retrieved_docs": [], "filtered_docs": [], "search_source": "",
        "sub_queries": [], "generation": "",
        "hallucination_check": "", "hallucination_detail": {},
        "rewrite_count": 0, "max_rewrites": 3,
        "working_context": "", "episodic_context": "",
        "memory_decision": "", "final_answer": "",
    }


async def ingest_file(path: str, pipeline, bm25, qdrant, user_id: str = "default"):
    """解析并入库文档 (按 user_id 归属)"""
    result = await pipeline.ingest(path, user_id=user_id)
    print(f"  Chunks: {result['chunks_stored']}, Triples: {result['triples_extracted']}")

    if bm25:
        try:
            records, _ = qdrant.scroll(collection_name="semantic_memory", limit=10000, with_payload=True)
            bm25.clear()
            bm25.add_documents([
                {
                    "content": r.payload.get("content", ""),
                    "id": str(r.id),
                    "user_id": r.payload.get("user_id", "default"),
                }
                for r in records if r.payload.get("content")
            ])
            print(f"  BM25 synced: {bm25.doc_count} docs")
        except Exception:
            pass


def main():
    print("=" * 60)
    print("  Cognitive RAG Agent - CLI Demo")
    print("=" * 60)
    print()

    graph, memory, pipeline, bm25, qdrant = init()

    # 当前用户 (支持 /user 切换，实现多用户隔离测试)
    current_user = os.getenv("CRA_USER", "default")

    print()
    print(f"System ready! (current user: {current_user})")
    print("Commands:")
    print("  /user <id>      - Switch active user (data isolation)")
    print("  /upload <path>  - Upload and ingest a document (to current user)")
    print("  /status         - Show memory status for current user")
    print("  /clear          - Clear current user's working memory")
    print("  /quit           - Exit")
    print()

    while True:
        try:
            query = input(f"[{current_user}] You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not query:
            continue

        if query == "/quit":
            print("Bye!")
            break

        elif query.startswith("/user "):
            new_user = query[6:].strip()
            if new_user:
                current_user = new_user
                print(f"  Switched to user: {current_user}")

        elif query == "/status":
            try:
                from qdrant_client.models import Filter, FieldCondition, MatchValue
                flt = Filter(must=[FieldCondition(
                    key="user_id", match=MatchValue(value=current_user)
                )])
                sem = qdrant.count("semantic_memory", count_filter=flt, exact=True).count
                epi = qdrant.count("episodic_memory", count_filter=flt, exact=True).count
                wm = len(memory.working_memory.get(current_user, []))
                print(f"  User            : {current_user}")
                print(f"  Semantic memory : {sem} chunks")
                print(f"  Episodic memory : {epi} items")
                print(f"  Working memory  : {wm} items")
                if bm25:
                    user_docs = sum(1 for u in bm25.doc_user_ids if u == current_user)
                    print(f"  BM25 index      : {user_docs} docs (user) / {bm25.doc_count} total")
            except Exception as e:
                print(f"  Error: {e}")

        elif query == "/clear":
            memory.clear_working_memory(user_id=current_user)
            print(f"  Working memory cleared for user {current_user}.")

        elif query.startswith("/upload "):
            path = query[8:].strip().strip('"').strip("'")
            if not os.path.exists(path):
                print(f"  File not found: {path}")
                continue
            print(f"  Ingesting {path} for user {current_user}...")
            asyncio.run(ingest_file(path, pipeline, bm25, qdrant, user_id=current_user))

        else:
            t0 = time.perf_counter()
            result = asyncio.run(graph.ainvoke(make_state(query, user_id=current_user)))
            latency = time.perf_counter() - t0

            answer = result.get("final_answer", "No answer")
            print(f"\nBot > {answer}")

            # 详情
            docs = result.get("filtered_docs", [])
            sources = list(set(d.get("method", "?") for d in docs))
            print(f"  [{result.get('query_type', '?')}] "
                  f"docs={len(docs)} sources={sources} "
                  f"rewrites={result.get('rewrite_count', 0)} "
                  f"hallucination={result.get('hallucination_check', '?')} "
                  f"memory={result.get('memory_decision', '?')} "
                  f"latency={latency:.1f}s")
            print()


if __name__ == "__main__":
    main()
