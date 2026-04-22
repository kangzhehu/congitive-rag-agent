"""
应用启动入口 
初始化顺序 (每一步都依赖前一步):
  1. Embedding 模型 → 最底层，向量化文本需要它
  2. LLM (大语言模型) → 推理、生成回答需要它
  3. Qdrant + Neo4j → 存储后端，记忆和知识都存在这里
  4. 记忆管理器 → 操作存储的统一入口
  5. BM25 索引 (可选) → 关键词检索
  6. Cross-encoder (可选) → 精排模型
  7. NLI 检测器 (可选) → 幻觉检测
  8. 检索器 → 把上面的组件组合成多路召回+精排的检索链路
  9. Web Search (可选) → 外部搜索回退
  10. GraphRAG → 社区发现与摘要
  11. ReAct + TaskPlanner → 工具系统和任务规划
  12. LangGraph Agent → 把所有节点编织成状态图
  13. 文档摄入管道 → 处理上传的文档
  14. 在线指标收集器 → 运行时数据收集
  15. 注入到 FastAPI 路由 → 启动服务
"""

import asyncio
import uvicorn
from contextlib import asynccontextmanager

from fastapi import FastAPI
from qdrant_client import QdrantClient
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

from config import settings
from src.llm.factory import create_llm
from src.memory.manager import CognitiveMemoryManager
from src.memory.importance import ImportanceScorer
from src.retrieval.retriever import AdvancedRetriever
from src.retrieval.sparse_retriever import BM25Index
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.hallucination import NLIHallucinationDetector
from src.tools.web_search import WebSearchTool
from src.graph.graph_rag import GraphRAGEngine
from src.graph.builder import build_graph
from src.processing.document import DocumentProcessor
from src.ingestion.pipeline import DocumentIngestionPipeline
from src.evaluation.online_metrics import OnlineMetricsCollector
from src.tools.tool_registry import ToolRegistry, ReActEngine
from src.tools.builtin_tools import register_builtin_tools
from src.tools.task_planner import TaskPlanner
from src.api.routes import router, set_dependencies


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""

    # 1. Embedding 模型
    print("[INIT] Loading embedding model...")
    embed_model = SentenceTransformer(settings.EMBEDDING_MODEL)

    # 2. LLM (通过工厂创建，支持 Qwen/OpenAI/Compatible)
    print(f"[INIT] Creating LLM (provider={settings.LLM_PROVIDER})...")
    if settings.LLM_PROVIDER == "qwen_api":
        llm = create_llm(
            provider="qwen_api",
            model=settings.QWEN_MODEL,
            api_key=settings.DASHSCOPE_API_KEY,
        )
    elif settings.LLM_PROVIDER == "qwen_local":
        llm = create_llm(
            provider="qwen_local",
            model=settings.QWEN_MODEL,
            base_url=settings.VLLM_URL,
        )
    else:
        llm = create_llm(
            provider=settings.LLM_PROVIDER,
            model=settings.LLM_MODEL,
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
        )

    # 3. 存储后端
    qdrant_client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY,prefer_grpc=True)
    neo4j_driver = GraphDatabase.driver(
        settings.NEO4J_URI,
        auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
    )

    # 4. 记忆管理器 (注入重要性评分器)
    importance_scorer = ImportanceScorer(
        weights_path=settings.IMPORTANCE_WEIGHTS_PATH or None
    )
    memory_manager = CognitiveMemoryManager(
        qdrant_client=qdrant_client,
        neo4j_driver=neo4j_driver,
        embedding_model=embed_model,
        importance_scorer=importance_scorer,
    )

    # 5. BM25 索引 (可选)
    bm25_index = None
    if settings.ENABLE_BM25:
        print("[INIT] Initializing BM25 index...")
        bm25_index = BM25Index()
        try:
            records, _ = qdrant_client.scroll(
                collection_name="semantic_memory",
                limit=10000,
                with_payload=True,
            )
            if records:
                bm25_docs = [
                    {
                        "content": r.payload.get("content", ""),
                        "id": str(r.id),
                        "metadata": r.payload.get("metadata", {}),
                        "user_id": r.payload.get("user_id", "default"),
                    }
                    for r in records
                    if r.payload.get("content")
                ]
                bm25_index.add_documents(bm25_docs)
                print(f"[INIT] BM25 indexed {len(bm25_docs)} documents")
        except Exception as e:
            print(f"[INIT] BM25 sync skipped: {e}")

    # 6. Cross-encoder 精排 (可选)
    cross_encoder = None
    if settings.ENABLE_RERANK:
        print(f"[INIT] Loading reranker: {settings.RERANKER_MODEL}...")
        cross_encoder = CrossEncoderReranker(model_name=settings.RERANKER_MODEL)

    # 7. NLI 幻觉检测器 (可选，延迟加载)
    nli_detector = None
    if settings.ENABLE_NLI_CHECK:
        print(f"[INIT] NLI detector ready (lazy load): {settings.NLI_MODEL}")
        nli_detector = NLIHallucinationDetector(model_name=settings.NLI_MODEL)

    # 8. 检索器
    retriever = AdvancedRetriever(
        llm=llm,
        memory_manager=memory_manager,
        bm25_index=bm25_index,
        cross_encoder=cross_encoder,
    )

    # 9. Web Search 工具 (可选)
    web_search = None
    if settings.ENABLE_WEB_SEARCH and settings.SEARCH_API_KEY:
        print(f"[INIT] Web search enabled (provider={settings.SEARCH_PROVIDER})")
        web_search = WebSearchTool(
            api_key=settings.SEARCH_API_KEY,
            provider=settings.SEARCH_PROVIDER,
        )

    # 10. GraphRAG 引擎
    graph_rag = GraphRAGEngine(neo4j_driver=neo4j_driver, llm=llm)

    # 11. ReAct 工具系统
    print("[INIT] Registering tools and ReAct engine...")
    tool_registry = ToolRegistry()
    register_builtin_tools(
        registry=tool_registry,
        memory_manager=memory_manager,
        retriever=retriever,
        web_search_tool=web_search,
        graph_rag=graph_rag,
        llm=llm,
    )
    react_engine = ReActEngine(llm=llm, tool_registry=tool_registry)
    task_planner = TaskPlanner(llm=llm, react_engine=react_engine)

    # 12. LangGraph
    agent_graph = build_graph(
        llm=llm,
        memory_manager=memory_manager,
        retriever=retriever,
        web_search=web_search,
        graph_rag=graph_rag,
        nli_detector=nli_detector,
        react_engine=react_engine,
        task_planner=task_planner,
    )

    # 13. 文档摄入管道 (传入 BM25 以支持增量更新)
    doc_processor = DocumentProcessor(llm=llm, vision_model=None)
    ingestion_pipeline = DocumentIngestionPipeline(
        doc_processor=doc_processor,
        memory_manager=memory_manager,
        llm=llm,
        bm25_index=bm25_index,
    )

    # 14. 在线指标收集器
    metrics_collector = None
    if settings.ENABLE_ONLINE_METRICS:
        metrics_collector = OnlineMetricsCollector(
            storage_path=settings.METRICS_PATH
        )

    # 15. 注入到路由
    set_dependencies(
        agent_graph,
        memory_manager,
        ingestion_pipeline,
        bm25_index=bm25_index,
        metrics_collector=metrics_collector,
        react_engine=react_engine,
        task_planner=task_planner,
        tool_registry=tool_registry,
        llm=llm,
    )

    # 16. 后台定时任务: 每日执行一次记忆主动遗忘 (P3)
    from src.memory.reflection import MemoryReflection

    async def _periodic_forgetting():
        # 首次延迟 5 分钟启动，避免与启动过程争抢资源
        await asyncio.sleep(300)
        reflection = MemoryReflection(llm=llm, memory_manager=memory_manager)
        interval_s = settings.FORGETTING_INTERVAL_HOURS * 3600
        while True:
            try:
                forgotten = await reflection.active_forgetting(
                    threshold_days=settings.FORGETTING_THRESHOLD_DAYS
                )
                print(f"[MAINTENANCE] active_forgetting removed {forgotten} items")
            except Exception as e:
                print(f"[MAINTENANCE] active_forgetting error: {e}")
            await asyncio.sleep(interval_s)

    forgetting_task = None
    if settings.ENABLE_SCHEDULED_FORGETTING:
        forgetting_task = asyncio.create_task(_periodic_forgetting())
        print(
            f"[INIT] Scheduled forgetting enabled "
            f"(interval={settings.FORGETTING_INTERVAL_HOURS}h, "
            f"threshold={settings.FORGETTING_THRESHOLD_DAYS}d)"
        )

    print("[INIT] All components ready")
    yield

    # 清理
    if forgetting_task:
        forgetting_task.cancel()
        try:
            await forgetting_task
        except (asyncio.CancelledError, Exception):
            pass
    if metrics_collector:
        metrics_collector.flush()
    neo4j_driver.close()
    print("[SHUTDOWN] Cleaned up.")


app = FastAPI(
    title="Cognitive RAG Agent",
    description="基于认知记忆架构与 RAG 的 Agent 智能助手 (企业级)",
    version="2.0.0",
    lifespan=lifespan,
)

app.include_router(router)

if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=True)
