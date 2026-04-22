
"""
全局配置：从 .env 文件加载，所有模块通过此文件获取配置
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # --- LLM Provider ---
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")

    # --- OpenAI ---
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    JUDGE_LLM_MODEL: str = os.getenv("JUDGE_LLM_MODEL", "gpt-4o")

    # --- Qwen 配置 ---
    DASHSCOPE_API_KEY: str = os.getenv("DASHSCOPE_API_KEY", "")
    QWEN_MODEL: str = os.getenv("QWEN_MODEL", "qwen-plus")
    VLLM_URL: str = os.getenv("VLLM_URL", "http://localhost:8000/v1")

    # --- Embedding ---
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5")
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "1024"))

    # --- Reranker ---
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    ENABLE_RERANK: bool = os.getenv("ENABLE_RERANK", "true").lower() == "true"

    # --- BM25 ---
    ENABLE_BM25: bool = os.getenv("ENABLE_BM25", "true").lower() == "true"

    # --- NLI 幻觉检测 ---
    NLI_MODEL: str = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-base")
    ENABLE_NLI_CHECK: bool = os.getenv("ENABLE_NLI_CHECK", "true").lower() == "true"
    NLI_THRESHOLD: float = float(os.getenv("NLI_THRESHOLD", "0.5"))

    # --- Search API ---
    SEARCH_API_KEY: str = os.getenv("SEARCH_API_KEY", "")
    SEARCH_PROVIDER: str = os.getenv("SEARCH_PROVIDER", "tavily")
    ENABLE_WEB_SEARCH: bool = os.getenv("ENABLE_WEB_SEARCH", "false").lower() == "true"

    # --- Qdrant ---
    QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    QDRANT_API_KEY: str = os.getenv("QDRANT_API_KEY", "xxx")

    # --- Neo4j ---
    NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "xxxxxxxx")

    # --- Memory ---
    WORKING_MEMORY_CAPACITY: int = 7
    EPISODIC_DECAY_LAMBDA: float = 0.01
    IMPORTANCE_THRESHOLD: float = 0.6
    IMPORTANCE_WEIGHTS_PATH: str = os.getenv("IMPORTANCE_WEIGHTS_PATH", "")

    # --- 定时主动遗忘 (P3) ---
    ENABLE_SCHEDULED_FORGETTING: bool = os.getenv(
        "ENABLE_SCHEDULED_FORGETTING", "true"
    ).lower() == "true"
    FORGETTING_INTERVAL_HOURS: int = int(os.getenv("FORGETTING_INTERVAL_HOURS", "24"))
    FORGETTING_THRESHOLD_DAYS: int = int(os.getenv("FORGETTING_THRESHOLD_DAYS", "30"))

    # --- PDF 表格解析 ---
    PDF_USE_PDFPLUMBER: bool = os.getenv("PDF_USE_PDFPLUMBER", "true").lower() == "true"

    # --- Retrieval ---
    DEFAULT_TOP_K: int = 5
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64
    MAX_REWRITES: int = 3

    # --- Online Metrics ---
    ENABLE_ONLINE_METRICS: bool = os.getenv("ENABLE_ONLINE_METRICS", "true").lower() == "true"
    METRICS_PATH: str = os.getenv("METRICS_PATH", "metrics.jsonl")

    # --- Server ---
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))


settings = Settings()



