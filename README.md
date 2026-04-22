# 🧠 Cognitive RAG Agent

基于认知记忆架构与 RAG 的 Agent 智能助手
```text
cognitive-rag-agent/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── docker-compose.yml
├── config.py
├── main.py                          # 启动入口
│
├── src/
│   ├── __init__.py
│   ├── models.py                    # 所有数据模型
│   │
│   ├── memory/
│   │   ├── __init__.py
│   │   └── manager.py              # 四层认知记忆管理器
│   │
│   ├── processing/
│   │   ├── __init__.py
│   │   └── document.py             # 多模态文档处理管道
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── retriever.py            # 高级检索器
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── pipeline.py             # 文档摄入管道
│   │
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── state.py                # LangGraph 状态定义
│   │   ├── nodes.py                # 所有节点函数
│   │   └── builder.py              # 构建状态图
│   │
│   └── api/
│       ├── __init__.py
│       └── routes.py               # FastAPI 路由
│
├── evaluation/
│   ├── __init__.py
│   ├── dataset.py                   # 评估数据集构建
│   ├── evaluators.py                # 三维度评估器
│   └── run_eval.py                  # 评估主脚本
│
└── data/
    └── eval_dataset.json            # 评估数据集(人工审核后)
```



## Architecture

```text
用户查询
   │
   ▼
┌──────────────────────────────────────────────────────┐
│                FastAPI Async Backend                  │
│  ┌────────────────────────────────────────────────┐  │
│  │            LangGraph State Machine              │  │
│  │                                                 │  │
│  │  Query Analysis ──→ 路由 ──→ 检索 ──→ 评分 ──→ │  │
│  │  [通过] → 生成 → 幻觉检测 → 记忆固化           │  │
│  │  [不通过] → 查询重写 → 再检索 (循环)            │  │
│  └──────────┬──────────────────┬───────────────────┘  │
│             │                  │                      │
│    ┌────────▼───────┐  ┌──────▼──────────┐           │
│    │  Qdrant 向量库  │  │  Neo4j 图数据库  │           │
│    └────────────────┘  └─────────────────┘           │
│             │                                        │
│    ┌────────▼────────────────────────────┐           │
│    │    四层认知记忆架构                   │           │
│    │  感知 → 工作 → 情景 → 语义           │           │
│    └─────────────────────────────────────┘           │
└──────────────────────────────────────────────────────┘
```
## Detail
```text
main.py (启动入口)
  │
  ├── 初始化 embed_model, llm, qdrant, neo4j
  │
  ├── CognitiveMemoryManager(qdrant, neo4j, embed_model)
  │     ├── _init_collections()          创建 Qdrant 集合
  │     ├── perceive()                   ← graph/nodes.py: query_analysis
  │     ├── get_working_context()        ← graph/nodes.py: query_analysis, generate
  │     ├── recall_episodic()            ← graph/nodes.py: query_analysis
  │     ├── search_semantic()            ← retrieval/retriever.py: basic_retrieve
  │     ├── search_graph()               ← retrieval/retriever.py: graph_retrieve
  │     ├── store_semantic_chunks()      ← ingestion/pipeline.py: ingest
  │     ├── store_graph_triples()        ← ingestion/pipeline.py: ingest
  │     └── consolidate_interaction()    ← graph/nodes.py: memory_consolidation
  │
  ├── AdvancedRetriever(llm, memory_manager)
  │     ├── basic_retrieve()             ← graph/nodes.py: semantic_retrieve
  │     ├── hyde_retrieve()              ← graph/nodes.py: semantic_retrieve (needs_hyde)
  │     ├── mqe_retrieve()               ← graph/nodes.py: semantic_retrieve (high complexity)
  │     ├── graph_retrieve()             ← graph/nodes.py: hybrid_retrieve
  │     └── rewrite_query()              ← graph/nodes.py: query_rewrite
  │
  ├── build_graph(llm, memory_manager, retriever)
  │     └── AgentNodes(llm, memory_manager, retriever)
  │           ├── query_analysis         节点1: 读取记忆 → 分析查询
  │           ├── semantic_retrieve      节点2a: 语义检索 (basic/hyde/mqe)
  │           ├── hybrid_retrieve        节点2b: 混合检索 (graph+vector)
  │           ├── decompose_query        节点2c: 问题分解
  │           ├── document_grading       节点3: 文档评分
  │           ├── query_rewrite          节点4: 查询重写 (循环)
  │           ├── generate               节点5: 生成回答
  │           ├── hallucination_check    节点6: 幻觉检测
  │           ├── direct_answer          节点7: 简单问题直答
  │           └── memory_consolidation   节点8: 记忆固化
  │
  ├── DocumentIngestionPipeline(doc_processor, memory_manager, llm)
  │     └── ingest(file_path)
  │           ├── DocumentProcessor.process_pipeline()   解析+切块
  │           ├── memory_manager.store_semantic_chunks()  → Qdrant
  │           ├── _extract_*_entities()                   LLM提取三元组
  │           └── memory_manager.store_graph_triples()    → Neo4j
  │
  └── FastAPI(router)
        ├── POST /chat           → graph.ainvoke()
        ├── POST /chat/stream    → graph.astream_events()
        ├── POST /upload         → pipeline.ingest()
        └── GET  /health
```

Tech Stack
- Framework: LangGraph, FastAPI
- Vector DB: Qdrant
- Graph DB: Neo4j
- Document Parsing: MarkItDown
- Retrieval: HyDE, Multi-Query Expansion
- Language: Python 3.10+
- 
## Quick Start
```bash
# 1. 启动依赖服务
docker-compose up -d

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量
cp .env.example .env
# 编辑 .env 填入 API Key

# 4. 启动服务
python main.py
```

## API
```Bash

# 上传文档
curl -X POST http://localhost:8000/upload \
  -F "file=@document.pdf"

# 对话
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "你好", "session_id": "user_001"}'

# 流式对话
curl -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "介绍一下项目架构"}'
```