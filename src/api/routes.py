import json
import os
import time
from typing import Optional

from fastapi import APIRouter, UploadFile, File, Form, Request
from fastapi.responses import StreamingResponse

router = APIRouter()


def _extract_user_id(data: dict) -> str:
    """从请求体中提取 user_id，缺失或空值时回退到 'default'"""
    uid = data.get("user_id") or data.get("userId")
    if not uid or not isinstance(uid, str):
        return "default"
    return uid.strip() or "default"


# 全局依赖 (在 main.py 的 lifespan 中注入)
_deps = {}


def set_dependencies(
    agent_graph,
    memory_manager,
    ingestion_pipeline,
    bm25_index=None,
    metrics_collector=None,
    react_engine=None,
    task_planner=None,
    tool_registry=None,
    llm=None,
):
    _deps["graph"] = agent_graph
    _deps["memory"] = memory_manager
    _deps["pipeline"] = ingestion_pipeline
    _deps["bm25"] = bm25_index
    _deps["metrics"] = metrics_collector
    _deps["react"] = react_engine
    _deps["planner"] = task_planner
    _deps["tools"] = tool_registry
    _deps["llm"] = llm


def _initial_state(query: str, user_id: str = "default") -> dict:
    return {
        "query": query,
        "original_query": query,
        "user_id": user_id,
        "query_analysis": {},
        "query_type": "",
        "entities": [],
        "retrieved_docs": [],
        "filtered_docs": [],
        "search_source": "",
        "sub_queries": [],
        "generation": "",
        "hallucination_check": "",
        "hallucination_detail": {},
        "rewrite_count": 0,
        "max_rewrites": 3,
        "working_context": "",
        "episodic_context": "",
        "memory_decision": "",
        "final_answer": "",
    }


# ================================================================
# 同步对话 (集成在线指标)
# ================================================================
@router.post("/chat")
async def chat(request: Request):
    data = await request.json()
    query = data["query"]
    user_id = _extract_user_id(data)

    t0 = time.perf_counter()
    result = await _deps["graph"].ainvoke(_initial_state(query, user_id))
    latency = time.perf_counter() - t0

    if _deps.get("metrics"):
        _deps["metrics"].record_interaction(
            query=query,
            result=result,
            latency_s=latency,
            user_id=user_id,
        )

    return {
        "answer": result.get("final_answer", ""),
        "user_id": user_id,
        "query_type": result.get("query_type", ""),
        "memory_decision": result.get("memory_decision", ""),
        "rewrite_count": result.get("rewrite_count", 0),
        "search_source": result.get("search_source", ""),
        "hallucination_check": result.get("hallucination_check", ""),
        "latency_s": round(latency, 3),
    }


# ================================================================
# 流式对话 (SSE)
# ================================================================
@router.post("/chat/stream")
async def chat_stream(request: Request):
    data = await request.json()
    query = data["query"]
    user_id = _extract_user_id(data)

    async def event_generator():
        async for event in _deps["graph"].astream_events(
            _initial_state(query, user_id), version="v2"
        ):
            kind = event["event"]

            if kind == "on_chain_start":    # 当 LangGraph 进入一个新的节点时触发
                node = event.get("name", "")
                if node:
                    yield f"data: {json.dumps({'type': 'status', 'node': node})}\n\n"

            elif kind == "on_chat_model_stream":    # 当 LangGraph 内部的 LLM 生成新内容时触发
                content = event["data"]["chunk"].content
                if content:
                    yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


# ================================================================
# 用户反馈 (新增)
# ================================================================
@router.post("/chat/feedback")
async def chat_feedback(request: Request):
    """
    记录用户反馈 (简单正负反馈)

    body: {"query": "...", "feedback": "positive" | "negative", "user_id": "..."}
    """
    data = await request.json()
    query = data.get("query", "")
    feedback = data.get("feedback", "")
    user_id = _extract_user_id(data)

    if _deps.get("metrics") and feedback in ("positive", "negative"):
        _deps["metrics"].record_feedback(query, feedback, user_id=user_id)
        return {"status": "recorded"}

    return {"status": "skipped"}


@router.post("/feedback")
async def structured_feedback(request: Request):
    """
    多维度结构化评分

    body: {
        "user_id": "alice",
        "query": "...",
        "answer": "...",
        "accuracy": 1-5,
        "relevance": 1-5,
        "helpfulness": 1-5,
        "comment": "..." (optional),
        "mode": "RAG" | "ReAct" | "Plan",
        "latency_s": 1.23 (optional)
    }
    """
    data = await request.json()
    if not _deps.get("metrics"):
        return {"status": "skipped", "reason": "metrics disabled"}

    _deps["metrics"].record_rating(
        user_id=_extract_user_id(data),
        query=data.get("query", ""),
        answer=data.get("answer", ""),
        ratings={
            "accuracy": int(data.get("accuracy", 0) or 0),
            "relevance": int(data.get("relevance", 0) or 0),
            "helpfulness": int(data.get("helpfulness", 0) or 0),
        },
        comment=data.get("comment", ""),
        mode=data.get("mode", ""),
        latency_s=data.get("latency_s"),
    )
    return {"status": "recorded"}


# ================================================================
# 文档上传 (同步 BM25 索引)
# ================================================================
@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    user_id: str = Form("default"),
):
    """上传文档入库 (按 user_id 隔离)"""
    os.makedirs("/tmp/uploads", exist_ok=True)
    safe_user = user_id.strip() or "default"
    file_path = f"/tmp/uploads/{file.filename}"

    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    result = await _deps["pipeline"].ingest(file_path, user_id=safe_user)

    return {"status": "success", "user_id": safe_user, **result}


# ================================================================
# 在线指标查看 (新增)
# ================================================================
@router.get("/metrics")
async def get_metrics(
    date: Optional[str] = None, user_id: Optional[str] = None
):
    """
    查看在线指标

    query params:
      date: "2026-04-04" (可选)
      user_id: 指定用户 (可选，不传则全量)
    """
    if not _deps.get("metrics"):
        return {"error": "metrics not enabled"}

    _deps["metrics"].flush()
    return _deps["metrics"].compute_daily_report(date, user_id=user_id)


@router.get("/metrics/events")
async def get_metric_events(
    limit: int = 50,
    user_id: Optional[str] = None,
    event_type: Optional[str] = None,
):
    """返回最近若干条原始事件 (供前端看板列表展示)"""
    if not _deps.get("metrics"):
        return {"events": []}
    _deps["metrics"].flush()
    events = _deps["metrics"]._load_events(None)
    if user_id:
        events = [e for e in events if e.get("user_id") == user_id]
    if event_type:
        events = [e for e in events if e.get("type") == event_type]
    return {"events": events[-limit:][::-1]}


# ================================================================
# 知识库管理 (新增)
# ================================================================
@router.get("/knowledge/stats")
async def knowledge_stats(user_id: Optional[str] = None):
    """
    知识库统计: 文档数、实体数、图谱关系数
    user_id=None 时返回全量；否则按用户过滤
    """
    try:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        mem = _deps["memory"]

        if user_id:
            flt = Filter(
                must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
            )
            sem_count = mem.qdrant.count(
                collection_name="semantic_memory", count_filter=flt, exact=True
            ).count
            epi_count = mem.qdrant.count(
                collection_name="episodic_memory", count_filter=flt, exact=True
            ).count
        else:
            sem_count = mem.qdrant.get_collection("semantic_memory").points_count
            epi_count = mem.qdrant.get_collection("episodic_memory").points_count

        # 图谱统计
        graph_stats = {"entities": 0, "relations": 0}
        try:
            with mem.neo4j.session() as session:
                if user_id:
                    result = session.run(
                        "MATCH (n:Entity {user_id: $u}) RETURN count(n) AS entities",
                        u=user_id,
                    )
                    graph_stats["entities"] = result.single()["entities"]
                    result = session.run(
                        "MATCH ()-[r:RELATION {user_id: $u}]->() RETURN count(r) AS relations",
                        u=user_id,
                    )
                    graph_stats["relations"] = result.single()["relations"]
                else:
                    result = session.run("MATCH (n:Entity) RETURN count(n) AS entities")
                    graph_stats["entities"] = result.single()["entities"]
                    result = session.run(
                        "MATCH ()-[r:RELATION]->() RETURN count(r) AS relations"
                    )
                    graph_stats["relations"] = result.single()["relations"]
        except Exception:
            pass

        if user_id:
            wm_count = len(mem.working_memory.get(user_id, []))
            bm25_count = (
                sum(1 for u in _deps["bm25"].doc_user_ids if u == user_id)
                if _deps.get("bm25") else 0
            )
        else:
            wm_count = sum(len(v) for v in mem.working_memory.values())
            bm25_count = _deps["bm25"].doc_count if _deps.get("bm25") else 0

        return {
            "user_id": user_id or "all",
            "semantic_memory": {"chunks": sem_count},
            "episodic_memory": {"items": epi_count},
            "working_memory": {"items": wm_count},
            "knowledge_graph": graph_stats,
            "bm25_index": {"docs": bm25_count},
        }
    except Exception as e:
        return {"error": str(e)}


@router.get("/knowledge/search")
async def knowledge_search(q: str, top_k: int = 5, user_id: str = "default"):
    """知识库检索 (不经过 Agent，按 user_id 过滤)"""
    results = _deps["memory"].search_semantic(q, user_id=user_id, top_k=top_k)
    return {
        "query": q,
        "user_id": user_id,
        "results": [
            {
                "content": r["content"][:500],
                "score": round(r["score"], 4),
                "metadata": r.get("metadata", {}),
            }
            for r in results
        ],
    }


@router.get("/knowledge/graph")
async def knowledge_graph_query(entity: str, depth: int = 2, user_id: str = "default"):
    """知识图谱查询 (按 user_id 过滤)"""
    results = _deps["memory"].search_graph(entity, user_id=user_id, depth=depth)
    return {"entity": entity, "user_id": user_id, "depth": depth, "relations": results}


@router.delete("/knowledge/clear")
async def clear_knowledge_base():
    """清空知识库 (危险操作)"""
    try:
        _deps["memory"].qdrant.delete_collection("semantic_memory")
        _deps["memory"].qdrant.delete_collection("episodic_memory")
        _deps["memory"]._init_collections()
        _deps["memory"].clear_working_memory()
        if _deps.get("bm25"):
            _deps["bm25"].clear()
        return {"status": "cleared"}
    except Exception as e:
        return {"error": str(e)}


# ================================================================
# Agent 工具调用 (ReAct)
# ================================================================
@router.post("/agent/react")
async def agent_react(request: Request):
    """
    ReAct 模式: Agent 自主推理并调用工具完成任务

    body: {"query": "...", "context": "..."}
    返回: {"answer": str, "steps": [...], "tool_calls": int}
    """
    data = await request.json()
    query = data["query"]
    context = data.get("context", "")

    if not _deps.get("react"):
        return {"error": "ReAct engine not initialized"}

    t0 = time.perf_counter()
    result = await _deps["react"].run(query=query, context=context)
    latency = time.perf_counter() - t0

    return {
        **result,
        "latency_s": round(latency, 3),
    }


@router.post("/agent/plan")
async def agent_plan(request: Request):
    """
    Plan-and-Execute 模式: 复杂任务拆解并逐步执行

    body: {"task": "...", "context": "..."}
    返回: {"goal": str, "steps": [...], "final_answer": str, "status": str}
    """
    data = await request.json()
    task = data["task"]
    context = data.get("context", "")

    if not _deps.get("planner"):
        return {"error": "Task planner not initialized"}

    t0 = time.perf_counter()
    plan = await _deps["planner"].plan_and_execute(task=task, context=context)
    latency = time.perf_counter() - t0

    return {
        "goal": plan.goal,
        "steps": [
            {
                "step_id": s.step_id,
                "description": s.description,
                "status": s.status,
                "result": s.result[:500],
                "tool_used": s.tool_used,
            }
            for s in plan.steps
        ],
        "final_answer": plan.final_answer,
        "status": plan.status,
        "latency_s": round(latency, 3),
    }


@router.get("/agent/tools")
async def list_tools():
    """列出所有可用工具"""
    if not _deps.get("tools"):
        return {"tools": []}

    return {
        "tools": [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
                "is_async": t.is_async,
            }
            for t in _deps["tools"].list_tools()
        ]
    }


# ================================================================
# 记忆维护 (新增)
# ================================================================
@router.post("/memory/maintenance")
async def run_memory_maintenance(request: Request):
    """执行记忆维护: 反思 + 压缩 + 提升 + 遗忘 (可指定 user_id 做反思)"""
    from src.memory.reflection import MemoryReflection

    try:
        data = await request.json()
    except Exception:
        data = {}
    user_id = _extract_user_id(data)

    reflection = MemoryReflection(
        llm=_deps.get("llm"),
        memory_manager=_deps["memory"],
    )
    result = await reflection.run_maintenance(user_id=user_id)
    return result


# ================================================================
# 健康检查
# ================================================================
@router.get("/health")
async def health():
    return {"status": "ok", "version": "2.0.0"}
