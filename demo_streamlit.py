#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Streamlit 交互演示界面 (多用户 + 评分 + 指标看板)

启动: streamlit run demo_streamlit.py
"""

import os
import sys
import json
import time
import asyncio
import tempfile

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import settings
from src.llm.factory import create_llm
from src.memory.manager import CognitiveMemoryManager
from src.memory.importance import ImportanceScorer
from src.memory.reflection import MemoryReflection
from src.retrieval.retriever import AdvancedRetriever
from src.retrieval.sparse_retriever import BM25Index
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.hallucination import NLIHallucinationDetector
from src.tools.web_search import WebSearchTool
from src.graph.graph_rag import GraphRAGEngine
from src.graph.builder import build_graph
from src.processing.document import DocumentProcessor
from src.ingestion.pipeline import DocumentIngestionPipeline
from src.tools.tool_registry import ToolRegistry, ReActEngine
from src.tools.builtin_tools import register_builtin_tools
from src.tools.task_planner import TaskPlanner
from src.evaluation.online_metrics import OnlineMetricsCollector


def run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@st.cache_resource
def init_system():
    from qdrant_client import QdrantClient
    from neo4j import GraphDatabase
    from sentence_transformers import SentenceTransformer

    with st.spinner("Loading embedding model..."):
        embed_model = SentenceTransformer(settings.EMBEDDING_MODEL)

    if settings.LLM_PROVIDER == "qwen_api":
        llm = create_llm("qwen_api", model=settings.QWEN_MODEL, api_key=settings.DASHSCOPE_API_KEY)
    elif settings.LLM_PROVIDER == "qwen_local":
        llm = create_llm("qwen_local", model=settings.QWEN_MODEL, base_url=settings.VLLM_URL)
    else:
        llm = create_llm(settings.LLM_PROVIDER, model=settings.LLM_MODEL,
                         api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL)

    qdrant_client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY, prefer_grpc=False, timeout=20)
    neo4j_driver = GraphDatabase.driver(
        settings.NEO4J_URI, auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD)
    )

    scorer = ImportanceScorer(weights_path=settings.IMPORTANCE_WEIGHTS_PATH or None)
    memory_manager = CognitiveMemoryManager(
        qdrant_client, neo4j_driver, embed_model, importance_scorer=scorer
    )

    bm25 = BM25Index() if settings.ENABLE_BM25 else None
    if bm25:
        try:
            records, _ = qdrant_client.scroll(
                collection_name="semantic_memory", limit=10000, with_payload=True
            )
            if records:
                bm25.add_documents([
                    {
                        "content": r.payload.get("content", ""),
                        "id": str(r.id),
                        "user_id": r.payload.get("user_id", "default"),
                    }
                    for r in records if r.payload.get("content")
                ])
        except Exception:
            pass

    cross_encoder = None
    if settings.ENABLE_RERANK:
        with st.spinner("Loading reranker model..."):
            cross_encoder = CrossEncoderReranker(model_name=settings.RERANKER_MODEL)

    nli = NLIHallucinationDetector(model_name=settings.NLI_MODEL) if settings.ENABLE_NLI_CHECK else None

    retriever = AdvancedRetriever(llm, memory_manager, bm25_index=bm25, cross_encoder=cross_encoder)

    web_search = None
    if settings.ENABLE_WEB_SEARCH and settings.SEARCH_API_KEY:
        web_search = WebSearchTool(api_key=settings.SEARCH_API_KEY, provider=settings.SEARCH_PROVIDER)

    graph_rag = GraphRAGEngine(neo4j_driver, llm)
    agent_graph = build_graph(llm, memory_manager, retriever, web_search, graph_rag, nli)

    doc_processor = DocumentProcessor(llm=llm)
    pipeline = DocumentIngestionPipeline(doc_processor, memory_manager, llm, bm25_index=bm25)

    reflection = MemoryReflection(llm, memory_manager)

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

    metrics = OnlineMetricsCollector(storage_path=settings.METRICS_PATH)

    return {
        "graph": agent_graph,
        "memory": memory_manager,
        "pipeline": pipeline,
        "reflection": reflection,
        "bm25": bm25,
        "qdrant": qdrant_client,
        "react": react_engine,
        "planner": task_planner,
        "tools": tool_registry,
        "llm": llm,
        "metrics": metrics,
    }


def make_state(query: str, user_id: str) -> dict:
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


# ====================================================================
# 对话 Tab
# ====================================================================
def render_chat_tab(system, user_id: str, agent_mode: str):
    msg_store_key = f"messages_{user_id}"
    if msg_store_key not in st.session_state:
        st.session_state[msg_store_key] = []
    messages = st.session_state[msg_store_key]

    for i, msg in enumerate(messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("details"):
                with st.expander("🔍 检索详情"):
                    st.json(msg["details"])
            # 历史回答的评分状态
            if msg["role"] == "assistant" and msg.get("rated"):
                r = msg["rated"]
                st.caption(
                    f"已评分: 准确性 {r['accuracy']}⭐  相关性 {r['relevance']}⭐  "
                    f"有用性 {r['helpfulness']}⭐  (平均 {r['avg']:.1f})"
                )
            elif msg["role"] == "assistant":
                render_rating_form(system, user_id, messages, i, msg)

    if prompt := st.chat_input("输入你的问题..."):
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            t0 = time.perf_counter()

            if agent_mode == "ReAct 工具调用":
                with st.spinner("Agent 推理中..."):
                    react_result = run_async(
                        system["react"].run(query=prompt, context="")
                    )
                    latency = time.perf_counter() - t0
                answer = react_result.get("answer", "无法回答")
                st.markdown(answer)
                details = {
                    "mode": "ReAct",
                    "tool_calls": react_result.get("tool_calls", 0),
                    "latency_s": round(latency, 2),
                    "user_id": user_id,
                    "reasoning_steps": [
                        {
                            "thought": s.get("thought", ""),
                            "action": s.get("action", ""),
                            "observation": s.get("observation", "")[:200],
                        }
                        for s in react_result.get("steps", [])
                    ],
                }

            elif agent_mode == "任务规划":
                with st.spinner("任务规划与执行中..."):
                    plan = run_async(
                        system["planner"].plan_and_execute(task=prompt, context="")
                    )
                    latency = time.perf_counter() - t0
                answer = plan.final_answer or "任务执行完成但无最终答案"
                st.markdown(answer)
                details = {
                    "mode": "Plan-and-Execute",
                    "goal": plan.goal,
                    "status": plan.status,
                    "total_steps": len(plan.steps),
                    "latency_s": round(latency, 2),
                    "user_id": user_id,
                    "steps": [
                        {"desc": s.description, "status": s.status, "tool": s.tool_used}
                        for s in plan.steps
                    ],
                }

            else:
                with st.spinner("思考中..."):
                    result = run_async(
                        system["graph"].ainvoke(make_state(prompt, user_id))
                    )
                    latency = time.perf_counter() - t0
                answer = result.get("final_answer", "无法回答")
                st.markdown(answer)
                docs = result.get("filtered_docs", [])
                details = {
                    "mode": "RAG",
                    "user_id": user_id,
                    "query_type": result.get("query_type", ""),
                    "search_source": result.get("search_source", ""),
                    "rewrite_count": result.get("rewrite_count", 0),
                    "hallucination_check": result.get("hallucination_check", ""),
                    "memory_decision": result.get("memory_decision", ""),
                    "latency_s": round(latency, 2),
                    "docs_used": len(docs),
                    "recall_sources": list(set(d.get("method", "?") for d in docs)),
                }

                # 记录交互指标
                system["metrics"].record_interaction(
                    query=prompt, result=result, latency_s=latency, user_id=user_id
                )

            messages.append({
                "role": "assistant",
                "content": answer,
                "details": details,
                "query": prompt,
                "latency_s": details["latency_s"],
                "mode": details["mode"],
            })

            st.rerun()


def render_rating_form(system, user_id, messages, msg_index, msg):
    """为单条 assistant 回答显示多维度评分表单"""
    with st.expander("⭐ 评分这条回答"):
        with st.form(key=f"rate_form_{user_id}_{msg_index}"):
            c1, c2, c3 = st.columns(3)
            with c1:
                accuracy = st.slider("准确性", 1, 5, 3, key=f"acc_{msg_index}")
            with c2:
                relevance = st.slider("相关性", 1, 5, 3, key=f"rel_{msg_index}")
            with c3:
                helpfulness = st.slider("有用性", 1, 5, 3, key=f"help_{msg_index}")
            comment = st.text_input("评论 (可选)", key=f"cmt_{msg_index}")
            submitted = st.form_submit_button("提交评分")
            if submitted:
                avg = (accuracy + relevance + helpfulness) / 3
                system["metrics"].record_rating(
                    user_id=user_id,
                    query=msg.get("query", ""),
                    answer=msg.get("content", ""),
                    ratings={
                        "accuracy": accuracy,
                        "relevance": relevance,
                        "helpfulness": helpfulness,
                    },
                    comment=comment,
                    mode=msg.get("mode", ""),
                    latency_s=msg.get("latency_s"),
                )
                messages[msg_index]["rated"] = {
                    "accuracy": accuracy,
                    "relevance": relevance,
                    "helpfulness": helpfulness,
                    "avg": avg,
                }
                st.success(f"评分已记录 (平均 {avg:.1f})")
                st.rerun()


# ====================================================================
# 批量评测 Tab
# ====================================================================
def render_batch_eval_tab(system, user_id: str):
    st.subheader("批量评测")
    st.caption(
        "上传 JSONL 数据集, 每行格式: `{\"query\": \"...\", \"reference\": \"...(可选)\"}`. "
        "批量运行 Agent 并导出结果，便于人工打分 / 与参考答案对比。"
    )

    uploaded = st.file_uploader(
        "上传评测集 (JSONL)", type=["jsonl"], key="eval_upload"
    )

    col_a, col_b = st.columns([1, 1])
    with col_a:
        limit = st.number_input("最多运行样本数", 1, 500, 20)
    with col_b:
        mode = st.selectbox(
            "模式", ["RAG", "ReAct", "Plan"], index=0, key="eval_mode"
        )

    if uploaded and st.button("▶ 开始批量评测"):
        lines = uploaded.read().decode("utf-8").strip().split("\n")
        dataset = []
        for line in lines[: int(limit)]:
            try:
                dataset.append(json.loads(line))
            except json.JSONDecodeError:
                continue

        results = []
        progress = st.progress(0.0, text="评测中...")

        for i, item in enumerate(dataset):
            q = item.get("query", "")
            ref = item.get("reference", "")
            t0 = time.perf_counter()
            try:
                if mode == "ReAct":
                    out = run_async(system["react"].run(query=q, context=""))
                    answer = out.get("answer", "")
                    details = {"tool_calls": out.get("tool_calls", 0)}
                elif mode == "Plan":
                    plan = run_async(
                        system["planner"].plan_and_execute(task=q, context="")
                    )
                    answer = plan.final_answer or ""
                    details = {"steps": len(plan.steps), "status": plan.status}
                else:
                    res = run_async(system["graph"].ainvoke(make_state(q, user_id)))
                    answer = res.get("final_answer", "")
                    details = {
                        "query_type": res.get("query_type", ""),
                        "rewrites": res.get("rewrite_count", 0),
                        "hallucination": res.get("hallucination_check", ""),
                    }
                    system["metrics"].record_interaction(
                        query=q,
                        result=res,
                        latency_s=time.perf_counter() - t0,
                        user_id=user_id,
                    )
            except Exception as e:
                answer = f"[ERROR] {e}"
                details = {}

            results.append({
                "query": q,
                "reference": ref,
                "answer": answer,
                "latency_s": round(time.perf_counter() - t0, 2),
                **details,
            })
            progress.progress((i + 1) / len(dataset), text=f"评测中 {i+1}/{len(dataset)}")

        st.session_state["batch_results"] = results
        st.success(f"完成 {len(results)} 条")

    if "batch_results" in st.session_state:
        df = pd.DataFrame(st.session_state["batch_results"])
        st.dataframe(df, use_container_width=True, height=400)
        st.download_button(
            "下载结果 (JSONL)",
            data="\n".join(json.dumps(r, ensure_ascii=False) for r in st.session_state["batch_results"]),
            file_name=f"eval_{user_id}.jsonl",
            mime="application/json",
        )


# ====================================================================
# 指标看板 Tab
# ====================================================================
def render_metrics_tab(system, user_id: str):
    st.subheader("指标看板")

    scope = st.radio(
        "范围", ["当前用户", "全部用户"], horizontal=True, key="metric_scope"
    )
    target_user = user_id if scope == "当前用户" else None

    system["metrics"].flush()
    report = system["metrics"].compute_daily_report(user_id=target_user)

    if "error" in report and "total_queries" not in report:
        st.info("暂无数据。先到对话 tab 聊几轮、打几个分试试。")
        return

    # 交互指标
    if report.get("total_queries"):
        st.markdown("#### 交互指标")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("查询总数", report["total_queries"])
        c2.metric("平均延迟 (s)", f"{report.get('avg_latency_s', 0):.2f}")
        c3.metric("重写率", f"{report.get('rewrite_rate', 0)*100:.1f}%")
        c4.metric("幻觉率", f"{report.get('hallucination_fail_rate', 0)*100:.1f}%")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("接纳率", f"{report.get('acceptance_rate', 0)*100:.1f}%")
        c6.metric("反馈覆盖率", f"{report.get('feedback_coverage', 0)*100:.1f}%")
        c7.metric("Web 回退率", f"{report.get('web_search_fallback_rate', 0)*100:.1f}%")
        c8.metric("平均召回文档数", f"{report.get('avg_docs_per_query', 0):.1f}")

        qtd = report.get("query_type_distribution", {})
        if qtd:
            st.markdown("**查询类型分布**")
            st.bar_chart(pd.DataFrame({"count": qtd}))

    # 评分指标
    if report.get("ratings"):
        st.markdown("#### 评分指标")
        r = report["ratings"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("评分总数", r["total"])
        c2.metric("准确性", f"{r['avg_accuracy']:.2f}⭐")
        c3.metric("相关性", f"{r['avg_relevance']:.2f}⭐")
        c4.metric("有用性", f"{r['avg_helpfulness']:.2f}⭐")
        st.metric("综合均分", f"{r['avg_overall']:.2f} / 5")

    # 原始事件
    with st.expander("最近事件 (最多 50 条)"):
        events = system["metrics"]._load_events(None)
        if target_user:
            events = [e for e in events if e.get("user_id") == target_user]
        events = events[-50:][::-1]
        if events:
            st.dataframe(pd.DataFrame(events), use_container_width=True, height=300)
        else:
            st.caption("无事件")


# ====================================================================
# 主入口
# ====================================================================
def main():
    st.set_page_config(
        page_title="Cognitive RAG Agent",
        page_icon="🧠",
        layout="wide",
    )

    st.title("🧠 Cognitive RAG Agent")
    st.caption("基于认知记忆架构 + 多路召回 + GraphRAG + 多用户隔离的智能问答系统")

    try:
        system = init_system()
    except Exception as e:
        st.error(f"系统初始化失败: {e}")
        st.info("请检查: 1) .env 配置是否正确  2) Qdrant/Neo4j 是否启动")
        st.code("docker compose up qdrant neo4j -d", language="bash")
        return

    # ==================== 用户切换 (顶部) ====================
    if "current_user" not in st.session_state:
        st.session_state.current_user = "default"

    top_col1, top_col2 = st.columns([3, 1])
    with top_col1:
        user_id = st.text_input(
            "当前用户 ID (切换会看到不同的记忆和知识库)",
            value=st.session_state.current_user,
            key="user_input",
        )
        if user_id != st.session_state.current_user:
            st.session_state.current_user = user_id
    with top_col2:
        st.metric("当前用户", st.session_state.current_user)

    user_id = st.session_state.current_user or "default"

    # ==================== 侧边栏 ====================
    with st.sidebar:
        st.header("🤖 Agent 模式")
        agent_mode = st.radio(
            "选择交互模式",
            ["RAG 对话", "ReAct 工具调用", "任务规划"],
            index=0,
        )

        if agent_mode in ["ReAct 工具调用", "任务规划"]:
            with st.expander("🔧 可用工具"):
                for tool in system["tools"].list_tools():
                    st.markdown(f"**{tool.name}**: {tool.description}")

        st.divider()
        st.header("📄 文档管理")
        uploaded = st.file_uploader(
            "上传文档 (PDF/Word/Excel/PPT)",
            type=["pdf", "docx", "xlsx", "xls", "pptx", "html", "csv"],
            key="doc_upload",
        )
        if uploaded and st.button("开始解析入库"):
            with st.spinner(f"正在解析 {uploaded.name} → 用户 {user_id}..."):
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=os.path.splitext(uploaded.name)[1]
                ) as f:
                    f.write(uploaded.read())
                    tmp_path = f.name
                result = run_async(
                    system["pipeline"].ingest(tmp_path, user_id=user_id)
                )
                os.unlink(tmp_path)
            st.success("入库完成!")
            st.json(result)

        st.divider()
        st.header("🧹 记忆维护")
        if st.button("执行记忆维护"):
            with st.spinner("执行中..."):
                result = run_async(
                    system["reflection"].run_maintenance(user_id=user_id)
                )
            st.json(result)

        st.divider()
        st.header("📊 系统状态 (当前用户)")
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            flt = Filter(must=[FieldCondition(
                key="user_id", match=MatchValue(value=user_id)
            )])
            sem_count = system["qdrant"].count(
                "semantic_memory", count_filter=flt, exact=True
            ).count
            epi_count = system["qdrant"].count(
                "episodic_memory", count_filter=flt, exact=True
            ).count
            wm_count = len(system["memory"].working_memory.get(user_id, []))
            st.metric("语义记忆 (该用户)", f"{sem_count} chunks")
            st.metric("情景记忆 (该用户)", f"{epi_count} items")
            st.metric("工作记忆 (该用户)", f"{wm_count} items")
        except Exception:
            st.warning("数据库未就绪")

    # ==================== Tabs ====================
    tab_chat, tab_eval, tab_metrics = st.tabs(
        ["💬 对话", "🧪 批量评测", "📈 指标看板"]
    )

    with tab_chat:
        render_chat_tab(system, user_id, agent_mode)
    with tab_eval:
        render_batch_eval_tab(system, user_id)
    with tab_metrics:
        render_metrics_tab(system, user_id)


if __name__ == "__main__":
    main()
