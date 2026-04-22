"""
构建 LangGraph 状态图 

改进:
  - 新增 web_search_fallback 节点
  - 评分后路由新增 web search 分支
  - 节点注入新组件 (web_search, graph_rag, nli_detector)

状态图结构:
  START → query_analysis → [路由] →
    simple       → direct_answer ─────────────────────────→ memory_consolidation → END
    factual      → semantic_retrieve → document_grading →
    relational   → hybrid_retrieve  → document_grading →
    complex      → decompose_query  → document_grading →
                                        ↓
                              [相关] → generate → hallucination_check →
                              [不相关 + 可重写] → query_rewrite → document_grading (循环)
                              [不相关 + 重写用完] → web_search_fallback → generate
                                                          ↓
                                                   [pass] → memory_consolidation → END
                                                   [fail] → generate (循环)
"""

from typing import Optional

from langgraph.graph import StateGraph, END

from src.models import AgentState
from src.graph.nodes import AgentNodes
from src.memory.manager import CognitiveMemoryManager
from src.retrieval.retriever import AdvancedRetriever
from src.retrieval.hallucination import NLIHallucinationDetector
from src.tools.web_search import WebSearchTool
from src.graph.graph_rag import GraphRAGEngine
from src.tools.tool_registry import ReActEngine
from src.tools.task_planner import TaskPlanner


def build_graph(
    llm,
    memory_manager: CognitiveMemoryManager,
    retriever: AdvancedRetriever,
    web_search: Optional[WebSearchTool] = None,
    graph_rag: Optional[GraphRAGEngine] = None,
    nli_detector: Optional[NLIHallucinationDetector] = None,
    react_engine: Optional[ReActEngine] = None,
    task_planner: Optional[TaskPlanner] = None,
):
    """
    构建并编译 LangGraph 状态图

    这个函数把所有节点 (nodes.py 中定义的) 和它们之间的跳转关系
    组装成一个完整的状态机。编译后返回一个可执行的 graph 对象，
    调用 graph.ainvoke(state) 即可执行整个 Agent 流程。

    状态图结构 (简化版):
      START → 查询分析 → [四路分流] → 检索 → 评分 → 生成 → 幻觉检测 → 记忆固化 → END

    参数: 各种组件实例，会被注入到 AgentNodes 中供节点函数使用
    返回: 编译后的 LangGraph (可直接 ainvoke)
    """

    # 创建节点集合，注入所有依赖组件
    nodes = AgentNodes(
        llm=llm,
        memory_manager=memory_manager,
        retriever=retriever,
        web_search=web_search,
        graph_rag=graph_rag,
        nli_detector=nli_detector,
        react_engine=react_engine,
        task_planner=task_planner,
    )

    # 创建 LangGraph 状态图 (以 AgentState 字典作为全局状态)
    workflow = StateGraph(AgentState)

    # ---- 添加节点: 每个节点对应 Agent 处理流程中的一个步骤 ----
    workflow.add_node("query_analysis", nodes.query_analysis)
    workflow.add_node("direct_answer", nodes.direct_answer)
    workflow.add_node("semantic_retrieve", nodes.semantic_retrieve)
    workflow.add_node("hybrid_retrieve", nodes.hybrid_retrieve)
    workflow.add_node("decompose_query", nodes.decompose_query)
    workflow.add_node("document_grading", nodes.document_grading)
    workflow.add_node("query_rewrite", nodes.query_rewrite)
    workflow.add_node("web_search_fallback", nodes.web_search_fallback)
    workflow.add_node("generate", nodes.generate)
    workflow.add_node("hallucination_check", nodes.hallucination_check)
    workflow.add_node("memory_consolidation", nodes.memory_consolidation)

    # ---- 入口: 所有查询都从 query_analysis 开始 ----
    workflow.set_entry_point("query_analysis")

    # ---- 查询分析 → 四路分流 (条件路由) ----
    # 根据 query_type 的值选择不同的下游节点
    workflow.add_conditional_edges(
        "query_analysis",
        nodes.route_by_query_type,
        {
            "direct_answer": "direct_answer",
            "semantic_retrieve": "semantic_retrieve",
            "hybrid_retrieve": "hybrid_retrieve",
            "decompose_query": "decompose_query",
        },
    )

    # ---- 三种检索 → 文档评分 ----
    workflow.add_edge("semantic_retrieve", "document_grading")
    workflow.add_edge("hybrid_retrieve", "document_grading")
    workflow.add_edge("decompose_query", "document_grading")

    # ---- 评分后路由 (新增 web_search_fallback 分支) ----
    workflow.add_conditional_edges(
        "document_grading",
        nodes.route_after_grading,
        {
            "generate": "generate",
            "query_rewrite": "query_rewrite",
            "web_search_fallback": "web_search_fallback",
        },
    )

    # ---- 重写 → 回到评分 (循环) ----
    workflow.add_edge("query_rewrite", "document_grading")

    # ---- Web Search → 生成 ----
    workflow.add_edge("web_search_fallback", "generate")

    # ---- 生成 → 幻觉检测 ----
    workflow.add_edge("generate", "hallucination_check")

    # ---- 幻觉检测后路由 ----
    workflow.add_conditional_edges(
        "hallucination_check",
        nodes.route_after_hallucination,
        {
            "memory_consolidation": "memory_consolidation",
            "generate": "generate",
        },
    )

    # ---- 直接回答 → 记忆固化 ----
    workflow.add_edge("direct_answer", "memory_consolidation")

    # ---- 记忆固化 → 结束 ----
    workflow.add_edge("memory_consolidation", END)

    return workflow.compile()
