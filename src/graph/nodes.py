
"""
LangGraph 节点函数 

节点列表:
  1. query_analysis       — 分析用户查询意图和类型
  2. semantic_retrieve    — 语义向量检索 (适合事实性问题)
  3. hybrid_retrieve      — 混合检索：向量+图谱 (适合实体关系问题)
  4. decompose_query      — 问题分解 (适合复杂多步问题)
  5. document_grading     — 对检索到的文档做相关性评分
  6. query_rewrite        — 检索失败时重写查询
  7. web_search_fallback  — 重写也失败时回退到 Web 搜索
  8. generate             — 基于检索结果生成回答
  9. hallucination_check  — 检测回答是否存在幻觉 (编造信息)
  10. direct_answer       — 简单闲聊直接回答 (不需要检索)
  11. memory_consolidation — 决定本次对话是否值得记住
"""

import json
from typing import List, Dict, Optional

from src.models import AgentState, MemoryItem
from src.memory.manager import CognitiveMemoryManager
from src.retrieval.retriever import AdvancedRetriever
from src.retrieval.hallucination import NLIHallucinationDetector, ClaimLevelDetector
from src.tools.web_search import WebSearchTool
from src.tools.tool_registry import ReActEngine
from src.tools.task_planner import TaskPlanner
from src.graph.graph_rag import GraphRAGEngine
from config import settings


class AgentNodes:
    """
    所有 LangGraph 节点的集合

    这个类把所有节点函数组织在一起，每个节点函数:
      - 输入: AgentState (一个字典，包含当前处理状态的所有信息)
      - 输出: dict (要更新到 AgentState 中的字段)
      - LangGraph 会自动把输出 merge 到全局状态中

    节点之间的跳转由 builder.py 中定义的边和条件路由决定。
    """

    def __init__(
        self,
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
        初始化所有节点依赖的组件

        参数:
            llm: 大语言模型实例 (用于推理、生成回答)
            memory_manager: 四层认知记忆管理器 (管理所有记忆读写)
            retriever: 高级检索器 (多路召回+精排)
            web_search: Web 搜索工具 (可选，检索失败时回退)
            graph_rag: GraphRAG 引擎 (可选，社区发现+摘要检索)
            nli_detector: NLI 幻觉检测器 (可选，比 LLM 自判更可靠)
            react_engine: ReAct 工具调用引擎 (可选，让 Agent 能调用工具)
            task_planner: 任务规划器 (可选，处理复杂多步任务)
        """
        self.llm = llm
        self.memory = memory_manager
        self.retriever = retriever
        self.web_search = web_search
        self.graph_rag = graph_rag
        self.nli_detector = nli_detector
        self.react_engine = react_engine
        self.task_planner = task_planner


    # 节点 1: 查询分析
    # 作用: Agent 接收到用户输入后的第一步——理解用户在问什么
    # 输入: state["query"] — 用户的原始查询
    # 输出: query_type (问题类型)、entities (提到的实体)、记忆上下文等
    async def query_analysis(self, state: AgentState) -> dict:
        query = state["query"]
        user_id = state.get("user_id", "default")

        # 第一步: 感知层 → 工作记忆 (按用户隔离)
        self.memory.perceive(query, user_id=user_id)

        # 第二步: 读取记忆上下文 (只读该用户的)
        working_ctx = self.memory.get_working_context(user_id=user_id)
        episodic_results = self.memory.recall_episodic(query, user_id=user_id)
        episodic_ctx = "\n".join(r["content"] for r in episodic_results) if episodic_results else ""

        # 第三步: 让 LLM 分析查询类型
        # 输入: 用户查询 + 上下文
        # 输出: JSON 包含 type(类型)、entities(实体)、needs_hyde(是否需要假设文档增强)
        prompt = (
            f"分析用户查询，返回JSON:\n\n"
            f"当前对话上下文: {working_ctx}\n"
            f"历史相关对话: {episodic_ctx}\n\n"
            f"用户查询: {query}\n\n"
            "返回格式:\n"
            '{"type":"simple|factual|relational|complex",'
            '"complexity":"low|medium|high",'
            '"entities":["实体1"],'
            '"needs_hyde":true/false,'
            '"reasoning":"理由"}\n\n'
            "判断标准:\n"
            "- simple: 闲聊/打招呼\n"
            "- factual: 事实性问题\n"
            "- relational: 实体关系问题\n"
            "- complex: 多步推理/对比分析/总结性问题\n"
            "- needs_hyde: 口语化/模糊时为true\n\nJSON:"
        )

        # 默认兜底值：LLM 调用失败或返回格式异常时使用
        analysis = {
            "type": "factual",
            "complexity": "medium",
            "entities": [],
            "needs_hyde": False,
        }
        llm_error: Optional[str] = None
        try:
            result = await self.llm.ainvoke(prompt)
            try:
                analysis = json.loads(result.content)
            except json.JSONDecodeError:
                pass
        except Exception as e:
            # LLM 上游异常（502/超时/连接失败等）直接降级，保证 graph 不崩
            llm_error = f"{type(e).__name__}: {e}"
            print(f"[query_analysis] LLM 调用失败，降级为默认分析: {llm_error}")

        # 返回分析结果，会被 merge 到 AgentState 中
        return {
            "query_analysis": analysis,           # 完整的分析结果
            "query_type": analysis["type"],       # 查询类型，决定路由走向
            "entities": analysis.get("entities", []),  # 识别出的实体，供图谱检索使用
            "original_query": query,              # 保存原始查询 (重写时需要参考)
            "working_context": working_ctx,       # 工作记忆上下文
            "episodic_context": episodic_ctx,     # 情景记忆上下文
            "rewrite_count": 0,                   # 重写计数器初始化
            "max_rewrites": settings.MAX_REWRITES, # 最大重写次数 (默认3)
        }

    @staticmethod
    def route_by_query_type(state: AgentState) -> str:
        """
        四路分流路由
            simple     → direct_answer     (闲聊直接回答)
          relational → hybrid_retrieve   (实体关系问题，需要图谱辅助)
          complex    → decompose_query   (复杂问题，需要拆分子问题)
          factual    → semantic_retrieve  (事实性问题，语义检索即可)

        输入: state["query_type"] — 由 query_analysis 节点产出的查询类型
        输出: 下一个节点的名称 (字符串)
          
        """
        qt = state.get("query_type", "factual")
        if qt == "simple":
            return "direct_answer"
        if qt == "relational" and state.get("entities"):
            return "hybrid_retrieve"
        if qt == "complex":
            return "decompose_query"
        return "semantic_retrieve"

    async def semantic_retrieve(self, state: AgentState) -> dict:
        """语义检索节点 (按用户隔离)"""
        analysis = state.get("query_analysis", {})
        query = state["query"]
        user_id = state.get("user_id", "default")

        docs = await self.retriever.hybrid_retrieve_with_rerank(
            query=query,
            use_hyde=analysis.get("needs_hyde", False),
            user_id=user_id,
        )

        return {"retrieved_docs": docs, "search_source": "knowledge_base"}


    async def hybrid_retrieve(self, state: AgentState) -> dict:
        """
        混合检索节点 — 向量 + 图谱 + GraphRAG 
        """
        entities = state.get("entities", [])
        query = state["query"]
        user_id = state.get("user_id", "default")

        docs = await self.retriever.hybrid_retrieve_with_rerank(
            query=query,
            entities=entities,
            user_id=user_id,
        )

        # GraphRAG Local Search: 附加实体邻域关系 + 所属社区摘要
        if self.graph_rag and entities:
            local_results = await self.graph_rag.local_search(entities)
            docs.extend(local_results)

        return {"retrieved_docs": docs, "search_source": "knowledge_base"}

    async def decompose_query(self, state: AgentState) -> dict:
        """
        问题分解节点 — 处理复杂多步问题
        """
        query = state["query"]
        user_id = state.get("user_id", "default")

        # ---- 模式1: Plan-and-Execute (有 TaskPlanner 时) ----
        if self.task_planner:
            context = ""
            if state.get("working_context"):
                context += state["working_context"]
            if state.get("episodic_context"):
                context += "\n" + state["episodic_context"]

            plan = await self.task_planner.plan_and_execute(task=query, context=context)

            # 将 TaskPlanner 的结果转为文档格式，供后续节点使用
            plan_docs = []
            for step in plan.steps:
                if step.result:
                    plan_docs.append({
                        "content": f"[步骤: {step.description}]\n{step.result}",
                        "score": 1.0,
                        "method": f"task_planner({step.tool_used})",
                        "metadata": {"step_id": step.step_id},
                    })

            # 同时进行知识库检索作为补充
            all_docs = plan_docs
            kb_docs = await self.retriever.hybrid_retrieve_with_rerank(
                query=query, user_id=user_id
            )
            all_docs.extend(kb_docs)

            if self.graph_rag:
                global_results = await self.graph_rag.global_search(query)
                all_docs.extend(global_results)

            return {
                "sub_queries": [s.description for s in plan.steps],
                "retrieved_docs": all_docs,
                "search_source": "task_planner+knowledge_base",
            }

        # ---- 模式2: 简单分解 (无 TaskPlanner 时的回退方案) ----
        # 让 LLM 把复杂问题拆成 2-4 个子问题，然后逐个检索
        prompt = (
            "将以下复杂问题分解为 2-4 个可独立回答的子问题。\n\n"
            f"问题: {query}\n\n"
            '返回JSON列表: ["子问题1","子问题2",...]'
        )
        result = await self.llm.ainvoke(prompt)
        try:
            sub_queries = json.loads(result.content)
        except json.JSONDecodeError:
            sub_queries = [query]

        all_docs: List[dict] = []
        for sq in sub_queries:
            docs = await self.retriever.hybrid_retrieve_with_rerank(
                query=sq, user_id=user_id
            )
            for d in docs:
                d["sub_query"] = sq
            all_docs.extend(docs)

        if self.graph_rag:
            global_results = await self.graph_rag.global_search(query)
            all_docs.extend(global_results)

        return {
            "sub_queries": sub_queries,
            "retrieved_docs": all_docs,
            "search_source": "knowledge_base",
        }

 
    async def document_grading(self, state: AgentState) -> dict:
        """
        文档评分节点

        让 LLM 逐个判断每篇检索到的文档是否与用户查询相关。
        不相关的文档会被过滤掉，只保留相关文档供后续生成回答使用。

        如果过滤后没有相关文档，路由会决定:
          - 重写查询 (如果重写次数未用完)
          - 回退到 Web 搜索 (如果重写次数用完)
          - 直接生成 (都不行时)
        """
        docs = state.get("retrieved_docs", [])
        query = state.get("original_query", state["query"])

        if not docs:
            return {"filtered_docs": []}

        # 将文档内容拼接成文本，供 LLM 批量判断
        docs_text = "\n---\n".join(
            f"文档{i+1}: {d['content'][:300]}" for i, d in enumerate(docs[:10])
        )
        prompt = (
            f"判断以下每个文档是否与查询相关。\n\n"
            f"查询: {query}\n\n{docs_text}\n\n"
            '返回JSON列表: ["relevant","irrelevant",...]'
        )

        try:
            result = await self.llm.ainvoke(prompt)
            grades = json.loads(result.content)
        except json.JSONDecodeError:
            # 解析失败时，默认全部保留 (宁可多给不漏给)
            grades = ["relevant"] * len(docs)
        except Exception as e:
            # LLM 上游错误 (502/超时/限流等)：降级为全部保留，避免中断整条流程
            print(f"[document_grading] LLM 调用失败，降级保留所有文档: {e}")
            grades = ["relevant"] * len(docs)

        # 只保留被标记为 relevant 的文档
        filtered = [
            doc
            for doc, grade in zip(docs, grades)
            if "relevant" in grade.lower() and "irrelevant" not in grade.lower()
        ]

        return {"filtered_docs": filtered}

  
    @staticmethod
    def route_after_grading(state: AgentState) -> str:
        """
        文档评分后的路由决策

        三种情况:
          1. 有相关文档 → 直接去生成回答 (generate)
          2. 没有相关文档 + 还能重写 → 查询重写后重新检索 (query_rewrite)
          3. 没有相关文档 + 重写次数用完 → Web 搜索回退 (web_search_fallback)
        """
        if not state.get("filtered_docs"):
            rewrite_count = state.get("rewrite_count", 0)
            max_rewrites = state.get("max_rewrites", 3)
            if rewrite_count < max_rewrites:
                return "query_rewrite"
            # 重写次数用完，尝试 web search 作为最后手段
            if settings.ENABLE_WEB_SEARCH:
                return "web_search_fallback"
            return "generate"
        return "generate"

  
    async def query_rewrite(self, state: AgentState) -> dict:
        user_id = state.get("user_id", "default")
        irrelevant = [
            d for d in state.get("retrieved_docs", [])
            if d not in state.get("filtered_docs", [])
        ]

        rewritten = await self.retriever.rewrite_query(
            original_query=state.get("original_query", state["query"]),
            failed_docs=irrelevant,
        )

        new_docs = await self.retriever.hybrid_retrieve_with_rerank(
            query=rewritten, user_id=user_id,
        )

        return {
            "query": rewritten,
            "retrieved_docs": new_docs,
            "rewrite_count": state.get("rewrite_count", 0) + 1,
        }

    
    async def web_search_fallback(self, state: AgentState) -> dict:
        """
        当知识库检索失败时，回退到外部搜索

        触发条件: 文档评分全部不相关 + 重写次数用完
        """
        if not self.web_search:
            return {"filtered_docs": [], "search_source": "none"}

        query = state.get("original_query", state["query"])
        search_results = await self.web_search.search(query, max_results=3)

        return {
            "filtered_docs": search_results,
            "search_source": "web",
        }

   
    async def generate(self, state: AgentState) -> dict:
        """
        生成回答节点 
        Prompt 组成
          1. 对话历史 (working_context) — 让 LLM 知道上下文
          2. 历史相关记录 (episodic_context) — 让 LLM 参考过去类似对话
          3. 知识库文档 (filtered_docs) — 核心参考资料
          4. 用户问题 — 要回答的问题

        特殊情况:
          如果没有检索到文档且有 ReAct 引擎，会启动工具调用模式:
          让 Agent 自主决定调用计算器、搜索等工具来获取答案。
        """
      
        parts: List[str] = []

        if state.get("working_context"):
            parts.append(f"对话历史:\n{state['working_context'][:800]}")
        if state.get("episodic_context"):
            parts.append(f"历史相关记录:\n{state['episodic_context'][:600]}")
        if state.get("filtered_docs"):
            # 最多保留 5 篇文档,每篇截断到 600 字符
            top_docs = state["filtered_docs"][:5]
            docs_text = "\n\n".join(d["content"][:600] for d in top_docs)
            parts.append(f"知识库文档:\n{docs_text}")

        context = "\n\n---\n\n".join(parts) if parts else "无参考资料"

        # ---- 判断是否需要工具辅助 ----
        has_docs = bool(state.get("filtered_docs"))
        query = state.get("original_query", state["query"])

        # 如果没有检索到文档，且有 ReAct 引擎 → 启动工具调用模式
        # Agent 会自主推理需要调用什么工具 (计算器、搜索等)
        if self.react_engine and not has_docs:
            react_result = await self.react_engine.run(
                query=query,
                context=context,
            )
            return {"generation": react_result["answer"]}

        # ---- 常规模式: 基于检索文档生成回答 ----
        prompt = (
            f"基于以下信息回答用户问题，不要编造。\n\n"
            f"{context}\n\n"
            f"用户问题: {query}\n\n回答:"
        )

        try:
            result = await self.llm.ainvoke(prompt)
            return {"generation": result.content}
        except Exception as e:
            # LLM 上游错误 (如 Ollama 502 / 超时 / 上下文溢出)
            print(f"[generate] LLM 调用失败: {e}")
            fallback = (
                "抱歉,本地模型服务暂时不可用(可能是上下文过长或 Ollama 内部错误)。\n"
                "建议:\n"
                "1. 换用更大的模型 (如 qwen2.5:7b)\n"
                "2. 或在 Ollama 启动时设置更大的 num_ctx\n"
                "3. 稍后重试"
            )
            return {"generation": fallback}

    async def hallucination_check(self, state: AgentState) -> dict:
        """
        幻觉检测节点
        """
        # 没有参考文档时，无法判断幻觉，直接放行
        if not state.get("filtered_docs"):
            return {"hallucination_check": "pass", "hallucination_detail": {}}

        evidences = [d["content"] for d in state["filtered_docs"]]
        generation = state.get("generation", "")

        # 方式1: NLI-based 检测 (优先使用)
        if self.nli_detector and settings.ENABLE_NLI_CHECK:
            nli_result = self.nli_detector.check_answer(
                answer=generation,
                evidences=evidences,
                threshold=settings.NLI_THRESHOLD,  # 阈值: entailment_score < 0.5 视为幻觉
            )
            check = "fail" if nli_result["is_hallucinated"] else "pass"
            return {
                "hallucination_check": check,
                "hallucination_detail": nli_result,
            }

        # 方式2: LLM 自判 (NLI 不可用时的回退)
        evidence = "\n".join(d["content"][:300] for d in state["filtered_docs"])
        prompt = (
            f"判断回答是否基于参考文档，没有编造。\n\n"
            f"参考文档:\n{evidence}\n\n"
            f"回答:\n{generation}\n\n"
            "只返回 pass 或 fail:"
        )
        result = await self.llm.ainvoke(prompt)
        check = "pass" if "pass" in result.content.strip().lower() else "fail"
        return {"hallucination_check": check, "hallucination_detail": {}}

    @staticmethod
    def route_after_hallucination(state: AgentState) -> str:
        """
        幻觉检测后路由:
          - pass → 记忆固化 (流程结束)
          - fail + 还能重试 → 重新生成回答
          - fail + 重试用完 → 只能带着幻觉继续 (总不能一直循环)
        """
        if state.get("hallucination_check") == "pass":
            return "memory_consolidation"
        if state.get("rewrite_count", 0) < state.get("max_rewrites", 3):
            return "generate"
        return "memory_consolidation"

   
    async def direct_answer(self, state: AgentState) -> dict:
        ctx = ""
        if state.get("working_context"):
            ctx += f"对话上下文: {state['working_context']}\n"
        if state.get("episodic_context"):
            ctx += f"历史记录: {state['episodic_context']}\n"

        prompt = f"{ctx}\n用户: {state['query']}\n助手:"
        result = await self.llm.ainvoke(prompt)

        return {
            "generation": result.content,
            "filtered_docs": [],
            "hallucination_check": "pass",
        }

    
    async def memory_consolidation(self, state: AgentState) -> dict:
        """记忆固化 (按 user_id 归属)"""
        decision = self.memory.consolidate_interaction(
            query=state.get("original_query", state["query"]),
            answer=state.get("generation", ""),
            llm=self.llm,
            user_id=state.get("user_id", "default"),
        )
        return {
            "memory_decision": decision,
            "final_answer": state.get("generation", ""),
        }
