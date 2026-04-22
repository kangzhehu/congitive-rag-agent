#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
内置工具集

Agent 可调用的工具:
  1. knowledge_search  — 知识库语义检索
  2. graph_query       — 知识图谱实体关系查询
  3. calculator        — 数学计算
  4. datetime_tool     — 日期时间查询
  5. web_search        — 外部搜索
  6. memory_query      — 查询历史对话记忆
  7. document_summary   — 生成文档摘要

"""

import math
from datetime import datetime, timedelta
from typing import Optional

from src.tools.tool_registry import ToolRegistry, Tool


def register_builtin_tools(
    registry: ToolRegistry,
    memory_manager=None,
    retriever=None,
    web_search_tool=None,
    graph_rag=None,
    llm=None,
):
    """注册所有内置工具"""

    # ---- 1. 知识库检索 ----
    if retriever:
        @registry.register(
            "knowledge_search",
            "从知识库中检索相关文档片段，支持语义检索",
            {"query": "检索查询关键词或问题"},
        )
        def knowledge_search(query: str) -> str:
            results = retriever.basic_retrieve(query, top_k=3)
            if not results:
                return "知识库中未找到相关内容"
            return "\n\n".join(
                f"[相关度:{r['score']:.2f}] {r['content'][:300]}"
                for r in results
            )

    # ---- 2. 知识图谱查询 ----
    if memory_manager:
        @registry.register(
            "graph_query",
            "查询知识图谱中的实体关系 (例: 某公司的CEO是谁)",
            {"entity": "要查询的实体名称"},
        )
        def graph_query(entity: str) -> str:
            results = memory_manager.search_graph(entity, depth=2)
            if not results:
                return f"图谱中未找到与'{entity}'相关的关系"
            lines = []
            for r in results[:10]:
                relations = r.get("relations", [])
                rel_str = " -> ".join(relations) if isinstance(relations, list) else str(relations)
                lines.append(f"{r.get('head', '')} --[{rel_str}]--> {r.get('tail', '')}")
            return "\n".join(lines)

    # ---- 3. 计算器 ----
    @registry.register(
        "calculator",
        "执行数学计算 (加减乘除、幂运算、三角函数等)",
        {"expression": "数学表达式，如 '2**10' 或 'math.sqrt(144)'"},
    )
    def calculator(expression: str) -> str:
        # 安全计算: 只允许数学相关的函数
        allowed_names = {
            "abs": abs, "round": round, "min": min, "max": max,
            "sum": sum, "len": len, "int": int, "float": float,
            "math": math,
        }
        try:
            result = eval(expression, {"__builtins__": {}}, allowed_names)
            return str(result)
        except Exception as e:
            return f"计算错误: {e}"

    # ---- 4. 日期时间 ----
    @registry.register(
        "datetime_tool",
        "获取当前日期时间，或计算日期差",
        {"action": "'now' 获取当前时间, 'diff' 计算两个日期的差, 'add' 日期加减天数"},
    )
    def datetime_tool(action: str, date1: str = "", date2: str = "", days: int = 0) -> str:
        if action == "now":
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S (星期%w)")
        elif action == "diff" and date1 and date2:
            try:
                d1 = datetime.strptime(date1, "%Y-%m-%d")
                d2 = datetime.strptime(date2, "%Y-%m-%d")
                diff = abs((d2 - d1).days)
                return f"{date1} 和 {date2} 相差 {diff} 天"
            except ValueError:
                return "日期格式错误，请使用 YYYY-MM-DD"
        elif action == "add" and date1:
            try:
                d = datetime.strptime(date1, "%Y-%m-%d")
                result = d + timedelta(days=days)
                return result.strftime("%Y-%m-%d")
            except ValueError:
                return "日期格式错误"
        return "用法: action='now'|'diff'|'add'"

    # ---- 5. 外部搜索 ----
    if web_search_tool:
        @registry.register(
            "web_search",
            "搜索互联网获取最新信息 (新闻、实时数据等)",
            {"query": "搜索关键词"},
        )
        async def web_search(query: str) -> str:
            results = await web_search_tool.search(query, max_results=3)
            if not results:
                return "未找到搜索结果"
            return "\n\n".join(
                f"[{r.get('title', '')}] {r['content'][:200]}"
                for r in results
            )

    # ---- 6. 历史记忆查询 ----
    if memory_manager:
        @registry.register(
            "memory_query",
            "查询历史对话记忆 (用户之前说过什么、之前讨论过的内容)",
            {"query": "要查询的历史对话内容"},
        )
        def memory_query(query: str) -> str:
            results = memory_manager.recall_episodic(query, top_k=3)
            if not results:
                return "没有找到相关的历史对话记忆"
            return "\n\n".join(
                f"[相关度:{r['score']:.2f}] {r['content'][:200]}"
                for r in results
            )

    # ---- 7. 文档摘要 ----
    if llm:
        async def _document_summary(query: str) -> str:
            """基于检索结果生成摘要"""
            if not retriever:
                return "知识库未就绪"
            docs = retriever.basic_retrieve(query, top_k=5)
            if not docs:
                return "未找到相关文档"
            content = "\n\n".join(d["content"][:500] for d in docs)
            prompt = (
                f"基于以下文档内容，生成一段结构化摘要。\n\n"
                f"文档:\n{content}\n\n"
                f"主题: {query}\n\n"
                "请生成包含要点列表的摘要:"
            )
            result = await llm.ainvoke(prompt)
            return result.content

        registry.add_tool(Tool(
            name="document_summary",
            description="对知识库中某个主题的文档生成结构化摘要",
            parameters={"query": "要摘要的主题"},
            func=_document_summary,
            is_async=True,
        ))

    return registry
