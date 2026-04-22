"""
数据模型定义

三类核心数据结构:
  1. MemoryItem: 一条记忆 (在四层记忆系统中流转)
  2. ProcessedChunk: 一个文档切块 (文档处理管道的输出)
  3. AgentState: LangGraph 全局状态 (Agent 处理过程中所有信息的容器)
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional, TypedDict
import hashlib


@dataclass
class MemoryItem:
    """一条记忆"""
    content: str
    memory_type: str  # "perceptual" | "working" | "episodic" | "semantic"
    timestamp: datetime = field(default_factory=datetime.now)
    importance_score: float = 0.5
    access_count: int = 0
    metadata: Dict = field(default_factory=dict)
    # 用户隔离: 每条记忆归属于一个 user_id，"default" 用于单用户场景
    user_id: str = "default"

    @property
    def memory_id(self) -> str:
        raw = f"{self.content}{self.timestamp.isoformat()}"
        return hashlib.md5(raw.encode()).hexdigest()


@dataclass
class ProcessedChunk:
    """
    统一的文档切块输出

    metadata 说明:
      source_file    : 来源文件名
      page_numbers   : 来源页码列表
      header_path    : 章节层级路径 "第二章 > 财务 > 营收表"
      chunk_index    : 在同一 section 中的序号
      total_chunks   : 同 section 切块总数
      table_id       : 表格唯一标识 (仅 table)
      table_caption  : 表格标题 (仅 table)
      is_summary_of  : 关联的表格 ID (仅 table_summary)
      image_path     : 图片路径 (仅 image_description)
      has_entities   : 是否需要提取实体关系
    """
    content: str
    chunk_type: str  # "text" | "table" | "table_summary" | "image_description"
    metadata: Dict = field(default_factory=dict)


class AgentState(TypedDict, total=False):
    """
    LangGraph 全局状态 — Agent 处理过程中所有信息的容器

    LangGraph 中，每个节点函数的输入都是这个 State，
    输出是要更新的字段。LangGraph 会自动 merge。

    """
    # ---- 输入 ----
    query: str                 # 当前查询 (可能被重写过)
    original_query: str        # 原始查询 (始终保持不变，供参考)
    user_id: str               # 用户隔离标识 (默认 "default")

    # ---- 查询分析结果 ----
    query_analysis: dict       # LLM 分析的完整结果
    query_type: str            # 查询类型: simple | factual | relational | complex
    entities: List[str]        # 识别出的实体 (如 ["张三", "产品A"])

    # ---- 检索结果 ----
    retrieved_docs: List[dict] # 检索到的所有文档 (粗排结果)
    filtered_docs: List[dict]  # 过滤后的相关文档 (细筛结果)
    search_source: str         # 检索来源: "knowledge_base" | "web" | "task_planner+knowledge_base"

    # ---- 问题分解 (complex 类型用) ----
    sub_queries: List[str]     # 拆分出的子问题列表

    # ---- 生成与检测 ----
    generation: str            # LLM 生成的回答文本
    hallucination_check: str   # 幻觉检测结果: "pass" (可信) | "fail" (有幻觉)
    hallucination_detail: dict # NLI 检测的详细信息 (置信度、矛盾分等)

    # ---- 循环控制 ----
    rewrite_count: int         # 已重写次数 (每次重写+1)
    max_rewrites: int          # 最大重写次数 (默认3，超过就放弃)

    # ---- 记忆上下文 ----
    working_context: str       # 工作记忆上下文 (最近几轮对话)
    episodic_context: str      # 情景记忆上下文 (历史相似对话)
    memory_decision: str       # 记忆固化决策: "discard" | "episodic" | "semantic"

    # ---- 最终输出 ----
    final_answer: str          # 返回给用户的最终答案