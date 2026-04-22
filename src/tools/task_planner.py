#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
任务规划器 — 让 Agent 能处理复杂多步骤任务
"""

import json
from typing import List, Dict, Optional
from dataclasses import dataclass, field


@dataclass
class TaskStep:
    """任务步骤"""
    step_id: int
    description: str
    status: str = "pending"  # pending | running | completed | failed
    result: str = ""
    tool_used: str = ""


@dataclass
class TaskPlan:
    """任务计划"""
    goal: str
    steps: List[TaskStep] = field(default_factory=list)
    final_answer: str = ""
    status: str = "planning"  # planning | executing | completed | failed


class TaskPlanner:
    """
    任务规划与执行器

    流程:
      1. 用户输入复杂任务
      2. LLM 生成执行计划 (多个步骤)
      3. 逐步执行，每步可能调用 ReAct 引擎
      4. 综合所有步骤结果，生成最终答案
    """

    def __init__(self, llm, react_engine=None):
        self.llm = llm
        self.react = react_engine

    async def plan_and_execute(
        self,
        task: str,
        context: str = "",
    ) -> TaskPlan:
        """
        规划并执行任务

        Args:
            task: 用户的复杂任务描述
            context: 上下文信息 (对话历史、记忆等)

        Returns:
            TaskPlan: 包含所有步骤和最终答案
        """
        plan = TaskPlan(goal=task)

        # Step 1: 生成计划
        plan.steps = await self._generate_plan(task, context)
        plan.status = "executing"

        # Step 2: 逐步执行
        step_results = []
        for step in plan.steps:
            step.status = "running"

            # 构建步骤上下文 (包含之前步骤的结果)
            step_context = self._build_step_context(context, step_results)

            # 执行步骤
            if self.react:
                result = await self.react.run(
                    query=step.description,
                    context=step_context,
                )
                step.result = result["answer"]
                step.tool_used = ", ".join(
                    s.get("action", "").split("(")[0]
                    for s in result.get("steps", [])
                ) or "direct"
            else:
                # 无 ReAct 引擎时直接用 LLM
                prompt = (
                    f"请完成以下步骤:\n\n"
                    f"总任务: {task}\n"
                    f"当前步骤: {step.description}\n\n"
                    + (f"已有信息:\n{step_context}\n\n" if step_context else "")
                    + "请完成这一步并返回结果:"
                )
                llm_result = await self.llm.ainvoke(prompt)
                step.result = llm_result.content

            step.status = "completed"
            step_results.append({
                "step": step.description,
                "result": step.result,
            })

        # Step 3: 综合结果
        plan.final_answer = await self._synthesize(task, step_results)
        plan.status = "completed"

        return plan

    async def _generate_plan(self, task: str, context: str) -> List[TaskStep]:
        """LLM 生成执行计划"""
        prompt = (
            "将以下复杂任务拆解为 2-5 个可执行的步骤。\n"
            "每个步骤应该是具体的、可独立执行的动作。\n\n"
            f"任务: {task}\n"
            + (f"\n背景信息: {context}\n" if context else "")
            + '\n返回JSON列表: ["步骤1描述", "步骤2描述", ...]'
        )

        try:
            result = await self.llm.ainvoke(prompt)
            steps = json.loads(result.content)
            return [
                TaskStep(step_id=i, description=desc)
                for i, desc in enumerate(steps)
            ]
        except (json.JSONDecodeError, Exception):
            # fallback: 单步执行
            return [TaskStep(step_id=0, description=task)]

    async def _synthesize(self, task: str, step_results: List[Dict]) -> str:
        """综合所有步骤结果生成最终答案"""
        results_text = "\n\n".join(
            f"步骤 {i+1}: {r['step']}\n结果: {r['result']}"
            for i, r in enumerate(step_results)
        )

        prompt = (
            f"基于以下多个步骤的执行结果，回答用户的原始任务。\n\n"
            f"原始任务: {task}\n\n"
            f"各步骤结果:\n{results_text}\n\n"
            "请综合以上信息，给出完整、结构化的最终回答:"
        )

        result = await self.llm.ainvoke(prompt)
        return result.content

    def _build_step_context(self, base_context: str, step_results: List[Dict]) -> str:
        """构建当前步骤的上下文"""
        parts = []
        if base_context:
            parts.append(base_context)
        if step_results:
            parts.append(
                "之前步骤的结果:\n" + "\n".join(
                    f"- {r['step']}: {r['result'][:200]}"
                    for r in step_results
                )
            )
        return "\n\n".join(parts)
