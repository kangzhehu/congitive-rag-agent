#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
工具注册中心 + ReAct 执行引擎

"""

import json
import inspect
from typing import List, Dict, Callable, Any, Optional
from dataclasses import dataclass, field


@dataclass
class Tool:
    """工具定义"""
    name: str
    description: str
    parameters: Dict[str, str]  # {参数名: 描述}
    func: Callable
    is_async: bool = False

    def to_prompt_str(self) -> str:
        """生成供 LLM 理解的工具描述"""
        params = ", ".join(f"{k}: {v}" for k, v in self.parameters.items())
        return f"- {self.name}({params}): {self.description}"


class ToolRegistry:
    """
    工具注册中心

    用法:
        registry = ToolRegistry()

        @registry.register("calculator", "数学计算", {"expression": "数学表达式"})
        def calculator(expression: str) -> str:
            return str(eval(expression))
    """

    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, name: str, description: str, parameters: Dict[str, str]):
        """装饰器: 注册工具"""
        def decorator(func: Callable):
            self._tools[name] = Tool(
                name=name,
                description=description,
                parameters=parameters,
                func=func,
                is_async=inspect.iscoroutinefunction(func),
            )
            return func
        return decorator

    def add_tool(self, tool: Tool):
        """直接添加工具"""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list_tools(self) -> List[Tool]:
        return list(self._tools.values())

    def tools_prompt(self) -> str:
        """生成所有工具的描述 (供 LLM 使用)"""
        lines = [t.to_prompt_str() for t in self._tools.values()]
        return "\n".join(lines)


class ReActEngine:
    """
    ReAct 执行引擎 — 让 Agent 能"思考+行动"

    这是让 LLM 从"只会回答问题"升级为"能调用工具完成任务"的关键。

    ReAct 循环 (每一轮):
      1. Thought (思考): LLM 分析当前情况，决定下一步做什么
      2. Action (行动):  调用某个工具 (如计算器、搜索)
      3. Observation (观察): 获取工具执行结果
      4. 回到步骤1，直到 LLM 给出 Final Answer

    举例:
      用户: "2的10次方是多少？"
      → Thought: 需要计算 2^10，我应该用计算器
      → Action: calculator(expression="2**10")
      → Observation: 1024
      → Final Answer: 2的10次方是1024

    安全措施: 最多执行 max_steps 步，防止无限循环。

    参考: Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models", 2023
    """

    def __init__(self, llm, tool_registry: ToolRegistry, max_steps: int = 5):
        self.llm = llm
        self.registry = tool_registry
        self.max_steps = max_steps

    async def run(self, query: str, context: str = "") -> Dict:
        """
        执行 ReAct 循环

        Returns:
            {
                "answer": str,
                "steps": [{"thought": str, "action": str, "observation": str}],
                "tool_calls": int,
            }
        """
        tools_desc = self.registry.tools_prompt()
        steps = []
        scratchpad = ""

        for step_i in range(self.max_steps):
            prompt = self._build_prompt(query, context, tools_desc, scratchpad)
            result = await self.llm.ainvoke(prompt)
            response = result.content.strip()

            # 解析 LLM 输出
            parsed = self._parse_response(response)

            if parsed.get("type") == "final_answer":
                return {
                    "answer": parsed["content"],
                    "steps": steps,
                    "tool_calls": len(steps),
                }

            if parsed.get("type") == "action":
                tool_name = parsed["tool"]
                tool_args = parsed["args"]

                # 执行工具
                observation = await self._execute_tool(tool_name, tool_args)

                step = {
                    "thought": parsed.get("thought", ""),
                    "action": f"{tool_name}({json.dumps(tool_args, ensure_ascii=False)})",
                    "observation": observation,
                }
                steps.append(step)

                # 更新 scratchpad
                scratchpad += (
                    f"\nThought: {step['thought']}\n"
                    f"Action: {step['action']}\n"
                    f"Observation: {observation}\n"
                )
            else:
                # 无法解析，当作最终回答
                return {
                    "answer": response,
                    "steps": steps,
                    "tool_calls": len(steps),
                }

        # 超过最大步数
        return {
            "answer": "抱歉，经过多步推理仍无法得到满意答案。",
            "steps": steps,
            "tool_calls": len(steps),
        }

    def _build_prompt(
        self, query: str, context: str, tools_desc: str, scratchpad: str
    ) -> str:
        """
        构建 ReAct 的 Prompt

        Prompt 结构:
          1. 格式说明: 告诉 LLM 如何输出 (Thought/Action 或 Final Answer)
          2. 可用工具列表: 让 LLM 知道能调用什么工具
          3. 参考信息: 之前检索到的上下文
          4. 之前的推理过程 (scratchpad): 历史 Thought/Action/Observation
          5. 用户问题
        """
        return (
            "你是一个能使用工具的智能助手。请按照以下格式回答:\n\n"
            "如果需要使用工具:\n"
            "```\n"
            "Thought: 我需要...(分析推理)\n"
            'Action: {"tool":"工具名","args":{"参数名":"值"}}\n'
            "```\n\n"
            "如果可以直接回答:\n"
            "```\n"
            "Final Answer: 你的回答\n"
            "```\n\n"
            f"可用工具:\n{tools_desc}\n\n"
            + (f"参考信息:\n{context}\n\n" if context else "")
            + (f"之前的推理过程:\n{scratchpad}\n\n" if scratchpad else "")
            + f"用户问题: {query}\n"
        )

    def _parse_response(self, response: str) -> Dict:
        """解析 LLM 的 ReAct 输出"""
        # 检查是否是最终答案
        if "Final Answer:" in response:
            answer = response.split("Final Answer:")[-1].strip()
            return {"type": "final_answer", "content": answer}

        # 检查是否有 Action
        if "Action:" in response:
            thought = ""
            if "Thought:" in response:
                thought = response.split("Thought:")[-1].split("Action:")[0].strip()

            action_str = response.split("Action:")[-1].strip()
            # 提取 JSON
            try:
                # 尝试直接解析
                action = json.loads(action_str)
                return {
                    "type": "action",
                    "thought": thought,
                    "tool": action["tool"],
                    "args": action.get("args", {}),
                }
            except json.JSONDecodeError:
                # 尝试从中提取 JSON
                start = action_str.find("{")
                end = action_str.rfind("}") + 1
                if start >= 0 and end > start:
                    try:
                        action = json.loads(action_str[start:end])
                        return {
                            "type": "action",
                            "thought": thought,
                            "tool": action["tool"],
                            "args": action.get("args", {}),
                        }
                    except json.JSONDecodeError:
                        pass

        return {"type": "unknown", "content": response}

    async def _execute_tool(self, tool_name: str, args: Dict) -> str:
        """执行工具并返回结果"""
        tool = self.registry.get(tool_name)
        if not tool:
            return f"错误: 工具 '{tool_name}' 不存在"

        try:
            if tool.is_async:
                result = await tool.func(**args)
            else:
                result = tool.func(**args)
            return str(result)
        except Exception as e:
            return f"工具执行错误: {e}"
