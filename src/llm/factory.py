#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LLM 工厂 — 用一个函数创建任意 LLM
支持的后端:
  1. qwen_api: 通义千问 DashScope API (云端)
  2. qwen_local: 本地 Qwen 通过 vLLM/Ollama 部署
  3. openai: OpenAI API (GPT-4o 等)
  4. compatible: 任何 OpenAI 兼容 API (DeepSeek / GLM 等)
"""

from langchain_openai import ChatOpenAI


def create_llm(
    provider: str = "openai",
    model: str = None,
    api_key: str = None,
    base_url: str = None,
    temperature: float = 0,
):
    """
    统一 LLM 创建接口

    Args:
        provider: 后端类型
            - "openai": OpenAI API
            - "qwen_api": 通义千问 DashScope API
            - "qwen_local": 本地 Qwen (通过 vLLM/Ollama)
            - "compatible": 任何 OpenAI 兼容 API
        model: 模型名称
        api_key: API 密钥
        base_url: API 地址
        temperature: 温度参数

    Returns:
        ChatOpenAI 实例 (统一接口)
    """

    if provider == "qwen_api":
        return ChatOpenAI(
            model=model or "qwen-plus",
            openai_api_key=api_key,
            openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=temperature,
            max_retries=5,
            request_timeout=60,
        )

    elif provider == "qwen_local":
        # 本地 Ollama 的 OpenAI 兼容端点默认 num_ctx 较小 (1.5B/7B 通常是 2048),
        # 通过 extra_body.options 把 Ollama 原生参数透传进去,避免长 prompt 触发 502。
        return ChatOpenAI(
            model=model or "Qwen/Qwen2.5-7B-Instruct",
            openai_api_key=api_key or "EMPTY",
            openai_api_base=base_url or "http://localhost:8000/v1",
            temperature=temperature,
            max_retries=5,
            request_timeout=120,
        )

    elif provider == "openai":
        return ChatOpenAI(
            model=model or "gpt-4o-mini",
            openai_api_key=api_key,
            openai_api_base=base_url or "https://api.openai.com/v1",
            temperature=temperature,
            max_retries=5,
            request_timeout=60,
        )

    else:
        # 通用 OpenAI 兼容 (DeepSeek / Yi / GLM 等)
        return ChatOpenAI(
            model=model,
            openai_api_key=api_key,
            openai_api_base=base_url,
            temperature=temperature,
            max_retries=5,
            request_timeout=60,
        )


# if __name__ == "__main__":
    # import os
    # from dotenv import load_dotenv
    # load_dotenv()

    # # 打印看看实际读到的值
    # print("URL:", os.getenv("VLLM_URL"))
    # print("MODEL:", os.getenv("QWEN_MODEL"))

    # llm = create_llm(
    #     provider="qwen_local",
    #     model=os.getenv("QWEN_MODEL"),        # qwen2.5:1.5b
    #     base_url=os.getenv("VLLM_URL"),        # http://localhost:11434/v1
    # )

    # # 简单测试
    # print(llm.invoke("你好"))
    # from openai import OpenAI

    # client = OpenAI(
    #     base_url="http://localhost:11434/v1",
    #     api_key="EMPTY",
    # )

    # response = client.chat.completions.create(
    #     model="qwen2.5:1.5b",
    #     messages=[{"role": "user", "content": "你好"}],
    #     temperature=0,
    # )
    # print(response.choices[0].message.content)