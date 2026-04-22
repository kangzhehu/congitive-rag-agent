#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Web 搜索工具 — Agent 的"上网"能力
"""

import os
import httpx
from typing import List, Dict


class WebSearchTool:
    """外部搜索工具"""

    def __init__(
        self,
        api_key: str = None,
        provider: str = "tavily",
    ):
        self.api_key = api_key or os.getenv("SEARCH_API_KEY", "")
        self.provider = provider

    async def search(self, query: str, max_results: int = 5) -> List[Dict]:
        """统一搜索接口"""
        if not self.api_key:
            return []

        if self.provider == "tavily":
            return await self._tavily_search(query, max_results)
        elif self.provider == "serpapi":
            return await self._serpapi_search(query, max_results)
        return []

    async def _tavily_search(self, query: str, max_results: int) -> List[Dict]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": self.api_key,
                        "query": query,
                        "max_results": max_results,
                        "search_depth": "advanced",
                    },
                    timeout=15,
                )
                data = resp.json()
                return [
                    {
                        "content": r.get("content", ""),
                        "url": r.get("url", ""),
                        "title": r.get("title", ""),
                        "score": r.get("score", 0),
                        "method": "web_search",
                    }
                    for r in data.get("results", [])
                ]
        except Exception:
            return []

    async def _serpapi_search(self, query: str, max_results: int) -> List[Dict]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    "https://serpapi.com/search",
                    params={
                        "api_key": self.api_key,
                        "q": query,
                        "num": max_results,
                    },
                    timeout=15,
                )
                data = resp.json()
                return [
                    {
                        "content": r.get("snippet", ""),
                        "url": r.get("link", ""),
                        "title": r.get("title", ""),
                        "score": 1.0 - i * 0.1,
                        "method": "web_search",
                    }
                    for i, r in enumerate(data.get("organic_results", [])[:max_results])
                ]
        except Exception:
            return []
