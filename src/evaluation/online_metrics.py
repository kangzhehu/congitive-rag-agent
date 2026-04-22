#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
在线评估: 用户行为驱动的指标

离线评估 = 实验室效果
在线评估 = 真实用户反馈

指标:
  1. 回答采纳率 (用户是否给了正面反馈)
  2. 检索命中率 (生成时引用了多少检索文档)
  3. 重写率 (触发重写的比例，越低越好)
  4. 搜索回退率 (fallback 到 web search 的比例)
  5. 端到端延迟分布 (avg / p50 / p95)
"""

import json
import time
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional


class OnlineMetricsCollector:
    """收集和聚合在线指标"""

    def __init__(self, storage_path: str = "metrics.jsonl"):
        self.storage_path = storage_path
        self.buffer: List[Dict] = []

    def record_interaction(
        self,
        query: str,
        result: Dict,
        latency_s: float,
        user_feedback: Optional[str] = None,
        user_id: str = "default",
    ):
        """记录一次交互"""
        event = {
            "timestamp": datetime.now().isoformat(),
            "type": "interaction",
            "user_id": user_id,
            "query": query,
            "query_type": result.get("query_type", ""),
            "rewrite_count": result.get("rewrite_count", 0),
            "doc_count": len(result.get("filtered_docs", [])),
            "used_web_search": result.get("search_source") == "web",
            "hallucination_check": result.get("hallucination_check", ""),
            "latency_s": latency_s,
            "memory_decision": result.get("memory_decision", ""),
            "user_feedback": user_feedback,
        }
        self.buffer.append(event)

        if len(self.buffer) >= 100:
            self.flush()

    def record_feedback(self, query: str, feedback: str, user_id: str = "default"):
        """补录用户反馈 (正负)"""
        event = {
            "timestamp": datetime.now().isoformat(),
            "type": "feedback",
            "user_id": user_id,
            "query": query,
            "user_feedback": feedback,
        }
        self.buffer.append(event)
        self.flush()

    def record_rating(
        self,
        user_id: str,
        query: str,
        answer: str,
        ratings: Dict[str, int],
        comment: str = "",
        mode: str = "",
        latency_s: Optional[float] = None,
    ):
        """
        记录多维度结构化评分 (1-5 star)

        ratings: {"accuracy": int, "relevance": int, "helpfulness": int}
        """
        valid_ratings = {k: v for k, v in ratings.items() if 1 <= v <= 5}
        avg = (sum(valid_ratings.values()) / len(valid_ratings)) if valid_ratings else 0.0

        event = {
            "timestamp": datetime.now().isoformat(),
            "type": "rating",
            "user_id": user_id,
            "query": query,
            "answer": answer[:500],
            "ratings": valid_ratings,
            "avg_rating": round(avg, 2),
            "comment": comment,
            "mode": mode,
            "latency_s": latency_s,
        }
        self.buffer.append(event)
        self.flush()

    def flush(self):
        """将 buffer 写入磁盘"""
        if not self.buffer:
            return
        with open(self.storage_path, "a", encoding="utf-8") as f:
            for event in self.buffer:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.buffer.clear()

    def compute_daily_report(
        self, date: Optional[str] = None, user_id: Optional[str] = None
    ) -> Dict:
        """计算指标报告。user_id=None 表示所有用户"""
        events = self._load_events(date)
        if user_id:
            events = [e for e in events if e.get("user_id") == user_id]

        interactions = [e for e in events if e.get("type") == "interaction"]
        ratings = [e for e in events if e.get("type") == "rating"]

        if not interactions and not ratings:
            return {"error": "no data", "date": date or "all", "user_id": user_id}

        report = {"date": date or "all", "user_id": user_id or "all"}

        if interactions:
            n = len(interactions)
            feedbacks = [e for e in interactions if e.get("user_feedback")]
            positive = sum(1 for e in feedbacks if e["user_feedback"] == "positive")
            latencies = sorted(e["latency_s"] for e in interactions if e.get("latency_s") is not None)

            report.update({
                "total_queries": n,
                "acceptance_rate": positive / max(len(feedbacks), 1),
                "feedback_coverage": len(feedbacks) / n,
                "rewrite_rate": sum(1 for e in interactions if e["rewrite_count"] > 0) / n,
                "web_search_fallback_rate": sum(1 for e in interactions if e["used_web_search"]) / n,
                "hallucination_fail_rate": sum(
                    1 for e in interactions if e.get("hallucination_check") == "fail"
                ) / n,
                "avg_latency_s": (sum(latencies) / len(latencies)) if latencies else 0,
                "p50_latency_s": latencies[int(len(latencies) * 0.5)] if latencies else 0,
                "p95_latency_s": latencies[int(len(latencies) * 0.95)] if len(latencies) > 20 else None,
                "avg_docs_per_query": sum(e["doc_count"] for e in interactions) / n,
                "query_type_distribution": self._count_types(interactions),
                "memory_decision_distribution": self._count_field(
                    interactions, "memory_decision"
                ),
            })

        if ratings:
            by_dim = {"accuracy": [], "relevance": [], "helpfulness": []}
            for r in ratings:
                for k in by_dim:
                    v = r.get("ratings", {}).get(k)
                    if v:
                        by_dim[k].append(v)
            report["ratings"] = {
                "total": len(ratings),
                "avg_accuracy": round(sum(by_dim["accuracy"]) / max(len(by_dim["accuracy"]), 1), 2),
                "avg_relevance": round(sum(by_dim["relevance"]) / max(len(by_dim["relevance"]), 1), 2),
                "avg_helpfulness": round(sum(by_dim["helpfulness"]) / max(len(by_dim["helpfulness"]), 1), 2),
                "avg_overall": round(
                    sum(r.get("avg_rating", 0) for r in ratings) / len(ratings), 2
                ),
            }

        return report

    def _load_events(self, date: Optional[str] = None) -> List[Dict]:
        try:
            with open(self.storage_path, encoding="utf-8") as f:
                events = [json.loads(line) for line in f if line.strip()]
            if date:
                events = [e for e in events if e["timestamp"].startswith(date)]
            return events
        except FileNotFoundError:
            return []

    @staticmethod
    def _count_types(events: List[Dict]) -> Dict:
        counts = defaultdict(int)
        for e in events:
            counts[e.get("query_type", "unknown")] += 1
        return dict(counts)

    @staticmethod
    def _count_field(events: List[Dict], field: str) -> Dict:
        counts = defaultdict(int)
        for e in events:
            counts[e.get(field, "unknown")] += 1
        return dict(counts)
