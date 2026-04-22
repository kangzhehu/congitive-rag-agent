#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MemGPT 式记忆反思模块 — 让 Agent 的记忆系统能"自我维护"

记忆完整生命周期:
  感知 → 工作记忆 → 情景记忆 → [反思/压缩] → 语义记忆 → [遗忘]

"""

import json
from typing import List, Dict
from datetime import datetime, timedelta

from qdrant_client.models import PointStruct

from src.models import MemoryItem


class MemoryReflection:
    """记忆反思引擎"""

    def __init__(self, llm, memory_manager):
        self.llm = llm
        self.memory = memory_manager

    # ===========================
    # 1. 反思: 从工作记忆中提取高层次观察
    # ===============================
    async def reflect_on_working_memory(self, user_id: str = "default") -> List[str]:
        """对指定用户的工作记忆进行反思"""
        working_ctx = self.memory.get_working_context(user_id)
        if not working_ctx:
            return []

        prompt = (
            "分析以下对话片段，提取高层次的观察和模式。\n"
            "关注: 用户的真实意图、偏好变化、知识缺口。\n\n"
            f"对话片段:\n{working_ctx}\n\n"
            '返回JSON列表: ["观察1", "观察2", ...]\n'
            "只返回有意义的观察，无则返回 []"
        )

        result = await self.llm.ainvoke(prompt)
        try:
            observations = json.loads(result.content)
            for obs in observations:
                content = f"[反思] {obs}"
                score = self.memory.scorer.score(content, metadata={"type": "reflection"})
                item = MemoryItem(
                    content=content,
                    memory_type="working",
                    importance_score=score,
                    metadata={"type": "reflection"},
                    user_id=user_id,
                )
                self.memory._consolidate_to_episodic(item)
            return observations
        except json.JSONDecodeError:
            return []

    # =================================
    # 2. 压缩: 合并碎片化的情景记忆
    # ================================
    async def compress_episodic_memories(
        self, time_window_hours: int = 24
    ) -> Dict:
        """
        压缩情景记忆: 将同一时间窗口内的相似记忆合并

        解决碎片化问题:
          原始: ["用户9:00问了A", "用户9:05又问了A的细节", "用户9:10确认了A"]
          压缩: ["用户在上午集中了解了A产品的详细信息并确认"]
        """
        cutoff = datetime.now() - timedelta(hours=time_window_hours)

        all_records, _ = self.memory.qdrant.scroll(
            collection_name="episodic_memory",
            limit=100,
            with_payload=True,
        )

        recent = [
            r for r in all_records
            if datetime.fromisoformat(r.payload["timestamp"]) > cutoff
        ]

        if len(recent) < 3:
            return {"compressed": 0, "original": len(recent)}

        # 用 LLM 聚类和压缩
        contents = [r.payload["content"] for r in recent[:20]]
        prompt = (
            "将以下记忆片段进行聚类和压缩合并。\n"
            "相似或连续的记忆合并为一条，保留关键信息。\n\n"
            "记忆片段:\n" + "\n".join(f"- {c[:200]}" for c in contents) + "\n\n"
            '返回JSON列表: [{"content":"合并后的记忆","importance":0.0-1.0}]\n'
        )

        result = await self.llm.ainvoke(prompt)
        try:
            compressed = json.loads(result.content)
        except json.JSONDecodeError:
            return {"compressed": 0, "original": len(recent)}

        # 删除原始碎片，存入压缩版本 (保留 user_id 归属)
        point_ids = [r.id for r in recent[:20]]
        # 用被压缩记忆的 user_id 重建合并后的记忆
        src_user = recent[0].payload.get("user_id", "default") if recent else "default"
        self.memory.qdrant.delete(
            collection_name="episodic_memory",
            points_selector=point_ids,
        )

        for item in compressed:
            content = item["content"]
            # 用 scorer 计算压缩后记忆的重要性，而非硬编码 0.7
            score = self.memory.scorer.score(content, metadata={"type": "compressed"})
            mem = MemoryItem(
                content=content,
                memory_type="working",
                importance_score=score,
                user_id=src_user,
            )
            self.memory._consolidate_to_episodic(mem)

        return {"compressed": len(compressed), "original": len(recent)}

    # =======================================
    # 3. 提升: 情景记忆 → 语义记忆 (记忆生命周期闭环)
    # =========================================
    async def promote_to_semantic(self, access_threshold: int = 5) -> Dict:
        """
        记忆提升: 高频访问的情景记忆沉淀为语义知识

        认知科学依据:
          反复被检索命中的情景记忆，说明其包含通用价值的知识，
          应该从"个人经历"提升为"通用知识"存入语义层。

        流程:
          1. 扫描情景记忆，找到 access_count >= threshold 的记忆
          2. 用 LLM 提取其中的通用知识
          3. 存入 semantic_memory + 更新知识图谱
          4. 标记原始情景记忆为已提升 (不删除，保留时间线)
        """
        all_records, _ = self.memory.qdrant.scroll(
            collection_name="episodic_memory",
            limit=500,
            with_payload=True,
        )

        # 筛选高频访问且未提升的记忆
        candidates = [
            r for r in all_records
            if r.payload.get("access_count", 0) >= access_threshold
            and not r.payload.get("promoted", False)
        ]

        if not candidates:
            return {"promoted": 0, "candidates": 0}

        promoted_count = 0
        for record in candidates[:10]:  # 每次最多处理10条
            content = record.payload["content"]

            # LLM 提取通用知识
            prompt = (
                "从以下对话记录中提取可复用的通用知识。\n"
                "忽略个人偏好和一次性信息，只保留通用事实。\n\n"
                f"对话记录:\n{content}\n\n"
                '返回JSON: {{"knowledge":"提取的通用知识","entities":[{{"head":"实体","relation":"关系","tail":"实体"}}]}}\n'
                '如果没有通用知识，返回 {{"knowledge":"","entities":[]}}'
            )

            try:
                result = await self.llm.ainvoke(prompt)
                extracted = json.loads(result.content)
            except (json.JSONDecodeError, Exception):
                continue

            knowledge = extracted.get("knowledge", "")
            if not knowledge:
                continue

            # 存入语义记忆 (保留原 user_id)
            src_user = record.payload.get("user_id", "default")
            embedding = self.memory.embed_model.encode(knowledge).tolist()
            self.memory.qdrant.upsert(
                collection_name="semantic_memory",
                points=[
                    PointStruct(
                        id=self.memory._content_hash(f"{src_user}|{knowledge}"),
                        vector=embedding,
                        payload={
                            "content": knowledge,
                            "type": "promoted_knowledge",
                            "user_id": src_user,
                            "metadata": {
                                "source": "episodic_promotion",
                                "original_episodic_id": str(record.id),
                                "indexed_at": datetime.now().isoformat(),
                            },
                        },
                    )
                ],
            )

            # 更新知识图谱 (按原 user_id 归属)
            entities = extracted.get("entities", [])
            if entities:
                self.memory.store_graph_triples(entities, user_id=src_user)

            # 标记原始情景记忆为已提升
            self.memory.qdrant.set_payload(
                collection_name="episodic_memory",
                payload={"promoted": True},
                points=[record.id],
            )

            promoted_count += 1

        return {"promoted": promoted_count, "candidates": len(candidates)}

    # ======================================
    # 4. 主动遗忘: 清理低价值记忆
    # ===========================================
    async def active_forgetting(self, threshold_days: int = 30) -> int:
        """
        主动遗忘: 清理长期未访问且低重要性的记忆

        遗忘策略:
          - 超过 threshold_days 未被访问
          - 重要性分数 < 0.4
          - 访问次数 < 2
          - 未被提升为语义记忆
        """
        cutoff = datetime.now() - timedelta(days=threshold_days)

        all_records, _ = self.memory.qdrant.scroll(
            collection_name="episodic_memory",
            limit=500,
            with_payload=True,
        )

        to_forget = []
        for r in all_records:
            ts = datetime.fromisoformat(r.payload["timestamp"])
            importance = r.payload.get("importance", 0.5)
            access = r.payload.get("access_count", 0)
            promoted = r.payload.get("promoted", False)

            if ts < cutoff and importance < 0.4 and access < 2 and not promoted:
                to_forget.append(r.id)

        if to_forget:
            self.memory.qdrant.delete(
                collection_name="episodic_memory",
                points_selector=to_forget,
            )

        return len(to_forget)

    # ====================================
    # 综合维护: 一次调用执行所有维护操作
    # ====================================
    async def run_maintenance(self, user_id: str = "default") -> Dict:
        """
        定期维护: 反思 + 压缩 + 提升 + 遗忘

        反思是按 user_id 做 (针对某用户的工作记忆)，
        压缩/提升/遗忘扫描整库但保留每条记忆自身的 user_id 归属。
        """
        results = {}

        # 1. 反思当前工作记忆 (按用户)
        observations = await self.reflect_on_working_memory(user_id=user_id)
        results["reflections"] = len(observations)

        # 2. 压缩近24小时的情景记忆
        compress_result = await self.compress_episodic_memories(
            time_window_hours=24
        )
        results["compression"] = compress_result

        # 3. 提升高频情景记忆
        promote_result = await self.promote_to_semantic(access_threshold=5)
        results["promotion"] = promote_result

        # 4. 清理过期低质记忆
        forgotten = await self.active_forgetting(threshold_days=30)
        results["forgotten"] = forgotten

        return results
