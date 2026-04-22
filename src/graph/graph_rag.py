#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GraphRAG 社区发现与摘要模块
"""

import json
from typing import List, Dict, Optional
from collections import defaultdict


class GraphRAGEngine:
    """
    GraphRAG 引擎

    两种检索模式:
      - Local Search: 实体级检索，适合具体实体关系问题
      - Global Search: 社区摘要检索，适合宏观/总结性问题
    """

    def __init__(self, neo4j_driver, llm):
        self.neo4j = neo4j_driver
        self.llm = llm
        self._community_cache: Dict[int, Dict] = {}

    # ================================================================
    # 1. 社区发现: 基于图结构聚类
    # ================================================================
    def detect_communities(self) -> Dict:
        """
        对知识图谱执行社区发现

        使用 Neo4j GDS (Graph Data Science) 的 Louvain 算法。
        如果 GDS 不可用，退化为基于连通分量的简单聚类。

        Returns:
            {
                "num_communities": int,
                "communities": {community_id: [entity_names]}
            }
        """
        # 尝试使用 Neo4j GDS Louvain
        try:
            return self._louvain_community_detection()
        except Exception:
            # fallback: 基于连通分量的简单聚类
            return self._simple_community_detection()

    def _louvain_community_detection(self) -> Dict:
        """使用 Neo4j GDS 的 Louvain 社区发现"""
        with self.neo4j.session() as session:
            # 创建图投影
            try:
                session.run(
                    "CALL gds.graph.drop('entity_graph', false)"
                )
            except Exception:
                pass

            session.run("""
                CALL gds.graph.project(
                    'entity_graph',
                    'Entity',
                    {RELATION: {orientation: 'UNDIRECTED'}}
                )
            """)

            # 运行 Louvain
            result = session.run("""
                CALL gds.louvain.stream('entity_graph')
                YIELD nodeId, communityId
                RETURN gds.util.asNode(nodeId).name AS name, communityId
            """)

            communities = defaultdict(list)
            for record in result:
                communities[record["communityId"]].append(record["name"])

            # 清理图投影
            session.run("CALL gds.graph.drop('entity_graph', false)")

            return {
                "num_communities": len(communities),
                "communities": dict(communities),
            }

    def _simple_community_detection(self) -> Dict:
        """
        简单社区发现 (无需 GDS 插件)

        基于 BFS 发现连通分量，然后按大小分组。
        适合开发/演示环境。
        """
        with self.neo4j.session() as session:
            # 获取所有实体和关系
            result = session.run("""
                MATCH (a:Entity)-[r:RELATION]->(b:Entity)
                RETURN a.name AS source, b.name AS target
            """)

            # 构建邻接表
            adj = defaultdict(set)
            all_nodes = set()
            for record in result:
                s, t = record["source"], record["target"]
                adj[s].add(t)
                adj[t].add(s)
                all_nodes.add(s)
                all_nodes.add(t)

            # BFS 发现连通分量
            visited = set()
            communities = {}
            community_id = 0

            for node in all_nodes:
                if node in visited:
                    continue
                # BFS
                queue = [node]
                component = []
                while queue:
                    current = queue.pop(0)
                    if current in visited:
                        continue
                    visited.add(current)
                    component.append(current)
                    for neighbor in adj[current]:
                        if neighbor not in visited:
                            queue.append(neighbor)

                communities[community_id] = component
                community_id += 1

            return {
                "num_communities": len(communities),
                "communities": communities,
            }

    # ================================================================
    # 2. 社区摘要: LLM 为每个社区生成描述
    # ================================================================
    async def generate_community_summaries(self) -> List[Dict]:
        """
        为每个社区生成 LLM 摘要

        流程:
          1. 获取社区内所有实体和关系
          2. 将实体和关系作为上下文，让 LLM 生成摘要
          3. 缓存摘要结果

        Returns:
            [{"community_id": int, "entities": [...], "summary": str, "key_topics": [...]}]
        """
        community_data = self.detect_communities()
        summaries = []

        for cid, entities in community_data["communities"].items():
            if len(entities) < 2:
                continue

            # 获取社区内的关系
            relations = self._get_community_relations(entities)

            # 构建社区描述
            entity_str = ", ".join(entities[:20])
            relation_str = "\n".join(
                f"  {r['head']} --[{r['relation']}]--> {r['tail']}"
                for r in relations[:30]
            )

            prompt = (
                "根据以下知识图谱中的实体和关系，生成一段结构化摘要。\n\n"
                f"实体: {entity_str}\n\n"
                f"关系:\n{relation_str}\n\n"
                "要求:\n"
                "1. 概括这组实体的主题领域\n"
                "2. 描述实体之间的核心关系\n"
                "3. 提取 3-5 个关键主题词\n\n"
                '返回JSON: {{"summary":"摘要文本","key_topics":["主题1","主题2"]}}'
            )

            try:
                result = await self.llm.ainvoke(prompt)
                parsed = json.loads(result.content)
                summary_data = {
                    "community_id": cid,
                    "entities": entities,
                    "summary": parsed.get("summary", ""),
                    "key_topics": parsed.get("key_topics", []),
                    "relation_count": len(relations),
                }
                summaries.append(summary_data)
                self._community_cache[cid] = summary_data
            except (json.JSONDecodeError, Exception):
                continue

        return summaries

    def _get_community_relations(self, entities: List[str]) -> List[Dict]:
        """获取社区内实体之间的关系"""
        with self.neo4j.session() as session:
            result = session.run(
                """
                MATCH (a:Entity)-[r:RELATION]->(b:Entity)
                WHERE a.name IN $entities AND b.name IN $entities
                RETURN a.name AS head, r.type AS relation, b.name AS tail
                """,
                entities=entities,
            )
            return [dict(record) for record in result]

    # ================================================================
    # 3. Global Search: 基于社区摘要的检索
    # ================================================================
    async def global_search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Global Search: 在社区摘要层面检索

        适用场景:
          - "这个项目涉及哪些技术领域?"
          - "总结一下所有部门的职责"
          - 需要全局视角的总结性问题

        流程:
          1. 如果缓存为空，先生成社区摘要
          2. 将 query 与所有社区摘要匹配
          3. 返回最相关的社区摘要
        """
        if not self._community_cache:
            await self.generate_community_summaries()

        if not self._community_cache:
            return []

        # 用 LLM 对社区摘要做相关性排序
        summaries_text = "\n\n".join(
            f"[社区{cid}] {data['summary']}"
            for cid, data in self._community_cache.items()
            if data.get("summary")
        )

        if not summaries_text:
            return []

        prompt = (
            f"根据用户查询，从以下社区摘要中选择最相关的 {top_k} 个。\n\n"
            f"查询: {query}\n\n"
            f"社区摘要:\n{summaries_text}\n\n"
            "返回相关社区编号列表 (JSON): [社区编号1, 社区编号2, ...]"
        )

        try:
            result = await self.llm.ainvoke(prompt)
            selected_ids = json.loads(result.content)

            return [
                {
                    "content": self._community_cache[cid]["summary"],
                    "score": 1.0 - i * 0.1,
                    "method": "graph_global",
                    "community_id": cid,
                    "key_topics": self._community_cache[cid].get("key_topics", []),
                    "entities": self._community_cache[cid].get("entities", [])[:10],
                }
                for i, cid in enumerate(selected_ids[:top_k])
                if cid in self._community_cache
            ]
        except (json.JSONDecodeError, Exception):
            return []

    # ================================================================
    # 4. Local Search: 实体邻域检索 (增强版)
    # ================================================================
    async def local_search(
        self, entities: List[str], depth: int = 2
    ) -> List[Dict]:
        """
        Local Search: 实体邻域检索 + 所属社区摘要

        相比原来的 graph_retrieve:
          - 除了返回实体关系，还返回实体所属社区的摘要
          - 提供更丰富的上下文
        """
        results = []

        with self.neo4j.session() as session:
            for entity in entities:
                # 实体邻域
                records = session.run(
                    f"""
                    MATCH path = (a:Entity {{name: $entity}})
                          -[r:RELATION*1..{depth}]->(b:Entity)
                    RETURN a.name AS head,
                           [rel IN relationships(path) | rel.type] AS relations,
                           b.name AS tail
                    LIMIT 20
                    """,
                    entity=entity,
                )
                for record in records:
                    relations = record.get("relations", [])
                    rel_str = " -> ".join(relations) if isinstance(relations, list) else str(relations)
                    results.append({
                        "content": f"{record['head']} --[{rel_str}]--> {record['tail']}",
                        "score": 1.0,
                        "method": "graph_local",
                    })

        # 附加所属社区摘要
        if self._community_cache:
            for entity in entities:
                for cid, data in self._community_cache.items():
                    if entity in data.get("entities", []):
                        results.append({
                            "content": f"[社区背景] {data['summary']}",
                            "score": 0.8,
                            "method": "graph_community",
                            "community_id": cid,
                        })
                        break

        return results
