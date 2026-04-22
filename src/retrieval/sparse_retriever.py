#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
BM25 稀疏检索模块 — 精确关键词匹配
"""

import math
import jieba
from collections import Counter, defaultdict
from typing import List, Dict


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_count = 0
        self.avg_dl = 0
        self.doc_lens: List[int] = []
        self.doc_contents: List[str] = []
        self.doc_ids: List[str] = []
        self.tf: List[Counter] = []
        self.df: Dict[str, int] = defaultdict(int)
        self.doc_metadata: List[Dict] = []
        # 用户隔离: 每篇文档的归属用户
        self.doc_user_ids: List[str] = []

    def add_documents(self, documents: List[Dict]):
        """
        添加文档到索引

        documents: [{"content": str, "id": str, "metadata": dict, "user_id": str}, ...]
        未指定 user_id 的文档默认归属 "default"
        """
        for doc in documents:
            tokens = list(jieba.cut(doc["content"]))
            tf = Counter(tokens)

            self.doc_contents.append(doc["content"])
            self.doc_ids.append(doc.get("id", str(self.doc_count)))
            self.doc_lens.append(len(tokens))
            self.tf.append(tf)
            self.doc_metadata.append(doc.get("metadata", {}))
            self.doc_user_ids.append(doc.get("user_id", "default"))

            for term in set(tokens):
                self.df[term] += 1

            self.doc_count += 1

        self.avg_dl = sum(self.doc_lens) / max(self.doc_count, 1)

    def search(
        self, query: str, top_k: int = 5, user_id: str = "default"
    ) -> List[Dict]:
        """BM25 检索 (只返回指定 user_id 的文档)"""
        if self.doc_count == 0:
            return []

        query_tokens = list(jieba.cut(query))
        scores = []

        for i in range(self.doc_count):
            # 用户隔离: 跳过其他用户的文档
            if self.doc_user_ids[i] != user_id:
                continue

            score = 0.0
            dl = self.doc_lens[i]

            for term in query_tokens:
                if term not in self.tf[i]:
                    continue

                tf_val = self.tf[i][term]
                df_val = self.df.get(term, 0)

                idf = math.log(
                    (self.doc_count - df_val + 0.5) / (df_val + 0.5) + 1
                )

                tf_norm = (tf_val * (self.k1 + 1)) / (
                    tf_val + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
                )

                score += idf * tf_norm

            scores.append((i, score))

        scores.sort(key=lambda x: x[1], reverse=True)

        return [
            {
                "content": self.doc_contents[idx],
                "score": score,
                "method": "bm25",
                "doc_id": self.doc_ids[idx],
                "metadata": self.doc_metadata[idx],
            }
            for idx, score in scores[:top_k]
            if score > 0
        ]

    def clear(self):
        """清空索引"""
        self.doc_count = 0
        self.avg_dl = 0
        self.doc_lens.clear()
        self.doc_contents.clear()
        self.doc_ids.clear()
        self.tf.clear()
        self.df.clear()
        self.doc_metadata.clear()
        self.doc_user_ids.clear()
