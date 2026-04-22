#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
记忆重要性评分模型 — 用机器学习判断"什么值得记住"

五个特征:
  1. 文本长度 (归一化): 长文本通常信息量更大
  2. 实体密度: 提到的实体越多，通常越重要
  3. 查询频率: 被反复检索命中的内容更有价值
  4. 信息密度: unique terms / total terms，去重率越高信息量越大
  5. 个人信息标记: 包含"我的/帮我记住"等关键词

学习方式:
  - 在线学习: 通过 update_from_feedback() 根据用户行为更新权重
  - label=1: 该记忆后来被用户再次引用 (有价值)
  - label=0: 该记忆从未被再次引用 (低价值)
"""

import json
import numpy as np
from typing import List, Dict, Optional


class ImportanceScorer:
    """
    基于特征的重要性评分

    用法:
      scorer = ImportanceScorer()
      score = scorer.score("用户说...", metadata={"access_count": 3})
      # score ∈ [0, 1]

    替代硬编码阈值的好处:
      - 不同领域/用户有不同的"重要"标准
      - 可通过反馈数据持续学习
    """

    def __init__(self, weights_path: Optional[str] = None):
        # 默认权重 (可通过反馈数据学习更新)
        self.weights = np.array([0.1, 0.3, 0.25, 0.15, 0.2])
        self.bias = 0.0

        if weights_path:
            self._load_weights(weights_path)

    def score(self, text: str, metadata: Optional[Dict] = None) -> float:
        """计算重要性分数 [0, 1]"""
        features = self._extract_features(text, metadata or {})
        raw = np.dot(self.weights, features) + self.bias
        return float(1 / (1 + np.exp(-raw)))  # sigmoid

    def _extract_features(self, text: str, metadata: Dict) -> np.ndarray:
        words = text.split()
        n_words = max(len(words), 1)

        # 特征1: 文本长度 (归一化到 [0,1])
        len_norm = min(len(text) / 1000, 1.0)

        # 特征2: 实体密度
        entity_keywords = [
            "公司", "产品", "CEO", "部门", "系统", "平台",
            "模型", "算法", "团队", "项目",
        ]
        entity_count = sum(1 for w in words if any(kw in w for kw in entity_keywords))
        entity_density = entity_count / n_words

        # 特征3: 查询频率 (从metadata获取)
        query_freq = min(metadata.get("access_count", 0) / 10, 1.0)

        # 特征4: 信息密度 (unique terms / total terms)
        unique_ratio = len(set(words)) / n_words

        # 特征5: 个人信息标记
        personal = any(kw in text for kw in ["我的", "我是", "帮我", "记住", "上次"])

        return np.array([
            len_norm, entity_density, query_freq, unique_ratio, float(personal)
        ])

    def update_from_feedback(self, feedbacks: List[Dict]):
        """
        通过用户反馈更新权重

        feedbacks: [{"text": str, "metadata": dict, "label": 0|1}, ...]
        label=1 表示该记忆后来被用户再次引用 (有价值)
        label=0 表示该记忆从未被再次引用 (低价值)

        学习方法: 简单梯度下降 (在线学习)
        """
        if not feedbacks:
            return

        X = np.array([
            self._extract_features(f["text"], f.get("metadata", {}))
            for f in feedbacks
        ])
        y = np.array([f["label"] for f in feedbacks])

        # 梯度下降
        lr = 0.01
        for _ in range(100):
            z = X @ self.weights + self.bias
            pred = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
            error = pred - y
            self.weights -= lr * (X.T @ error) / len(y)
            self.bias -= lr * np.mean(error)

    def save_weights(self, path: str):
        """持久化权重"""
        data = {
            "weights": self.weights.tolist(),
            "bias": float(self.bias),
        }
        with open(path, "w") as f:
            json.dump(data, f)

    def _load_weights(self, path: str):
        """加载权重"""
        try:
            with open(path) as f:
                data = json.load(f)
            self.weights = np.array(data["weights"])
            self.bias = data["bias"]
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            pass  # 使用默认权重
