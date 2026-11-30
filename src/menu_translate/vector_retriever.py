# -*- coding: utf-8 -*-
"""向量检索模块 — FAISS 索引 + sentence-transformer 嵌入

与 kb_retriever.py（子串匹配）互补：
  - VectorRetriever: 语义检索，速度快（GPU），适合作为主检索器
  - kb_retriever: 子串匹配 + 模糊匹配，作为回退

推理流程:
  1. vector_retriever.search(text, top_k=3) → 语义相似结果
  2. 若 top-1 score > 0.92 → 直接返回翻译（零推理）
  3. 否则 format_few_shot() + LLM 推理
"""
import json
import logging
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np

logger = logging.getLogger(__name__)

# 默认路径 — 多级探测（兼容不同部署环境的代码位置）
def _resolve_models_dir() -> Path:
    """解析 retrieval/embeddings 所在目录，优先选择 FAISS 索引实际存在的位置"""
    # 候选根目录列表（按优先级）
    candidates = []
    # 1) 环境变量显式指定
    env_root = os.environ.get("MODELS_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    # 2) 代码相对路径
    candidates.append(Path(__file__).resolve().parent.parent / "models")
    # 3) 固定部署路径
    candidates.extend([Path("/models"), Path.cwd() / "models"])

    # 选择第一个包含 retrieval/faiss_index.bin 的目录
    for p in candidates:
        if (p / "retrieval" / "faiss_index.bin").exists():
            return p
        if (p / "retrieval").is_dir():
            return p  # 有 retrieval 目录但缺 faiss_index.bin，也先返回

    # 回退：第一个存在的目录
    for p in candidates:
        if p.is_dir():
            return p

    return candidates[1]  # 回退到代码相对路径

_MODELS_DIR = _resolve_models_dir()
_DEFAULT_INDEX = str(_MODELS_DIR / "retrieval" / "faiss_index.bin")
_DEFAULT_META = str(_MODELS_DIR / "retrieval" / "index_metadata.json")
_DEFAULT_EMBEDDING = str(_MODELS_DIR / "embeddings" / "paraphrase-multilingual-MiniLM-L12-v2")

logger.debug(f"向量检索模型目录: {_MODELS_DIR}")

# 单例
_retriever: Optional["VectorRetriever"] = None


class VectorRetriever:
    """FAISS 向量检索器"""

    def __init__(self, index_path: str = None, metadata_path: str = None,
                 embedding_model: str = None):
        self.index_path = index_path or _DEFAULT_INDEX
        self.metadata_path = metadata_path or _DEFAULT_META
        self.embedding_model_name = embedding_model or _DEFAULT_EMBEDDING

        self.index = None
        self.metadata: List[dict] = []
        self.model = None
        self._loaded = False

    def load(self):
        """加载 FAISS 索引 + 嵌入模型 + 元数据"""
        if self._loaded:
            return

        import faiss
        from sentence_transformers import SentenceTransformer

        # 1) 加载 FAISS 索引
        if not os.path.exists(self.index_path):
            logger.warning(f"FAISS 索引不存在: {self.index_path}，回退到 kb_retriever")
            return

        self.index = faiss.read_index(self.index_path)
        self.index.nprobe = 10
        logger.info(f"FAISS 索引已加载: {self.index.ntotal} 条, nprobe={self.index.nprobe}")

        # 2) 加载元数据
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
            logger.info(f"元数据已加载: {len(self.metadata)} 条")

        # 3) 加载嵌入模型
        device = "cuda" if self._has_gpu() else "cpu"
        self.model = SentenceTransformer(self.embedding_model_name, device=device)
        logger.info(f"嵌入模型已加载 [{device}]: {self.embedding_model_name}")

        self._loaded = True

    @staticmethod
    def _has_gpu() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    def search(self, query: str, top_k: int = 3) -> List[dict]:
        """向量检索

        Returns:
            [{term, zh, lang, score}, ...] 按相似度降序
            score: 0=最相似（余弦距离=0），越大越不相似
        """
        if not self._loaded:
            self.load()
        if self.index is None or self.model is None:
            return []

        # 编码查询
        emb = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)

        distances, indices = self.index.search(emb, min(top_k, self.index.ntotal))

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            results.append({
                "term": meta["term"],
                "zh": meta["zh"],
                "lang": meta.get("lang", ""),
                "score": float(dist),
            })
        return results

    def search_batch(self, queries: List[str], top_k: int = 3) -> List[List[dict]]:
        """批量检索：一次 encode + 一次 FAISS search

        逐条 search 时每条都单独 encode（一次 GPU 调用 ~8ms），
        200+ 条密集菜单仅检索就要 ~2s；批量后总耗时 <200ms。
        返回与 queries 一一对应的结果列表（格式同 search）。
        """
        if not self._loaded:
            self.load()
        if self.index is None or self.model is None:
            return [[] for _ in queries]
        if not queries:
            return []

        emb = self.model.encode(
            queries, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)

        distances, indices = self.index.search(emb, min(top_k, self.index.ntotal))

        all_results = []
        for dist_row, idx_row in zip(distances, indices):
            results = []
            for dist, idx in zip(dist_row, idx_row):
                if idx == -1 or idx >= len(self.metadata):
                    continue
                meta = self.metadata[idx]
                results.append({
                    "term": meta["term"],
                    "zh": meta["zh"],
                    "lang": meta.get("lang", ""),
                    "score": float(dist),
                })
            all_results.append(results)
        return all_results

    def format_rag_hint(self, results: List[dict]) -> str:
        """格式化为 RAG 术语提示（与 kb_retriever.get_rag_hint 格式兼容）"""
        if not results:
            return ""
        hints = [f"{r['term']}={r['zh']}" for r in results]
        return "; ".join(hints)

    def format_few_shot(self, results: List[dict]) -> List[dict]:
        """格式化为 3-shot 对话示例

        Returns:
            [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}, ...]
        """
        if not results:
            return []
        messages = []
        for r in results[:3]:
            messages.append({"role": "user", "content": r["term"]})
            messages.append({"role": "assistant", "content": r["zh"]})
        return messages


def get_retriever() -> VectorRetriever:
    """获取向量检索器单例"""
    global _retriever
    if _retriever is None:
        _retriever = VectorRetriever()
        _retriever.load()
    return _retriever
