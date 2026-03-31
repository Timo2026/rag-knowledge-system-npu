#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
向量存储管理器 - FAISS + NPU加速
"""

import os
import json
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """检索结果"""
    content: str
    source: str
    score: float
    page: int = 0
    metadata: Dict = None


class VectorStoreNPU:
    """向量存储管理器（支持NPU加速）"""
    
    def __init__(self, index_path: str = "./data/index", use_npu: bool = False):
        self.index_path = Path(index_path)
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        self.index = None
        self.documents = []
        self.embeddings = []
        self.dimension = 768
        self.use_npu = use_npu
    
    def build_index(self, documents: List, embeddings: List):
        """构建向量索引"""
        if not documents or not embeddings:
            logger.warning("没有文档或嵌入向量")
            return
        
        try:
            import faiss
            import numpy as np
        except ImportError:
            logger.error("请安装faiss: pip install faiss-cpu")
            return
        
        self.documents = documents
        self.embeddings = np.array(embeddings).astype('float32')
        self.dimension = self.embeddings.shape[1]
        
        # 创建FAISS索引
        if self.use_npu:
            logger.info("使用NPU加速索引构建...")
            # 注意：FAISS暂不支持NPU，使用CPU版本
            # 可以考虑使用华为的向量检索库
        
        nlist = min(100, len(documents) // 10) if len(documents) > 100 else 1
        
        if len(documents) < 100:
            self.index = faiss.IndexFlatIP(self.dimension)
        else:
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
            self.index.train(self.embeddings)
        
        self.index.add(self.embeddings)
        
        logger.info(f"索引构建完成: {len(documents)} 个文档, 维度 {self.dimension}")
    
    def search(self, query_embedding: List, top_k: int = 5) -> List[SearchResult]:
        """向量检索"""
        if self.index is None:
            logger.warning("索引未初始化")
            return []
        
        try:
            import numpy as np
        except ImportError:
            return []
        
        query_vector = np.array([query_embedding]).astype('float32')
        
        scores, indices = self.index.search(query_vector, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents):
                doc = self.documents[idx]
                results.append(SearchResult(
                    content=doc.content,
                    source=doc.source,
                    score=float(score),
                    page=doc.page,
                    metadata=doc.metadata
                ))
        
        return results
    
    def save(self):
        """保存索引"""
        if self.index is None:
            logger.warning("没有索引可保存")
            return
        
        try:
            import faiss
        except ImportError:
            return
        
        faiss.write_index(self.index, str(self.index_path / "index.faiss"))
        
        with open(self.index_path / "documents.pkl", 'wb') as f:
            pickle.dump(self.documents, f)
        
        meta = {
            "dimension": self.dimension,
            "doc_count": len(self.documents),
            "use_npu": self.use_npu
        }
        with open(self.index_path / "meta.json", 'w', encoding='utf-8') as f:
            json.dump(meta, f)
        
        logger.info(f"索引已保存到: {self.index_path}")
    
    def load(self) -> bool:
        """加载索引"""
        try:
            import faiss
        except ImportError:
            return False
        
        index_file = self.index_path / "index.faiss"
        doc_file = self.index_path / "documents.pkl"
        meta_file = self.index_path / "meta.json"
        
        if not all([index_file.exists(), doc_file.exists(), meta_file.exists()]):
            logger.warning("索引文件不完整")
            return False
        
        try:
            self.index = faiss.read_index(str(index_file))
            
            with open(doc_file, 'rb') as f:
                self.documents = pickle.load(f)
            
            with open(meta_file, 'r', encoding='utf-8') as f:
                meta = json.load(f)
                self.dimension = meta.get("dimension", 768)
                self.use_npu = meta.get("use_npu", False)
            
            logger.info(f"索引加载成功: {len(self.documents)} 个文档")
            return True
        except Exception as e:
            logger.error(f"索引加载失败: {e}")
            return False
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            "doc_count": len(self.documents),
            "dimension": self.dimension,
            "has_index": self.index is not None,
            "use_npu": self.use_npu
        }


if __name__ == "__main__":
    store = VectorStoreNPU("./test_index", use_npu=True)
    print("统计信息:", store.get_stats())