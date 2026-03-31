#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG知识库系统配置管理 - 华为昇思NPU版
禁止硬编码，全部参数化
"""

import os
import configparser
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MindSporeConfig:
    """MindSpore配置"""
    mode: str = "GRAPH"  # GRAPH或PYNATIVE
    device_target: str = "Ascend"
    device_id: int = 0
    enable_graph_kernel: bool = True


@dataclass
class NPUConfig:
    """NPU设备配置"""
    npu_id: int = 0
    max_device_memory: str = "30GB"
    precision_mode: str = "allow_mix_precision"


@dataclass
class ModelConfig:
    """模型配置"""
    chat_model_path: str = "./models/qwen2.5-0.5b-ms"
    embed_model_path: str = "./models/bge-small-ms"
    model_precision: str = "fp16"


@dataclass
class VectorStoreConfig:
    """向量存储配置"""
    type: str = "faiss"
    index_path: str = "./data/index"
    docs_path: str = "./data/docs"
    enable_npu_acceleration: bool = True


@dataclass
class ChunkingConfig:
    """分块配置"""
    chunk_size: int = 500
    chunk_overlap: int = 50


@dataclass
class RetrievalConfig:
    """检索配置"""
    top_k: int = 5
    similarity_threshold: float = 0.7


@dataclass
class ServerConfig:
    """服务配置"""
    port: int = 7860
    host: str = "0.0.0.0"
    debug: bool = False


@dataclass
class UIConfig:
    """界面配置"""
    theme: str = "light"
    title: str = "🦫 RAG知识库系统 (昇思NPU版)"
    description: str = "华为昇腾NPU加速 | MindSpore框架"


@dataclass
class Config:
    """主配置类"""
    mindspore: MindSporeConfig = field(default_factory=MindSporeConfig)
    npu: NPUConfig = field(default_factory=NPUConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    
    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量加载配置"""
        config = cls()
        
        # MindSpore
        config.mindspore.mode = os.getenv("MS_MODE", config.mindspore.mode)
        config.mindspore.device_target = os.getenv("DEVICE_TARGET", config.mindspore.device_target)
        config.mindspore.device_id = int(os.getenv("DEVICE_ID", str(config.mindspore.device_id)))
        config.mindspore.enable_graph_kernel = os.getenv("ENABLE_GRAPH_KERNEL", "true").lower() == "true"
        
        # NPU
        config.npu.npu_id = int(os.getenv("NPU_ID", str(config.npu.npu_id)))
        config.npu.max_device_memory = os.getenv("MAX_DEVICE_MEMORY", config.npu.max_device_memory)
        config.npu.precision_mode = os.getenv("PRECISION_MODE", config.npu.precision_mode)
        
        # Model
        config.model.chat_model_path = os.getenv("CHAT_MODEL_PATH", config.model.chat_model_path)
        config.model.embed_model_path = os.getenv("EMBED_MODEL_PATH", config.model.embed_model_path)
        config.model.model_precision = os.getenv("MODEL_PRECISION", config.model.model_precision)
        
        # Vector Store
        config.vector_store.type = os.getenv("VECTOR_TYPE", config.vector_store.type)
        config.vector_store.index_path = os.getenv("INDEX_PATH", config.vector_store.index_path)
        config.vector_store.docs_path = os.getenv("DOCS_PATH", config.vector_store.docs_path)
        config.vector_store.enable_npu_acceleration = os.getenv("NPU_ACCELERATION", "true").lower() == "true"
        
        # Chunking
        config.chunking.chunk_size = int(os.getenv("CHUNK_SIZE", str(config.chunking.chunk_size)))
        config.chunking.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", str(config.chunking.chunk_overlap)))
        
        # Retrieval
        config.retrieval.top_k = int(os.getenv("TOP_K", str(config.retrieval.top_k)))
        config.retrieval.similarity_threshold = float(os.getenv("SIMILARITY_THRESHOLD", str(config.retrieval.similarity_threshold)))
        
        # Server
        config.server.port = int(os.getenv("PORT", str(config.server.port)))
        config.server.host = os.getenv("HOST", config.server.host)
        config.server.debug = os.getenv("DEBUG", "false").lower() == "true"
        
        # UI
        config.ui.theme = os.getenv("THEME", config.ui.theme)
        config.ui.title = os.getenv("TITLE", config.ui.title)
        config.ui.description = os.getenv("DESC", config.ui.description)
        
        return config
    
    @classmethod
    def from_ini(cls, path: str = "config/settings.ini") -> "Config":
        """从INI文件加载配置"""
        config = cls()
        
        if not Path(path).exists():
            return config
        
        parser = configparser.ConfigParser()
        parser.read(path, encoding='utf-8')
        
        # MindSpore
        if 'mindspore' in parser:
            config.mindspore.mode = parser['mindspore'].get('mode', config.mindspore.mode)
            config.mindspore.device_target = parser['mindspore'].get('device_target', config.mindspore.device_target)
            config.mindspore.device_id = int(parser['mindspore'].get('device_id', str(config.mindspore.device_id)))
            config.mindspore.enable_graph_kernel = parser['mindspore'].get('enable_graph_kernel', 'true').lower() == 'true'
        
        # NPU
        if 'npu' in parser:
            config.npu.npu_id = int(parser['npu'].get('npu_id', str(config.npu.npu_id)))
            config.npu.max_device_memory = parser['npu'].get('max_device_memory', config.npu.max_device_memory)
            config.npu.precision_mode = parser['npu'].get('precision_mode', config.npu.precision_mode)
        
        # Model
        if 'model' in parser:
            config.model.chat_model_path = parser['model'].get('chat_model_path', config.model.chat_model_path)
            config.model.embed_model_path = parser['model'].get('embed_model_path', config.model.embed_model_path)
            config.model.model_precision = parser['model'].get('model_precision', config.model.model_precision)
        
        return config


def init_mindspore(config: Config):
    """初始化MindSpore环境"""
    try:
        import mindspore as ms
        from mindspore import context, Tensor
        from mindspore.common import dtype as mstype
        
        # 设置运行模式
        if config.mindspore.mode == "GRAPH":
            context.set_context(mode=context.GRAPH_MODE)
        else:
            context.set_context(mode=context.PYNATIVE_MODE)
        
        # 设置设备
        context.set_context(
            device_target=config.mindspore.device_target,
            device_id=config.mindspore.device_id
        )
        
        # 启用图内核优化
        if config.mindspore.enable_graph_kernel:
            context.set_context(enable_graph_kernel=True)
        
        # 设置内存
        if config.npu.max_device_memory:
            context.set_context(max_device_memory=config.npu.max_device_memory)
        
        # 设置精度模式
        if config.npu.precision_mode:
            context.set_context(
                ascend_config={"precision_mode": config.npu.precision_mode}
            )
        
        print(f"✅ MindSpore初始化成功")
        print(f"   设备: {config.mindspore.device_target} {config.mindspore.device_id}")
        print(f"   模式: {config.mindspore.mode}")
        
        return True
        
    except ImportError:
        print("❌ 请安装MindSpore: pip install mindspore")
        return False
    except Exception as e:
        print(f"❌ MindSpore初始化失败: {e}")
        return False


# 全局配置实例
config = Config.from_env()


if __name__ == "__main__":
    # 测试配置
    print("=== RAG知识库系统配置 (昇思NPU版) ===")
    print(f"MindSpore模式: {config.mindspore.mode}")
    print(f"设备类型: {config.mindspore.device_target}")
    print(f"对话模型: {config.model.chat_model_path}")
    print(f"嵌入模型: {config.model.embed_model_path}")
    print(f"向量类型: {config.vector_store.type}")
    print(f"服务端口: {config.server.port}")
    
    # 初始化MindSpore
    init_mindspore(config)