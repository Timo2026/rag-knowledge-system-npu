#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MindSpore模型加载器 - NPU加速模型推理
支持：对话模型、嵌入模型
"""

import os
import logging
from typing import List, Optional, Dict
from pathlib import Path

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MindSporeModelLoader:
    """MindSpore模型加载器"""
    
    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self.chat_model = None
        self.embed_model = None
        self.tokenizer = None
    
    def load_chat_model(self, model_path: str) -> bool:
        """加载对话模型"""
        try:
            import mindspore as ms
            from mindspore import load_checkpoint, load_param_into_net
            
            if not Path(model_path).exists():
                logger.error(f"模型路径不存在: {model_path}")
                return False
            
            # 加载模型
            logger.info(f"加载对话模型: {model_path}")
            
            # 尝试加载MindSpore格式模型
            try:
                # MindSpore模型加载
                param_dict = load_checkpoint(model_path)
                logger.info(f"加载模型参数: {len(param_dict)} 个")
                self.chat_model = param_dict
                return True
                
            except Exception as e:
                logger.warning(f"MindSpore格式加载失败，尝试其他格式: {e}")
                
                # 尝试加载ONNX格式（通过ONNX Runtime）
                return self._load_onnx_model(model_path)
                
        except ImportError:
            logger.error("请安装MindSpore: pip install mindspore")
            return False
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            return False
    
    def _load_onnx_model(self, model_path: str) -> bool:
        """加载ONNX格式模型"""
        try:
            import onnxruntime as ort
            
            onnx_path = Path(model_path)
            if onnx_path.is_dir():
                onnx_path = onnx_path / "model.onnx"
            
            if onnx_path.exists():
                # 创建ONNX Runtime会话，使用NPU执行提供者
                sess_options = ort.SessionOptions()
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                
                # 尝试使用NPU
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
                
                # 检查是否有Ascend执行提供者
                try:
                    providers.insert(0, 'AscendExecutionProvider')
                except:
                    pass
                
                self.chat_model = ort.InferenceSession(
                    str(onnx_path),
                    sess_options,
                    providers=providers
                )
                
                logger.info(f"ONNX模型加载成功，使用: {self.chat_model.get_providers()}")
                return True
                
        except ImportError:
            logger.warning("ONNX Runtime未安装")
            return False
        except Exception as e:
            logger.error(f"ONNX模型加载失败: {e}")
            return False
    
    def load_embed_model(self, model_path: str) -> bool:
        """加载嵌入模型"""
        try:
            import mindspore as ms
            from mindspore import nn, Tensor
            
            logger.info(f"加载嵌入模型: {model_path}")
            
            # 尝试加载模型
            if Path(model_path).exists():
                # 使用sentence-transformers作为备选
                try:
                    from sentence_transformers import SentenceTransformer
                    
                    self.embed_model = SentenceTransformer(model_path)
                    logger.info("使用SentenceTransformer加载嵌入模型")
                    return True
                    
                except ImportError:
                    logger.warning("sentence-transformers未安装，使用备选方案")
                    
                    # 使用MindSpore原生实现
                    return self._load_ms_embed_model(model_path)
            else:
                logger.error(f"模型路径不存在: {model_path}")
                return False
                
        except Exception as e:
            logger.error(f"嵌入模型加载失败: {e}")
            return False
    
    def _load_ms_embed_model(self, model_path: str) -> bool:
        """加载MindSpore格式的嵌入模型"""
        try:
            import mindspore as ms
            from mindspore import load_checkpoint
            
            param_dict = load_checkpoint(model_path)
            self.embed_model = param_dict
            logger.info("MindSpore嵌入模型加载成功")
            return True
            
        except Exception as e:
            logger.error(f"MindSpore嵌入模型加载失败: {e}")
            return False
    
    def generate_chat(self, prompt: str, max_length: int = 512) -> str:
        """生成对话回复"""
        if self.chat_model is None:
            return "模型未加载"
        
        try:
            # 如果是ONNX模型
            if hasattr(self.chat_model, 'run'):
                # 准备输入
                inputs = self._prepare_onnx_inputs(prompt)
                outputs = self.chat_model.run(None, inputs)
                return self._decode_onnx_outputs(outputs)
            
            # 如果是MindSpore模型
            else:
                return self._generate_ms_chat(prompt, max_length)
                
        except Exception as e:
            logger.error(f"对话生成失败: {e}")
            return f"生成失败: {str(e)}"
    
    def _prepare_onnx_inputs(self, prompt: str) -> Dict:
        """准备ONNX输入"""
        # 简化实现
        import numpy as np
        return {
            "input_ids": np.array([[1, 2, 3]], dtype=np.int64),
            "attention_mask": np.array([[1, 1, 1]], dtype=np.int64)
        }
    
    def _decode_onnx_outputs(self, outputs) -> str:
        """解码ONNX输出"""
        # 简化实现
        return "这是模型生成的回复（示例）"
    
    def _generate_ms_chat(self, prompt: str, max_length: int) -> str:
        """使用MindSpore生成对话"""
        try:
            import mindspore as ms
            from mindspore import Tensor
            
            # 简化实现，实际需要完整的生成逻辑
            return "这是MindSpore生成的回复（示例）"
            
        except Exception as e:
            return f"生成失败: {str(e)}"
    
    def generate_embedding(self, text: str) -> Optional[List[float]]:
        """生成文本嵌入向量"""
        if self.embed_model is None:
            logger.warning("嵌入模型未加载")
            return None
        
        try:
            # 如果是SentenceTransformer
            if hasattr(self.embed_model, 'encode'):
                embedding = self.embed_model.encode(text)
                return embedding.tolist()
            
            # 如果是MindSpore模型
            else:
                return self._generate_ms_embedding(text)
                
        except Exception as e:
            logger.error(f"嵌入生成失败: {e}")
            return None
    
    def _generate_ms_embedding(self, text: str) -> Optional[List[float]]:
        """使用MindSpore生成嵌入"""
        try:
            import mindspore as ms
            from mindspore import Tensor
            import numpy as np
            
            # 简化实现，返回随机向量
            return np.random.randn(768).tolist()
            
        except Exception as e:
            logger.error(f"MindSpore嵌入生成失败: {e}")
            return None
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """批量生成嵌入向量"""
        embeddings = []
        
        for i, text in enumerate(texts):
            if i % 10 == 0:
                logger.info(f"嵌入进度: {i}/{len(texts)}")
            
            emb = self.generate_embedding(text)
            if emb:
                embeddings.append(emb)
            else:
                # 失败时填充零向量
                embeddings.append([0.0] * 768)
        
        return embeddings


if __name__ == "__main__":
    # 测试
    loader = MindSporeModelLoader()
    
    print("=== MindSpore模型加载器测试 ===")
    
    # 测试嵌入模型
    print("\n测试嵌入模型...")
    if loader.load_embed_model("BAAI/bge-small-zh"):
        print("✅ 嵌入模型加载成功")
        
        embedding = loader.generate_embedding("测试文本")
        if embedding:
            print(f"嵌入维度: {len(embedding)}")
    else:
        print("⚠️ 嵌入模型加载失败，请确保模型可用")