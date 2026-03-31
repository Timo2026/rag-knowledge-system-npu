#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG知识库系统 - 主应用 (华为昇思NPU版)
Gradio Web界面
"""

import os
import sys
import logging
from pathlib import Path
from typing import List

# 添加路径
sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr

from config import config, init_mindspore
from document_processor import DocumentProcessor
from vector_store import VectorStoreNPU
from model_loader import MindSporeModelLoader
from npu_manager import npu_manager

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RAGSystemNPU:
    """RAG知识库系统（NPU版）"""
    
    def __init__(self):
        # 初始化NPU
        self.npu_available = npu_manager.initialize()
        
        if self.npu_available:
            devices = npu_manager.list_devices()
            logger.info(f"发现 {len(devices)} 个NPU设备")
        
        # 初始化MindSpore
        self.ms_available = init_mindspore(config)
        
        # 初始化组件
        self.doc_processor = DocumentProcessor(
            chunk_size=config.chunking.chunk_size,
            chunk_overlap=config.chunking.chunk_overlap,
            use_npu=config.vector_store.enable_npu_acceleration
        )
        
        self.vector_store = VectorStoreNPU(
            index_path=config.vector_store.index_path,
            use_npu=config.vector_store.enable_npu_acceleration
        )
        
        self.model_loader = MindSporeModelLoader(
            device_id=config.mindspore.device_id
        )
        
        # 确保目录存在
        Path(config.vector_store.docs_path).mkdir(parents=True, exist_ok=True)
        Path(config.vector_store.index_path).mkdir(parents=True, exist_ok=True)
        
        # 加载已有索引
        self.vector_store.load()
        
        # 加载模型
        self._load_models()
    
    def _load_models(self):
        """加载模型"""
        # 加载嵌入模型
        embed_model = os.getenv("EMBED_MODEL_PATH", config.model.embed_model_path)
        
        # 优先使用预下载的模型
        if Path(embed_model).exists():
            self.model_loader.load_embed_model(embed_model)
        else:
            # 使用sentence-transformers默认模型
            self.model_loader.load_embed_model("BAAI/bge-small-zh")
    
    def check_status(self) -> str:
        """检查系统状态"""
        status = []
        
        # NPU状态
        if self.npu_available:
            devices = npu_manager.list_devices()
            status.append(f"✅ NPU设备: {len(devices)}个")
            if devices:
                device_info = npu_manager.get_device_status(0)
                if device_info:
                    status.append(f"   内存: {device_info['total_memory_gb']:.1f}GB")
        else:
            status.append("⚠️ NPU不可用，使用CPU模式")
        
        # MindSpore状态
        if self.ms_available:
            status.append(f"✅ MindSpore: {config.mindspore.device_target}")
        else:
            status.append("⚠️ MindSpore未初始化")
        
        # 向量库状态
        stats = self.vector_store.get_stats()
        if stats['has_index']:
            status.append(f"✅ 向量库: {stats['doc_count']}个文档块")
        else:
            status.append("⚠️ 向量库为空，请上传文档")
        
        return "\n".join(status)
    
    def upload_documents(self, files: List[str]) -> str:
        """上传并处理文档"""
        if not files:
            return "❌ 没有选择文件"
        
        all_docs = []
        for file_path in files:
            if file_path:
                logger.info(f"处理文件: {file_path}")
                docs = self.doc_processor.load_document(file_path)
                all_docs.extend(docs)
        
        if not all_docs:
            return "❌ 没有有效文档被处理"
        
        # 生成嵌入向量
        logger.info(f"生成 {len(all_docs)} 个文档块的嵌入向量...")
        
        embeddings = self.model_loader.generate_embeddings_batch(
            [doc.content for doc in all_docs]
        )
        
        # 构建索引
        self.vector_store.build_index(all_docs, embeddings)
        
        # 保存索引
        self.vector_store.save()
        
        return f"✅ 成功处理 {len(all_docs)} 个文档块 (NPU: {'启用' if self.npu_available else '未启用'})"
    
    def chat(self, message: str, history: List) -> str:
        """对话功能"""
        if not message.strip():
            return ""
        
        # 检查向量库
        if not self.vector_store.get_stats()['has_index']:
            # 没有知识库时直接对话
            return self.model_loader.generate_chat(message)
        
        # 生成查询向量
        query_embedding = self.model_loader.generate_embedding(message)
        
        if not query_embedding:
            return "❌ 无法生成查询向量"
        
        # 检索相关文档
        results = self.vector_store.search(
            query_embedding,
            top_k=config.retrieval.top_k
        )
        
        # 构建上下文
        context = "\n\n".join([
            f"[来源: {r.source}]\n{r.content}"
            for r in results if r.score > config.retrieval.similarity_threshold
        ])
        
        # RAG对话
        if context:
            full_prompt = f"参考信息：\n{context}\n\n问题：{message}\n\n请基于参考信息回答："
        else:
            full_prompt = message
        
        response = self.model_loader.generate_chat(full_prompt)
        
        # 添加来源信息
        if results:
            sources = list(set([r.source for r in results[:3]]))
            response += f"\n\n📚 参考来源: {', '.join([Path(s).name for s in sources])}"
        
        return response
    
    def clear_index(self) -> str:
        """清空向量库"""
        import shutil
        
        index_path = Path(config.vector_store.index_path)
        
        if index_path.exists():
            shutil.rmtree(index_path)
            index_path.mkdir(parents=True, exist_ok=True)
        
        self.vector_store = VectorStoreNPU(
            index_path=config.vector_store.index_path,
            use_npu=config.vector_store.enable_npu_acceleration
        )
        
        return "✅ 向量库已清空"


# 创建Gradio界面
def create_ui() -> gr.Blocks:
    """创建Gradio界面"""
    
    rag = RAGSystemNPU()
    
    with gr.Blocks(
        title=config.ui.title,
        theme=gr.themes.Soft() if config.ui.theme == "light" else gr.themes.Dark()
    ) as app:
        
        gr.Markdown(f"""
        # {config.ui.title}
        {config.ui.description}
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📄 文档管理")
                
                status_output = gr.Textbox(
                    label="系统状态",
                    value=rag.check_status(),
                    lines=6,
                    interactive=False
                )
                
                refresh_btn = gr.Button("🔄 刷新状态", variant="secondary")
                refresh_btn.click(
                    fn=rag.check_status,
                    outputs=status_output
                )
                
                gr.Markdown("---")
                
                file_upload = gr.File(
                    label="上传文档",
                    file_count="multiple",
                    file_types=[".pdf", ".txt", ".docx", ".xlsx", ".png", ".jpg"]
                )
                
                upload_btn = gr.Button("📤 上传并建立索引", variant="primary")
                upload_output = gr.Textbox(label="处理结果", lines=2)
                
                upload_btn.click(
                    fn=rag.upload_documents,
                    inputs=file_upload,
                    outputs=upload_output
                )
                
                gr.Markdown("---")
                
                clear_btn = gr.Button("🗑️ 清空知识库", variant="stop")
                clear_output = gr.Textbox(label="结果", lines=1)
                
                clear_btn.click(
                    fn=rag.clear_index,
                    outputs=clear_output
                )
            
            with gr.Column(scale=2):
                gr.Markdown("### 💬 智能问答")
                
                chatbot = gr.Chatbot(
                    label="对话",
                    height=500,
                    show_label=False
                )
                
                with gr.Row():
                    msg_input = gr.Textbox(
                        label="输入问题",
                        placeholder="请输入您的问题...",
                        scale=9
                    )
                    submit_btn = gr.Button("发送", variant="primary", scale=1)
                
                def respond(message, history):
                    response = rag.chat(message, history)
                    history.append((message, response))
                    return "", history
                
                msg_input.submit(
                    fn=respond,
                    inputs=[msg_input, chatbot],
                    outputs=[msg_input, chatbot]
                )
                
                submit_btn.click(
                    fn=respond,
                    inputs=[msg_input, chatbot],
                    outputs=[msg_input, chatbot]
                )
        
        gr.Markdown("""
        ---
        🦫 RAG知识库系统 v1.0-NPU | 华为昇思 + MindSpore
        """)
    
    return app


if __name__ == "__main__":
    app = create_ui()
    app.launch(
        server_name=config.server.host,
        server_port=config.server.port,
        share=False
    )