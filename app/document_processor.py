#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文档处理器 - 支持多格式文档加载和分块
与CPU版本共用，但支持NPU加速OCR
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Document:
    """文档数据类"""
    content: str
    source: str
    page: int = 0
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class DocumentProcessor:
    """文档处理器"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50, use_npu: bool = False):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.use_npu = use_npu
        self.supported_formats = ['.pdf', '.txt', '.docx', '.xlsx', '.png', '.jpg', '.jpeg']
    
    def load_document(self, file_path: str) -> List[Document]:
        """加载单个文档"""
        path = Path(file_path)
        
        if not path.exists():
            logger.error(f"文件不存在: {file_path}")
            return []
        
        suffix = path.suffix.lower()
        
        if suffix == '.pdf':
            return self._load_pdf(file_path)
        elif suffix == '.txt':
            return self._load_txt(file_path)
        elif suffix == '.docx':
            return self._load_docx(file_path)
        elif suffix == '.xlsx':
            return self._load_xlsx(file_path)
        elif suffix in ['.png', '.jpg', '.jpeg']:
            return self._load_image(file_path)
        else:
            logger.warning(f"不支持的格式: {suffix}")
            return []
    
    def _load_pdf(self, file_path: str) -> List[Document]:
        """加载PDF文档"""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.error("请安装PyMuPDF: pip install pymupdf")
            return []
        
        documents = []
        try:
            doc = fitz.open(file_path)
            for page_num, page in enumerate(doc):
                text = page.get_text()
                if text.strip():
                    chunks = self._chunk_text(text)
                    for i, chunk in enumerate(chunks):
                        documents.append(Document(
                            content=chunk,
                            source=file_path,
                            page=page_num,
                            metadata={
                                "type": "pdf",
                                "chunk_id": i,
                                "total_pages": len(doc)
                            }
                        ))
            doc.close()
        except Exception as e:
            logger.error(f"PDF加载失败: {e}")
        
        return documents
    
    def _load_txt(self, file_path: str) -> List[Document]:
        """加载TXT文档"""
        documents = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            chunks = self._chunk_text(text)
            for i, chunk in enumerate(chunks):
                documents.append(Document(
                    content=chunk,
                    source=file_path,
                    page=0,
                    metadata={"type": "txt", "chunk_id": i}
                ))
        except Exception as e:
            logger.error(f"TXT加载失败: {e}")
        
        return documents
    
    def _load_docx(self, file_path: str) -> List[Document]:
        """加载DOCX文档"""
        try:
            from docx import Document as DocxDocument
        except ImportError:
            logger.error("请安装python-docx: pip install python-docx")
            return []
        
        documents = []
        try:
            doc = DocxDocument(file_path)
            text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
            
            chunks = self._chunk_text(text)
            for i, chunk in enumerate(chunks):
                documents.append(Document(
                    content=chunk,
                    source=file_path,
                    page=0,
                    metadata={"type": "docx", "chunk_id": i}
                ))
        except Exception as e:
            logger.error(f"DOCX加载失败: {e}")
        
        return documents
    
    def _load_xlsx(self, file_path: str) -> List[Document]:
        """加载XLSX文档"""
        try:
            import pandas as pd
        except ImportError:
            logger.error("请安装pandas: pip install pandas openpyxl")
            return []
        
        documents = []
        try:
            df = pd.read_excel(file_path)
            text = df.to_string(index=False)
            
            chunks = self._chunk_text(text)
            for i, chunk in enumerate(chunks):
                documents.append(Document(
                    content=chunk,
                    source=file_path,
                    page=0,
                    metadata={
                        "type": "xlsx",
                        "chunk_id": i,
                        "rows": len(df),
                        "cols": len(df.columns)
                    }
                ))
        except Exception as e:
            logger.error(f"XLSX加载失败: {e}")
        
        return documents
    
    def _load_image(self, file_path: str) -> List[Document]:
        """加载图片（OCR识别）"""
        documents = []
        
        try:
            # 尝试使用华为OCR服务或本地OCR
            text = self._ocr_image(file_path)
            
            if text and text.strip():
                chunks = self._chunk_text(text)
                for i, chunk in enumerate(chunks):
                    documents.append(Document(
                        content=chunk,
                        source=file_path,
                        page=0,
                        metadata={
                            "type": "image",
                            "chunk_id": i,
                            "ocr": True
                        }
                    ))
            else:
                documents.append(Document(
                    content=f"[图片: {Path(file_path).name}]",
                    source=file_path,
                    page=0,
                    metadata={"type": "image", "ocr": False}
                ))
                
        except Exception as e:
            logger.error(f"图片OCR失败: {e}")
        
        return documents
    
    def _ocr_image(self, file_path: str) -> Optional[str]:
        """OCR识别图片"""
        # 优先使用华为云OCR（支持NPU加速）
        try:
            # 这里可以接入华为云OCR API
            # 暂时使用tesseract
            import pytesseract
            from PIL import Image
            
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image, lang='chi_sim+eng')
            return text
            
        except ImportError:
            logger.warning("pytesseract未安装，跳过OCR")
            return None
        except Exception as e:
            logger.error(f"OCR失败: {e}")
            return None
    
    def _chunk_text(self, text: str) -> List[str]:
        """文本分块"""
        if not text.strip():
            return []
        
        words = list(text)
        chunks = []
        
        start = 0
        while start < len(words):
            end = start + self.chunk_size
            chunk = "".join(words[start:end])
            if chunk.strip():
                chunks.append(chunk.strip())
            start = end - self.chunk_overlap
        
        return chunks
    
    def load_directory(self, dir_path: str) -> List[Document]:
        """加载目录下所有文档"""
        all_docs = []
        dir_path = Path(dir_path)
        
        if not dir_path.exists():
            logger.error(f"目录不存在: {dir_path}")
            return all_docs
        
        for file_path in dir_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_formats:
                logger.info(f"加载文档: {file_path.name}")
                docs = self.load_document(str(file_path))
                all_docs.extend(docs)
        
        logger.info(f"共加载 {len(all_docs)} 个文档块")
        return all_docs


if __name__ == "__main__":
    # 测试
    processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
    print(f"支持格式: {processor.supported_formats}")