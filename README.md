# 🦫 RAG知识库系统 - 华为昇思NPU版

**版本**: v1.0-NPU  
**平台**: Windows 11  
**特性**: 昇腾NPU加速 | MindSpore框架

---

## ✨ 功能特性

- 🚀 **NPU加速**: 华为昇腾NPU推理加速
- 🧠 **MindSpore**: 华为深度学习框架
- 📄 **多格式支持**: PDF, TXT, DOCX, XLSX
- 🔍 **向量检索**: FAISS语义搜索
- 💬 **智能对话**: 本地LLM + 知识库
- ⚙️ **全参数化**: 禁止硬编码

---

## 📦 快速开始

### 1. 环境要求

| 项目 | 要求 |
|------|------|
| Python | 3.10+ |
| NPU | 华为昇腾 (可选) |
| 内存 | 8GB+ |

### 2. 安装CANN

```bash
# 下载地址
https://www.hiascend.com/software/cann
```

### 3. 一键安装

双击 `install.bat`

### 4. 启动服务

双击 `start.bat`

### 5. 访问界面

浏览器打开: http://localhost:7860

---

## 🔧 配置说明

编辑 `config/settings.ini`:

```ini
[mindspore]
mode = GRAPH
device_target = Ascend
device_id = 0

[npu]
precision_mode = allow_mix_precision

[model]
model_precision = fp16
```

---

## 📁 目录结构

```
rag-knowledge-system-npu/
├── app/
│   ├── main.py              # 主程序
│   ├── config.py            # 配置管理
│   ├── npu_manager.py       # NPU设备管理
│   ├── model_loader.py      # MindSpore模型
│   ├── document_processor.py # 文档处理
│   └── vector_store.py      # 向量存储
├── config/
│   └── settings.ini         # 配置文件
├── models/                  # 模型目录
├── data/
│   ├── docs/                # 文档存储
│   └── index/               # 向量索引
├── docs/
│   └── 开发教程.md          # 开发教程
├── install.bat              # 安装脚本
├── start.bat                # 启动脚本
└── requirements.txt         # 依赖列表
```

---

## 🔬 技术栈

| 组件 | 技术 |
|------|------|
| Web框架 | Gradio 5.x |
| 深度学习 | MindSpore 2.3+ |
| 硬件加速 | 华为昇腾NPU |
| 向量存储 | FAISS CPU |
| 嵌入模型 | BGE-small-zh |

---

## ❓ 常见问题

### Q: 没有NPU可以使用吗？
可以使用，系统自动降级到CPU模式

### Q: MindSpore安装失败？
确保Python版本为3.10，使用清华镜像

---

## 📚 参考资料

- [MindSpore官网](https://www.mindspore.cn/)
- [昇腾社区](https://www.hiascend.com/)
- [CANN文档](https://www.hiascend.com/document)

---

🦫 海狸 | 靠得住、能干事、在状态
---
**Author**: timo.cao (miscdd@163.com)
**Generator**: 大帅教练系统/dashuai coach
