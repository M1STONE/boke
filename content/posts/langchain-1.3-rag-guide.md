---
title: "LangChain 1.3 完整 RAG 项目实现指南"
date: 2026-07-08
tags: ["LangChain", "RAG", "LLM", "AI"]
author: "stone"
---

# LangChain 1.3 完整 RAG 项目实现指南

## 一、概述

本文标准对LangChain 1.3版本的RAG(Retrieval-Augmented Generation)项目进行完整实现指导，包含从项目架构到实际部署的全流程。

## 二、项目架构设计

### 2.1 技术选型
- LangChain 1.3 (v0.1.3)
- Python 3.10+
- ChromaDB / FAISS (向量数据库)
- OpenAI Embeddings / HuggingFace Embeddings

### 2.2 目录结构
```
langchain-rag-project/
├── src/
│   ├── __init__.py
│   ├── loader.py      # 文档加载
│   ├── split.py       # 文本分割
│   ├── embed.py       # 向量生成
│   ├── retrieve.py    # 检索策略
│   └── generate.py    # 生成器
├── main.py
├── requirements.txt
└── .env.example
```

## 三、分步实现教程

### 3.1 环境搭建
```bash
pip install langchain langchain-openai langchain-community chromadb python-dotenv
```

### 3.2 文档加载和分割
```python
# src/loader.py
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_documents(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    return chunks
```

### 3.3 向量存储
```python
# src/embed.py
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

def create_vector_store(documents, persist_directory="./chroma_db"):
    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    vector_store.persist()
    return vector_store
```

## 四、三种检索策略

### 4.1 基础向量检索
```python
# src/retrieve.py
def base_retrieval(vector_store, query, k=3):
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    return retriever.get_relevant_documents(query)
```

### 4.2 混合检索
```python
from langchain.retrievers import BM25Retriever, EnsembleRetriever

def hybrid_retrieval(documents, vector_store, query, k=3):
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = k
    
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": k})
    
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5]
    )
    return ensemble_retriever.get_relevant_documents(query)
```

### 4.3 自查询检索
```python
from langchain.chains.query_constructor.base import AttributeInfo
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain_openai import ChatOpenAI

def self_query_retrieval(vector_store, query):
    metadata_field_info = [
        AttributeInfo(
            name="source",
            description="The document source path",
            type="string",
        ),
    ]
    
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    retriever = SelfQueryRetriever.from_llm(
        llm,
        vector_store,
        "Document about LangChain RAG",
        metadata_field_info,
        verbose=True
    )
    return retriever.get_relevant_documents(query)
```

## 五、性能优化和最佳实践

1. 使用语义分割替代简单字符分割
2. 对不同类型的文档使用不同的分割策略
3. 定期清理向量存储的过期数据
4. 使用软提示(Soft Prompting)优化生成质量

## 六、项目运行说明

### 6.1 环境变量
创建 `.env` 文件：
```
OPENAI_API_KEY=your-api-key
```

### 6.2 运行示例
```bash
python main.py
```

## 七、总结

通过本指南，我们完成了基于LangChain 1.3的完整RAG项目实现，包含三种不同的检索策略，并提供了性能优化的最佳实践。