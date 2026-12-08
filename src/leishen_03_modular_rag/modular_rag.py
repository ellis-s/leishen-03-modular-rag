
'''
思路：
1. rag的离线功能: 支持把文档上传到向量库中
2. rag的在线功能:检索生成。
'''


# 模块化RAG-程序主入口
from pathlib import Path

from leishen_03_modular_rag.generator import Generator
from leishen_03_modular_rag.indexer import Indexer
from leishen_03_modular_rag.post_processor import PostProcessor
from leishen_03_modular_rag.query_processor import QueryProcessor
from leishen_03_modular_rag.retriever import Retriever


class ModularRAG:
  def __init__(self):
    # 索引
    self.indexer = Indexer()

    # 检索前处理
    self.query_processor = QueryProcessor()

    # 检索后处理
    self.post_processor = PostProcessor()

    # 内容生成器
    self.generator = Generator()

    # 检索器
    self.retriever = None

    self.index = self.indexer.load_index()
    if self.index:
      self.retriever = Retriever(index = self.index)


  def upload_documents(self, file: Path):
    # 上传文档到向量库
    index = self.indexer.index_documents(file)
    self.retriever = Retriever(index = index)

  def query(self, query:str, history: list[dict] = None) -> str:
    # 处理查询
    query = self.query_processor.process(query, history)
    # 检索
    nodes = self.retriever.retrieve(query)
    # 生成答案
    answer = self.generator.generate_with_sources(query, nodes)
    return answer