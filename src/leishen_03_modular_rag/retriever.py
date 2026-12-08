
from llama_index.core.indices.vector_store.base import VectorStoreIndex
from llama_index.core.retrievers import QueryFusionRetriever, VectorIndexRetriever

from leishen_03_modular_rag.config import Config
from leishen_03_modular_rag.indexer import Indexer


class Retriever:
    def __init__(self, index: VectorStoreIndex):
        self.index = index
        self.vector_retriever = VectorIndexRetriever(index, similarity_top_k=Config.TOP_K)


    # 普通检索
    def search(self, query: str):
      return self.vector_retriever.retrieve(query)

    # 混合检索
    def hybrid_search(self, query: str):
      query_fusion_retriever = QueryFusionRetriever(
        [self.vector_retriever],
        similarity_top_k=Config.TOP_K,
        num_queries=3,
        use_async=True,
        verbose=True,
      )
      return query_fusion_retriever.retrieve(query)
    
    def retrieve(self, query: dict, use_hybrid_search:bool = False):
      if use_hybrid_search:
        return self.hybrid_search(query["rewritten"])
      else:
        return self.search(query["rewritten"])

def test():
    indexer = Indexer()
    # 加载已存在的索引
    index = indexer.load_index()

    # 创建检索器
    retriever = Retriever(index = index)

    # 测试检索
    nodes = retriever.retrieve({"rewritten": "辰光Agent平台用了哪些技术"})

    print(f"检索 到 {len(nodes)} nodes \n {nodes}")

# test()