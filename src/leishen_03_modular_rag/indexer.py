from pathlib import Path

from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.schema import BaseNode
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.readers.file import UnstructuredReader
from llama_index.vector_stores.milvus import MilvusVectorStore

from leishen_03_modular_rag.config import Config


class Indexer:
  def __init__(self) -> None:
    Settings.llm = OpenAILike(
      model=Config.LLM_MODEL,
      api_base=Config.BASE_URL,
      api_key=Config.API_KEY,
      is_chat_model=True,
      is_function_calling_model=True,
      timeout=300
    )

    Settings.embed_model = OpenAILikeEmbedding(
      model_name=Config.EMBEDDING_MODEL,
      api_base=Config.BASE_URL,
      api_key=Config.API_KEY,
      timeout=300
    )

    # 向量数据库
    self.vector_store = MilvusVectorStore(
      uri=Config.MILVUS_URI,
      collection_name=Config.MILVUS_COLLECTION_NAME,
      dim=Config.MILVUS_DIM,
    )

    # 存储上下文
    self.storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
  
  # 加载文档
  def load_documents(self, file: Path) -> list[Document]:
    print('开始加载文档...')

    reader = UnstructuredReader()
    return reader.load_data(file)


  # 拆分文档
  def split_documents(self, documents: list[Document]) -> list[BaseNode]:
    print('开始拆分文档...')

    return MarkdownNodeParser().get_nodes_from_documents(documents, show_progress=True)

  # 构建索引: 把拆分后的段落，保存到向量库中
  def build_index(self, nodes: list[BaseNode]) -> None:
    print('开始构建索引...')
    index = VectorStoreIndex(
      nodes,
      storage_context=self.storage_context,
      show_progress=True
    )
    return index


  # 索引文档
  def index_documents(self, file: Path) -> None:
    documents = self.load_documents(file)
    nodes = self.split_documents(documents)
    index = self.build_index(nodes)

    return index

  # 加载已存在的索引
  def load_index(self) -> VectorStoreIndex:
    print('开始加载索引...')
    index = VectorStoreIndex.from_vector_store(self.vector_store,storage_context=self.storage_context)
    return index


# if __name__ == '__main__':
  # indexer = Indexer()
  # 第一步
  # indexer.index_documents(Path('docs/辰光Agent平台说明书.md'))

  # 第二步
  # index = indexer.load_index()
  # query_engine = index.as_query_engine()
  # response = query_engine.query('辰光Agent平台有哪些功能？')
  # print(response)