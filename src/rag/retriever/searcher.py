import torch
from typing import List, Optional
from FlagEmbedding import BGEM3FlagModel
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import qdrant_client
from qdrant_client import models
import logging

from src.utils.config_loader import load_config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class RetrievedNode:
    """Compatibility wrapper for reranking and block aggregation."""
    def __init__(self, point):
        self.node = self
        self.node_id = str(point.id)
        self.score = getattr(point, "score", None)
        payload = point.payload or {}
        self.metadata = {k: v for k, v in payload.items() if k != "text"}
        self._content = payload.get("text", "")

    def get_content(self) -> str:
        return self._content


class QdrantRetriever:
    def __init__(self, config: dict):
        """
        config 应包含 retriever相关配置
        """
        self.collection_name=config.get("collection_name","math_rag_hybrid")
        self.top_k=config.get("top_k", 20)

        Data_cfg=config.get("Database",{})
        self.host=Data_cfg.get("host","localhost")
        self.port=Data_cfg.get("port",6333)
        

        embed_cfg = config["embedding_model"]
        self.device=embed_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.model_path=embed_cfg["model_path"]
        self.embed_batch_size=embed_cfg.get("embed_batch_size", 1)
        self.sparse_model = BGEM3FlagModel(
            self.model_path,
            use_fp16=embed_cfg.get("use_fp16", False),
            device=self.device
        )
        return
        
        # 初始化全局 embedding 模型
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=self.model_path,
            device=self.device,
            embed_batch_size=self.embed_batch_size,
            query_instruction="为数学查询检索相关文档："  # 可根据需要调整
        )
        Settings.llm = None

    def _bge_m3_sparse_encoder(self, texts: List[str]):
        output = self.sparse_model.encode(
            texts,
            return_dense=False,
            return_sparse=True
        )
        lexical_weights = output["lexical_weights"]
        if isinstance(lexical_weights, dict):
            lexical_weights = [lexical_weights]

        sparse_indices = []
        sparse_values = []
        for weights in lexical_weights:
            sparse_indices.append([int(k) for k in weights.keys()])
            sparse_values.append([float(v) for v in weights.values()])

        return sparse_indices, sparse_values

    def _get_retriever(self, collection_name=None, hybrid: bool = True, top_k: int = 20):
        """
        构建并返回一个 retriever 对象
        :param collection_name: Qdrant 中的集合名
        :param hybrid: 是否启用混合检索（稠密+稀疏）
        :param top_k: 召回数量
        """
        if collection_name is None:
            collection_name = self.collection_name
        client = qdrant_client.QdrantClient(
            host=self.host,
            port=self.port
        )
        vector_store = QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            enable_hybrid=hybrid,
            sparse_doc_fn=self._bge_m3_sparse_encoder if hybrid else None,
            sparse_query_fn=self._bge_m3_sparse_encoder if hybrid else None
        )
        index = VectorStoreIndex.from_vector_store(vector_store)
        retriever = index.as_retriever(
            similarity_top_k=self.top_k,
            vector_store_query_mode="hybrid" if hybrid else "default",
            alpha=0.5
        )
        return retriever

    def _encode_query(self, query: str):
        output = self.sparse_model.encode(
            [query],
            return_dense=True,
            return_sparse=True
        )
        dense = output["dense_vecs"][0]
        if hasattr(dense, "tolist"):
            dense = dense.tolist()

        lexical_weights = output["lexical_weights"]
        if isinstance(lexical_weights, list):
            lexical_weights = lexical_weights[0]
        sparse = models.SparseVector(
            indices=[int(k) for k in lexical_weights.keys()],
            values=[float(v) for v in lexical_weights.values()]
        )
        return dense, sparse

    def retrieve(self, query: str, collection_name=None, hybrid: bool = True, top_k: int = 20) -> List:
        """
        执行检索，返回节点列表 (llama_index 的 NodeWithScore 对象)
        """
        collection_name = collection_name or self.collection_name
        limit = top_k or self.top_k
        dense, sparse = self._encode_query(query)
        q_client = qdrant_client.QdrantClient(host=self.host, port=self.port)

        if hybrid:
            response = q_client.query_points(
                collection_name=collection_name,
                prefetch=[
                    models.Prefetch(query=dense, using="text-dense", limit=limit),
                    models.Prefetch(query=sparse, using="text-sparse-new", limit=limit),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True
            )
        else:
            response = q_client.query_points(
                collection_name=collection_name,
                query=dense,
                using="text-dense",
                limit=limit,
                with_payload=True
            )

        points = response.points if hasattr(response, "points") else response
        return [RetrievedNode(point) for point in points]

if __name__ == '__main__':
    config=load_config()
    retriever=config.get("retriever")
    a=QdrantRetriever(config=retriever)
    a.retrieve(query="例1 解方程 $x^4 + 1 = 0$", collection_name=retriever.get("collection_name"))
    print(a)
