import chromadb
from sentence_transformers import SentenceTransformer
import config


class Retriever:
    def __init__(self):
        # Force local loading. Fails fast if the model wasn't pre-downloaded.
        self.embedder = SentenceTransformer(
            config.EMBEDDING_MODEL,
            cache_folder=None,  # Uses default HF cache
        )
        self.chroma_client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
        self.collection = self.chroma_client.get_or_create_collection(
            name="legal_docs_togo", metadata={"hnsw:space": "cosine"}
        )

    def is_empty(self) -> bool:
        return self.collection.count() == 0

    def index_documents(self, chunks: list[str]):
        embeddings = self.embedder.encode(chunks).tolist()
        ids = [f"doc_chunk_{i}" for i in range(len(chunks))]

        self.collection.add(ids=ids, embeddings=embeddings, documents=chunks)

    def retrieve(self, query: str, top_k: int = config.TOP_K_RESULTS) -> list[str]:
        query_embedding = self.embedder.encode([query]).tolist()
        results = self.collection.query(
            query_embeddings=query_embedding, n_results=top_k
        )
        return results["documents"][0]
