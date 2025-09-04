import json
import chromadb
from chromadb.config import Settings
from src.embedder import Embedder

class Retriever:
    def __init__(self, data_path, embedder):
        self.embedder = embedder
        self.chunks = self._load_and_chunk(data_path)
        self.collection = self._build_index()

    def _load_and_chunk(self, data_path):
        """Load JSON and chunk into meaningful sections (e.g., by top-level keys)."""
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        chunks = []
        # Chunk by sections; convert to string representations
        for key, value in data.items():
            chunk_text = f"{key}: {json.dumps(value, ensure_ascii=False)}"
            chunks.append(chunk_text)
        # Further chunk nested lists/dicts if needed (e.g., split large sections)
        return chunks

    def _build_index(self):
        """Build in-memory ChromaDB collection from embedded chunks."""
        client = chromadb.Client(Settings(anonymized_telemetry=False))
        collection = client.create_collection(name="rag_collection")

        embeddings = self.embedder.embed(self.chunks)
        # Chroma expects list types
        embedding_list = embeddings.tolist()
        ids = [str(i) for i in range(len(self.chunks))]

        collection.add(
            ids=ids,
            documents=self.chunks,
            embeddings=embedding_list,
        )
        return collection

    def retrieve(self, query, top_k=3):
        """Retrieve top-k relevant chunks for a query."""
        query_emb = self.embedder.embed([query])[0].tolist()
        results = self.collection.query(query_embeddings=[query_emb], n_results=top_k)
        # results["documents"] is a list of lists (one per query)
        return results.get("documents", [[]])[0]