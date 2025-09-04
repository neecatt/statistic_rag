from src.embedder import Embedder
from src.retriever import Retriever
from src.generator import Generator

class RAGPipeline:
    def __init__(self, data_path):
        self.embedder = Embedder()
        self.retriever = Retriever(data_path, self.embedder)
        self.generator = Generator()

    def run(self, query):
        """Run the full RAG pipeline."""
        retrieved_chunks = self.retriever.retrieve(query)
        context = "\n\n".join(retrieved_chunks)
        # Strong Azerbaijani-only instruction and strict grounding to context
        prompt = f"""
Sən məlumatlandırıcı köməkçisən. Yalnız Azərbaycan dilində cavab ver. Başqa dildə yazma.

Kontekst:
{context}

Sual:
{query}

Tələblər:
- Cavabı yalnız kontekstdən çıxar.
- Kontekstdə cavab yoxdursa, "Cavab tapa bilmədim." yaz.
- Qısa və dəqiq cavab ver.
"""
        return self.generator.generate(prompt)