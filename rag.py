"""Step 4: retrieval + generation."""
import chromadb
import ollama
from sentence_transformers import SentenceTransformer

import config

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided context. "
    "If the answer is not in the context, say: \"I couldn't find that in the documents.\" "
    "Be concise. Mention the source file name when relevant."
)


class RAGPipeline:
    def __init__(self):
        self.embedder = SentenceTransformer(config.EMBED_MODEL)
        client = chromadb.PersistentClient(path=str(config.DB_DIR))
        self.collection = client.get_collection(config.COLLECTION_NAME)

    def retrieve(self, question: str, k: int = config.TOP_K) -> list[dict]:
        q_emb = self.embedder.encode([question], normalize_embeddings=True).tolist()
        res = self.collection.query(query_embeddings=q_emb, n_results=k)
        return [
            {
                "text": doc,
                "source": meta["source"],
                "page": meta["page"],
                "score": round(1 - dist, 3),  # cosine similarity
            }
            for doc, meta, dist in zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]

    @staticmethod
    def build_prompt(question: str, chunks: list[dict]) -> str:
        context = "\n\n".join(
            f"[Source: {c['source']}, page {c['page']}]\n{c['text']}" for c in chunks
        )
        return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

    def _messages(self, question, chunks):
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self.build_prompt(question, chunks)},
        ]

    def answer(self, question: str, k: int = config.TOP_K) -> dict:
        chunks = self.retrieve(question, k)
        resp = ollama.chat(
            model=config.LLM_MODEL,
            messages=self._messages(question, chunks),
            options={"temperature": config.TEMPERATURE},
        )
        return {"answer": resp["message"]["content"], "sources": chunks}

    def answer_stream(self, question: str, k: int = config.TOP_K):
        """Returns (token_generator, chunks) for streaming UIs."""
        chunks = self.retrieve(question, k)
        stream = ollama.chat(
            model=config.LLM_MODEL,
            messages=self._messages(question, chunks),
            options={"temperature": config.TEMPERATURE},
            stream=True,
        )
        tokens = (part["message"]["content"] for part in stream)
        return tokens, chunks