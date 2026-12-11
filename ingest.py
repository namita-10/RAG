import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

import config
from loader import load_documents


def chunk_documents(docs: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for doc in docs:
        for j, piece in enumerate(splitter.split_text(doc["text"])):
            chunks.append({
                "id": f"{doc['source']}-p{doc['page']}-c{j}",
                "text": piece,
                "source": doc["source"],
                "page": doc["page"],
            })
    return chunks


def build_index() -> int:
    docs = load_documents(config.DATA_DIR)
    if not docs:
        raise SystemExit(f"No documents found in {config.DATA_DIR}. Add PDFs/.txt files first.")

    chunks = chunk_documents(docs)
    print(f"Loaded {len(docs)} pages -> {len(chunks)} chunks")

    model = SentenceTransformer(config.EMBED_MODEL)
    embeddings = model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    try:
        client.delete_collection(config.COLLECTION_NAME)  # rebuild from scratch
    except Exception:
        pass
    collection = client.create_collection(
        config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
    )
    print(f"Stored {len(chunks)} chunks in {config.DB_DIR}")
    return len(chunks)


if __name__ == "__main__":
    build_index()