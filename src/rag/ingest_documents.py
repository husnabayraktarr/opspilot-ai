
from pathlib import Path
import chromadb
import ollama

ROOT = Path(__file__).resolve().parents[2]

DOCS_DIR = ROOT / "docs/knowledge_base"
VECTOR_DB = ROOT / "data/vector_db"

EMBED_MODEL = "nomic-embed-text"


def chunk_document(text):

    paragraphs = text.split("\n\n")

    return [
        paragraph.strip()
        for paragraph in paragraphs
        if paragraph.strip()
    ]


def ingest_documents():

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB)
    )

    collection = client.get_or_create_collection(
        name="business_knowledge",
        metadata={"hnsw:space": "cosine"}
    )

    total_chunks = 0

    for file in sorted(DOCS_DIR.glob("*.txt")):

        text = file.read_text(encoding="utf-8")

        chunks = chunk_document(text)

        if not chunks:
            continue

        response = ollama.embed(
            model=EMBED_MODEL,
            input=[
                "search_document: " + chunk
                for chunk in chunks
            ]
        )

        embeddings = response.embeddings

        ids = [
            f"{file.stem}_{i}"
            for i in range(len(chunks))
        ]

        metadata = [
            {
                "source": file.name,
                "chunk_id": i,
                "data_source": "synthetic"
            }
            for i in range(len(chunks))
        ]

        # Remove previous chunks for this document
        collection.delete(
            where={"source": file.name}
        )

        collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadata
        )

        total_chunks += len(chunks)

        print(
            f"{file.name}: "
            f"{len(chunks)} chunks indexed"
        )

    print("\nDocument ingestion completed.")
    print(f"Chunks processed: {total_chunks}")
    print(f"Vector records: {collection.count()}")


if __name__ == "__main__":
    ingest_documents()
