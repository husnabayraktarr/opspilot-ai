
from pathlib import Path
import chromadb
import ollama
import json

ROOT = Path(__file__).resolve().parents[2]

VECTOR_DB = ROOT / "data/vector_db"

EMBED_MODEL = "nomic-embed-text"


def search_knowledge(query, top_k=4):

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB)
    )

    collection = client.get_collection(
        name="business_knowledge"
    )

    if collection.count() == 0:
        return []

    response = ollama.embed(
        model=EMBED_MODEL,
        input="search_query: " + query
    )

    results = collection.query(
        query_embeddings=response.embeddings,
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    evidence = []

    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        evidence.append({
            "content": text,
            "source": metadata["source"],
            "chunk_id": metadata["chunk_id"],
            "distance": round(float(distance), 4),
            "data_source": metadata["data_source"]
        })

    return evidence


if __name__ == "__main__":

    while True:

        question = input("\nSearch: ")

        if question.lower() == "exit":
            break

        results = search_knowledge(question)

        print(json.dumps(
            results,
            indent=2
        ))
