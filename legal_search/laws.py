from pathlib import Path

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "Data_folder" / "processed"


def load_law_data():
    chunks = pd.read_json(
        PROCESSED_DIR / "laws_e5_small_chunks.jsonl",
        lines=True,
    )
    embeddings = np.load(
        PROCESSED_DIR / "laws_e5_small_embeddings.npy",
        mmap_mode="r",
    )

    if len(chunks) != len(embeddings):
        raise ValueError("Kanun parçası ve vektör sayıları uyuşmuyor.")

    return chunks, embeddings


def search_laws(query: str, chunks, embeddings, model, top_k: int = 5) -> list[dict]:
    query = query.strip()
    if not query:
        return []
    if top_k < 1:
        raise ValueError("top_k en az 1 olmalı.")

    query_vector = model.encode(
        [f"query: {query}"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]

    scores = embeddings @ query_vector
    ranked_positions = np.argsort(-scores, kind="stable")

    results = []
    seen = set()

    for position in ranked_positions:
        citation = chunks.iloc[position]["citation"]
        if citation in seen:
            continue

        seen.add(citation)
        results.append({
            "citation": citation,
            "score": float(scores[position]),
            "text": str(chunks.iloc[position]["passage"]),
        })

        if len(results) == top_k:
            break

    return results


if __name__ == "__main__":
    chunks, embeddings = load_law_data()
    model = SentenceTransformer("intfloat/multilingual-e5-small")

    results = search_laws(
        "Vertrag übereinstimmende Willensäusserung",
        chunks,
        embeddings,
        model,
        top_k=3,
    )

    for result in results:
        print(f"{result['citation']} | E5 puanı: {result['score']:.4f}")