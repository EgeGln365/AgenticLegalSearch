import sqlite3
from contextlib import closing
from pathlib import Path
import re
import unicodedata

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "Data_folder" / "processed" / "courts_fts_full.sqlite"

def search_courts(query: str, top_k: int = 5) -> list[dict]:
    if top_k < 1:
        raise ValueError("top_k en az 1 olmalı.")

    query = unicodedata.normalize("NFC", query).lower()
    terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query)))

    if not terms:
        return []

    match_query = " OR ".join(f'"{term}"' for term in terms)

    results = []
    seen = set()

    db_uri = f"{DB_PATH.as_uri()}?mode=ro"

    with closing(sqlite3.connect(db_uri, uri=True)) as conn:
        cursor = conn.execute(
            """
            SELECT rowid, citation, rank, text
            FROM court_fts
            WHERE court_fts MATCH ?
            ORDER BY rank, rowid
            """,
            (match_query,),
        )

        for row_id, citation, score, text in cursor:
            # Aynı atıf için en yüksek sıralanan kaydı seç.
            if citation in seen:
                continue

            seen.add(citation)

            results.append({
                "row_id": row_id,
                "citation": citation,
                "bm25_score": float(score),
                "text": text,
                "preview": text[:350],
            })

            if len(results) == top_k:
                break

    return results


if __name__ == "__main__":
    results = search_courts(
        "Untersuchungshaft Kollusionsgefahr",
        top_k=3,
    )

    for item in results:
        print("\nAtıf:", item["citation"])
        print("Kayıt kimliği:", item["row_id"])
        print("BM25 puanı:", item["bm25_score"])
        print("Tam metin uzunluğu:", len(item["text"]))
        print("Önizleme:", item["preview"])