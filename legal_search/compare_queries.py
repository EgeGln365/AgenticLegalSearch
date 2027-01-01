import json
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer

from .laws import load_law_data, search_laws
from .courts import search_courts


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = (
    PROJECT_ROOT / "Data_folder" / "processed" / "error_analysis"
)


def main():
    baseline = json.loads(
        (REPORT_DIR / "val_001_baseline.json").read_text(
            encoding="utf-8"
        )
    )

    original_query = baseline["query_de"]
    gold = set(baseline["gold_citations"])

    if "Kooperationsrisiko" not in original_query:
        raise ValueError(
            "Kayıtlı sorguda Kooperationsrisiko bulunamadı; "
            "tek terim karşılaştırmasını kontrol et."
        )

    queries = {
        "Mevcut sorgu": original_query,

        "Tek terim düzeltildi": original_query.replace(
            "Kooperationsrisiko",
            "Kollusionsgefahr",
        ),

        "Kısa odaklı sorgu": (
            "Verlängerung Untersuchungshaft Kollusionsgefahr "
            "Verhältnismässigkeit Zeugen bereits einvernommen "
            "ausstehende technische Ermittlungen"
        ),
    }

    chunks, embeddings = load_law_data()
    model = SentenceTransformer("intfloat/multilingual-e5-small")

    summary = []
    details = {}

    for name, query in queries.items():
        print(f"\nAranıyor: {name}")

        # Başlangıçta kaydedilmiş sonuçları aynen kullan.
        if name == "Mevcut sorgu":
            laws = baseline["laws"]
            courts = baseline["courts"]
        else:
            laws = search_laws(
                query=query,
                chunks=chunks,
                embeddings=embeddings,
                model=model,
                top_k=50,
            )
            courts = search_courts(query=query, top_k=50)

        details[name] = {
            "query_de": query,
            "laws": laws,
            "courts": courts,
        }

        for source, results in [
            ("Kanun", laws),
            ("Mahkeme", courts),
        ]:
            # Sıra numaraları her kaynak listesi için ayrıdır.
            hits = [
                (rank, item["citation"])
                for rank, item in enumerate(results, start=1)
                if item["citation"] in gold
            ]

            summary.append({
                "sorgu": name,
                "kaynak": source,
                "hit@5": sum(rank <= 5 for rank, _ in hits),
                "hit@10": sum(rank <= 10 for rank, _ in hits),
                "hit@50": len(hits),
                "ilk_doğru_sırası": min(
                    (rank for rank, _ in hits),
                    default=None,
                ),
            })

            print(f"\n{source} — doğru atıflar ve sıraları:")
            for rank, citation in hits:
                print(f"  {rank}. {citation}")

            if not hits:
                print("  Eşleşme yok.")

    comparison = pd.DataFrame(summary)
    comparison["ilk_doğru_sırası"] = (
        comparison["ilk_doğru_sırası"].astype("Int64")
    )

    print("\nKARŞILAŞTIRMA")
    print(comparison.to_string(index=False))

    comparison.to_csv(
        REPORT_DIR / "val_001_query_comparison.csv",
        index=False,
    )

    (REPORT_DIR / "val_001_query_comparison.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()