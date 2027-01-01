import json
from pathlib import Path

import pandas as pd

from .graph import build_graph


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data_folder"
REPORT_DIR = DATA_DIR / "processed" / "error_analysis"


def main():
    query_id = "val_001"

    val = pd.read_csv(DATA_DIR / "val.csv")
    row = val.loc[val["query_id"].eq(query_id)].iloc[0]

    question = row["query"]
    gold = {
        citation.strip()
        for citation in row["gold_citations"].split(";")
        if citation.strip()
    }

    # Sonucu kaydet: tekrar incelerken LLM'yi yeniden çağırmayalım.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / f"{query_id}_prompt_v2.json"
    
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        print("Kayıtlı arama yüklendi.")
    else:
        graph = build_graph()
        result = graph.invoke({
            "question": question,
            "top_k": 50,
        })

        report = {
            "query_id": query_id,
            "question": question,
            "gold_citations": sorted(gold),
            "query_de": result["query_de"],
            "laws": result["laws"],
            "courts": result["courts"],
        }

        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("Yeni arama yapıldı ve kaydedildi.")

    print("\nORİJİNAL SORU")
    print(report["question"])

    print("\nALMANCA ARAMA SORGUSU")
    print(report["query_de"])

    found = set()

    for key, label in [
        ("laws", "KANUN"),
        ("courts", "MAHKEME"),
    ]:
        results = report[key]

        hits = [
            (rank, item["citation"])
            for rank, item in enumerate(results, start=1)
            if item["citation"] in gold
        ]
        found.update(citation for _, citation in hits)

        print(f"\n{label} — İLK 50 İÇİNDE DOĞRU ATIFLAR")
        print(hits if hits else "Eşleşme yok.")

        print(f"\n{label} — İLK 5 SONUCUN METNİ")

        for rank, item in enumerate(results[:5], start=1):
            status = "GOLD İLE EŞLEŞİYOR" if item["citation"] in gold else "GOLD'DA YOK"

            print(f"\n{rank}. {item['citation']} | {status}")
            print(item.get("text") or item.get("preview") or "Metin yok.")

    print("\nİKİ LİSTEDE DE BULUNAMAYAN BEKLENEN ATIFLAR")
    for citation in sorted(gold - found):
        print(citation)

    print("\nRapor:", report_path)


if __name__ == "__main__":
    main()