import json
from pathlib import Path

import pandas as pd

from .graph import build_graph


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data_folder"
REPORT_DIR = DATA_DIR / "processed" / "error_analysis"


def main():
    val = pd.read_csv(DATA_DIR / "val.csv")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    graph = None
    rows = []

    for row in val.itertuples(index=False):
        report_path = REPORT_DIR / f"{row.query_id}_prompt_v2.json"

        gold = {
            citation.strip()
            for citation in row.gold_citations.split(";")
            if citation.strip()
        }

        if report_path.exists():
            report = json.loads(
                report_path.read_text(encoding="utf-8")
            )
            print(f"{row.query_id}: kayıtlı sonuç kullanıldı.")

        else:
            if graph is None:
                graph = build_graph()

            result = graph.invoke({
                "question": row.query,
                "top_k": 50,
            })

            report = {
                "query_id": row.query_id,
                "question": row.query,
                "gold_citations": sorted(gold),
                "query_de": result["query_de"],
                "laws": result["laws"],
                "courts": result["courts"],
            }

            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"{row.query_id}: arandı ve kaydedildi.")

        law_ranked = list(dict.fromkeys(
            item["citation"] for item in report["laws"]
        ))
        court_ranked = list(dict.fromkeys(
            item["citation"] for item in report["courts"]
        ))

        # Bu sayılar iki ayrı listenin birleşimidir.
        # Ortak bir sıralama veya nihai sonuç listesi değildir.
        hits10_each = (
            set(law_ranked[:10]) | set(court_ranked[:10])
        ) & gold

        hits50_each = (
            set(law_ranked[:50]) | set(court_ranked[:50])
        ) & gold

        rows.append({
            "query_id": row.query_id,
            "gold_total": len(gold),
            "law_hits@50": len(set(law_ranked[:50]) & gold),
            "court_hits@50": len(set(court_ranked[:50]) & gold),
            "hits@10_each": len(hits10_each),
            "hits@50_each": len(hits50_each),
            "recall@10_each": (
                len(hits10_each) / len(gold)
                if gold else float("nan")
            ),
            "recall@50_each": (
                len(hits50_each) / len(gold)
                if gold else float("nan")
            ),
        })

    evaluation = pd.DataFrame(rows)

    print("\nSORU BAZINDA SONUÇLAR")
    print(evaluation.to_string(index=False))

    print("\nSORU BAŞINA ORTALAMA RECALL")
    print(
        evaluation[
            ["recall@10_each", "recall@50_each"]
        ].mean().to_string()
    )

    found = evaluation["hits@50_each"].sum()
    expected = evaluation["gold_total"].sum()

    print(f"\nToplam doğru: {found}/{expected}")

    evaluation.to_csv(
        REPORT_DIR / "evaluation_prompt_v2.csv",
        index=False,
    )


if __name__ == "__main__":
    main()