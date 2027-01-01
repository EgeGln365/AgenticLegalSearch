import sqlite3
from contextlib import closing
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = (
    PROJECT_ROOT
    / "Data_folder"
    / "processed"
    / "courts_fts_full.sqlite"
)


def main():
    targets = [
        ("Aramanın bulduğu bölüm", "7B_496/2025 E. 2"),
        ("Gold listesindeki bölüm", "7B_496/2025 E. 3.2"),
    ]

    db_uri = f"{DB_PATH.as_uri()}?mode=ro"

    with closing(sqlite3.connect(db_uri, uri=True)) as conn:
        # İki hedefi aynı sorguda oku.
        # citation UNINDEXED olduğu için bu işlem tabloyu tarayabilir.
        rows = conn.execute(
            """
            SELECT citation, text
            FROM court_fts
            WHERE citation IN (?, ?)
            """,
            tuple(citation for _, citation in targets),
        ).fetchall()

    for label, target in targets:
        print(f"\n{'=' * 60}")
        print(label)
        print(target)
        print("=" * 60)

        matches = [
            text
            for citation, text in rows
            if citation == target
        ]

        if not matches:
            print("Bu tam atıfla kayıt bulunamadı.")
            continue

        for number, text in enumerate(matches, start=1):
            if len(matches) > 1:
                print(f"\nKayıt {number}/{len(matches)}")

            print(text)


if __name__ == "__main__":
    main()