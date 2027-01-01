import re
import unicodedata
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNKS_PATH = (
    PROJECT_ROOT
    / "Data_folder"
    / "processed"
    / "laws_e5_small_chunks.jsonl"
)


def normalize_text(text: str) -> str:
    """Unicode ve boşluk farklılıklarını düzenle."""
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


class LawCitationFinder:
    def __init__(self, citations):
        # Normalleştirilmiş atıftan korpustaki gerçek atfa ulaş.
        self.available = {
            normalize_text(citation).casefold(): citation
            for citation in citations
        }

        # Kanun kısaltmalarını korpustaki atıflardan öğren.
        books = set()

        for citation in self.available.values():
            match = re.fullmatch(
                r"Art\.\s+\d+[a-z]*"
                r"(?:\s+Abs\.\s+\d+[a-z]*)?"
                r"\s+(.+)",
                normalize_text(citation),
                flags=re.IGNORECASE,
            )

            if match:
                books.add(match.group(1))

        if not books:
            raise ValueError("Korpustan kanun kısaltmaları çıkarılamadı.")

        # Uzun kısaltmalar önce: kısa olan uzun olanı bölmesin.
        book_pattern = "|".join(
            re.escape(book)
            for book in sorted(books, key=lambda book: (-len(book), book))
        )

        self.pattern = re.compile(
            r"\bArt\.?\s*(?P<article>\d+[a-z]*)"
            r"(?:\s+Abs\.?\s*(?P<paragraph>\d+[a-z]*))?"
            r"(?:\s+lit\.?\s*[a-z])?"
            r"(?:\s+Ziff\.?\s*\d+)?"
            rf"\s+(?P<book>{book_pattern})(?![\w-])",
            flags=re.IGNORECASE,
        )

    def find(self, question: str) -> list[str]:
        results = []

        for match in self.pattern.finditer(normalize_text(question)):
            article = match.group("article")
            paragraph = match.group("paragraph")
            book = match.group("book")

            candidate = f"Art. {article}"

            if paragraph:
                candidate += f" Abs. {paragraph}"

            candidate += f" {book}"

            # Yalnızca korpusta gerçekten bulunan atıfları döndür.
            canonical = self.available.get(candidate.casefold())

            if canonical is not None:
                results.append(canonical)

        return list(dict.fromkeys(results))


if __name__ == "__main__":
    chunks = pd.read_json(CHUNKS_PATH, lines=True)
    finder = LawCitationFinder(chunks["citation"])

    question = (
        "May detention be extended under "
        "Art. 221 Abs. 1 lit. b StPO?"
    )

    print("Bulunan atıflar:", finder.find(question))