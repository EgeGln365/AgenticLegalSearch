from sentence_transformers import SentenceTransformer

from .courts import search_courts
from .laws import load_law_data, search_laws
from .query import prepare_query


class LegalSearch:
    def __init__(self):
        self.chunks, self.embeddings = load_law_data()
        self.model = SentenceTransformer("intfloat/multilingual-e5-small")

    def search(self, question: str, top_k: int = 5) -> dict:
        if top_k < 1:
            raise ValueError("top_k en az 1 olmalı.")

        query_de = prepare_query(question)

        return {
            "query_de": query_de,
            "laws": search_laws(
                query_de, self.chunks, self.embeddings, self.model, top_k=top_k
            ),
            "courts": search_courts(query_de, top_k=top_k),
        }


if __name__ == "__main__":
    engine = LegalSearch()
    result = engine.search(
        "Can a tenant return a rental property early by finding a replacement tenant?",
        top_k=3,
    )

    print("Almanca sorgu:", result["query_de"])
    print("Kanun atıfları:", [item["citation"] for item in result["laws"]])
    print("Mahkeme atıfları:", [item["citation"] for item in result["courts"]])