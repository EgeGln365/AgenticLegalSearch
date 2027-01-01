from typing import TypedDict

from langgraph.graph import START, END, StateGraph
from sentence_transformers import SentenceTransformer

from .query import prepare_query
from .laws import load_law_data, search_laws
from .courts import search_courts
from .citations import LawCitationFinder

class SearchState(TypedDict):
    question: str
    top_k: int
    query_de: str
    laws: list[dict]
    courts: list[dict]

def build_graph():
    chunks, embeddings = load_law_data()
    model = SentenceTransformer("intfloat/multilingual-e5-small")

    citation_finder = LawCitationFinder(chunks["citation"])
    positions_by_citation = chunks.groupby("citation", sort=False).indices
    
    
    def prepare_query_node(state:SearchState):
        return{
            "query_de": prepare_query(state["question"])
        }

    def search_laws_node(state: SearchState):
        top_k = state["top_k"]

        explicit = citation_finder.find(state["question"])

        dense_results = search_laws(
            query=state["query_de"],
            chunks=chunks,
            embeddings=embeddings,
            model=model,
            top_k=top_k,
        )

        combined = []
        seen = set()

        # Önce soruda açıkça yazan ve korpusta doğrulanan atıflar.
        for citation in explicit:
            positions = positions_by_citation[citation]

            passages = [
                str(chunks.iloc[position]["passage"])
                for position in positions
            ]

            combined.append({
                "citation": citation,
                "score": None,
                "text": "\n\n".join(passages),
                "retrieval_method": "explicit",
            })
            seen.add(citation)

        # Kalan yerleri E5 sonuçlarıyla doldur.
        for item in dense_results:
            if item["citation"] in seen:
                continue

            combined.append({
                **item,
                "retrieval_method": "e5",
            })
            seen.add(item["citation"])

        return {"laws": combined[:top_k]}

    def search_courts_node(state:SearchState):
        results = search_courts(
            query=state["query_de"],
            top_k=state["top_k"],
        )
        return {"courts":results}

    builder = StateGraph(SearchState)

    builder.add_node("prepare_query", prepare_query_node)
    builder.add_node("search_laws", search_laws_node)
    builder.add_node("search_courts", search_courts_node)

    builder.add_edge(START,"prepare_query")

    builder.add_edge("prepare_query", "search_laws")
    builder.add_edge("prepare_query", "search_courts")

    builder.add_edge("search_laws", END)
    builder.add_edge("search_courts", END)

    return builder.compile()

if __name__ == "__main__":
    graph = build_graph()

    result = graph.invoke({
        "question": (
            "Can pre-trial detention be extended under "
            "Art. 221 Abs. 1 lit. b StPO when most witnesses "
            "have already been interviewed?"
        ),
        "top_k": 3,
    })

    print("\nAlmanca sorgu:", result["query_de"])

    print("\nKanunlar:")

    for item in result["laws"]:
        if item["retrieval_method"] == "explicit":
            print(item["citation"], "| Soruda açıkça belirtilmiş")
        else:
            print(item["citation"], "| E5:", item["score"])