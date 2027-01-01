import argparse

from .service import LegalSearch


def main():
    parser = argparse.ArgumentParser(
        description="İsviçre kanunlarında ve mahkeme kararlarında ara."
    )
    parser.add_argument("question", help="İngilizce hukuk sorusu")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Her kaynak türünden getirilecek sonuç sayısı",
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k en az 1 olmalı.")

    engine = LegalSearch()
    result = engine.search(args.question, top_k=args.top_k)

    print("\nAlmanca sorgu:", result["query_de"])

    print("\nKanunlar:")
    for item in result["laws"]:
        print(f"{item['citation']} | E5: {item['score']:.4f}")

    print("\nMahkeme kararları:")
    for item in result["courts"]:
        print(f"{item['citation']} | BM25: {item['bm25_score']:.4f}")


if __name__ == "__main__":
    main()
    